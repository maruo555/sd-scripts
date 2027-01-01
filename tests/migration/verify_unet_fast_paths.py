"""Record a private, deterministic comparison trace for an actual SDXL LoRA run.

Use in place of sdxl_train_network.py, only in an isolated test process.
See docs/maruo-unet-fast-paths.md. No training options are changed implicitly.
The trace excludes paths, names, images, weights and prompts. The ordinary run
folder still contains your training settings and must be kept private.
"""
import argparse
from contextlib import ExitStack
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch


def _fixed(fn, torch):
    def call(*args, **kwargs):
        enabled = torch.are_deterministic_algorithms_enabled()
        warn = torch.is_deterministic_algorithms_warn_only_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            return fn(*args, **kwargs)
        finally:
            torch.use_deterministic_algorithms(enabled, warn_only=warn)

    return call


def _digest(torch, tensors):
    """Hash by raw bytes. One host transfer per dtype to keep longer tests affordable."""
    result = hashlib.sha256()
    groups = {}
    for tensor in tensors:
        if torch.is_tensor(tensor):
            result.update(f"{tuple(tensor.shape)}:{tensor.dtype}|".encode())
            groups.setdefault(tensor.dtype, []).append(tensor.detach().reshape(-1))
        else:
            result.update(f"{tensor!r}|".encode())
    for group in groups.values():
        values = torch.cat(group).contiguous().view(torch.uint8).cpu().numpy()
        result.update(memoryview(values))
    return result.hexdigest()


def _optimizer_state(optimizer):
    for group in optimizer.param_groups:
        for param in group["params"]:
            for key, value in sorted(optimizer.state.get(param, {}).items()):
                yield key
                yield value
    bound = getattr(optimizer, "adam_update_bound", None)
    if bound is not None:
        for group in optimizer.param_groups:
            for p in group["params"]:
                yield bound.streaks.get(id(p))
        for name, gate in sorted(bound.share_limits.items()):
            yield name
            yield gate.hits


def _saved_weights(directory):
    """Compare every tensor including dtype and dimensions. Exclude timestamp/session metadata."""
    from safetensors import safe_open

    for path in sorted(directory.glob("*.safetensors")):
        h = hashlib.sha256()
        with safe_open(path, framework="np") as data:
            for name in sorted(data.keys()):
                t = data.get_tensor(name)
                h.update(f"{name}:{t.shape}:{t.dtype}|".encode())
                h.update(memoryview(t).cast("B"))
        yield h.hexdigest()


def record(output, checkout, argv):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.path.insert(0, str(checkout))
    import torch
    import sdxl_train_network as entry
    from library import loss
    from library.sdxl_lora_training import SdxlLoraTraining

    if Path(entry.__file__).resolve().parent != checkout:
        raise RuntimeError("Training entry point does not belong to the requested checkout")
    args = entry.parse_training_args(entry.setup_parser(), argv)
    if args.network_module != "networks.lora" or args.save_precision != "fp16" or args.save_model_as != "safetensors":
        raise ValueError("Use networks.lora, --save_model_as safetensors and --save_precision fp16")
    trainer = entry.SdxlNetworkTrainer()
    forward = trainer.forward_backward
    sample = loss.get_noise_noisy_latents_and_timesteps
    after = SdxlLoraTraining.after_sync_step
    created = SdxlLoraTraining.optimizer_created
    tag = {}
    params = optimizer = directory = None

    def digest(*ts):
        return _digest(torch, ts)

    with output.open("x", newline="", encoding="utf-8") as file, ExitStack() as stack:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["step", "input", "noise", "loss", "gradients", "weights", "optimizer", "cpu_rng", "cuda_rng",
                         "skip", "scale", "saved"])
        if getattr(args, "unet_cuda_graph", False):
            from library import unet_cuda_graph

            stack.enter_context(patch.object(unet_cuda_graph, "_capture_backward", _fixed(unet_cuda_graph._capture_backward, torch)))

        def track_optimizer(session, raw, descriptions):
            nonlocal optimizer
            optimizer = raw
            return created(session, raw, descriptions)

        def sampled(*a, **kw):
            data = sample(*a, **kw)
            tag["noise"] = digest(*data[:3])
            return data

        def checked(args, accelerator, batch, text_encoders, unet, network, *a, **kw):
            nonlocal params, directory
            if params is None:
                params = tuple(accelerator.unwrap_model(network).parameters())
                directory = trainer.training_session.run.directory
                tag["scaler"] = accelerator.scaler
            tag["input"] = digest(batch.get("latents"), batch.get("images"))
            with patch.object(loss, "get_noise_noisy_latents_and_timesteps", sampled), \
                    patch.object(accelerator, "backward", _fixed(accelerator.backward, torch)):
                value = forward(args, accelerator, batch, text_encoders, unet, network, *a, **kw)
            tag["loss"] = digest(value)
            tag["grad"] = _digest(torch, (p.grad for p in params))
            return value

        def observed(session, batch, loss_value, epoch, step, scheduler, skipped):
            after(session, batch, loss_value, epoch, step, scheduler, skipped)
            state = _digest(torch, _optimizer_state(optimizer)) if step <= 3 or step % 100 == 0 else ""
            scale = tag["scaler"].get_scale() if tag["scaler"] is not None else None
            writer.writerow([step, tag["input"], tag.pop("noise"), tag["loss"], tag["grad"], _digest(torch, params), state,
                             digest(torch.get_rng_state()), digest(torch.cuda.get_rng_state()), int(skipped), scale, ""])
            if step % 100 == 0:
                file.flush()

        stack.enter_context(patch.object(trainer, "forward_backward", checked))
        stack.enter_context(patch.object(SdxlLoraTraining, "optimizer_created", track_optimizer))
        stack.enter_context(patch.object(SdxlLoraTraining, "after_sync_step", observed))
        trainer.train(args)
        if directory is None or optimizer is None:
            raise RuntimeError("No training step observed")
        status = json.loads((directory / "run.json").read_text(encoding="utf-8"))
        saved = list(_saved_weights(directory))
        if status["status"] != "completed" or not saved:
            raise RuntimeError("Incomplete training or no saved weights")
        summary = directory / "unet_fast_paths.json"
        if getattr(args, "unet_cuda_graph", False) or getattr(args, "adam_unet_pack", False):
            info = json.loads(summary.read_text(encoding="utf-8"))
            for key, count in (("unet_cuda_graph", "replays"), ("adam_unet_pack", "packed")):
                if getattr(args, key, False) and not info[key][count]:
                    raise RuntimeError(f"No {key} calls. This is not a valid acceleration test.")
        writer.writerow(["final", "", "", "", "", _digest(torch, params), _digest(torch, _optimizer_state(optimizer)),
                         digest(torch.get_rng_state()), digest(torch.cuda.get_rng_state()), "", "", json.dumps(saved)])
        print(f"Completed trace with {len(saved)} saved files. Compare traces byte for byte.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True, help="New CSV file, never overwritten")
    parser.add_argument("--checkout", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("train", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    if not options.train or options.train[0] != "--":
        parser.error("Separate verifier options from sdxl_train_network.py options with --")
    record(options.trace, options.checkout.resolve(), options.train[1:])
