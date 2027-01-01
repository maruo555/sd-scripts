"""Opt-in SDXL LoRA acceleration. See docs/maruo-unet-fast-paths.md for the upgrade protocol.

Keep CLI checks independent of CUDA. Inspect the actual build before loading models, and
the actual LoRA/optimizer layout once Accelerate has prepared it. No global patches.
"""
import ast


MAX_BUCKETS = 16
# Independent of DQ rank-4 fusion: the graph uses the unfused DQ path and a
# shared CUDA allocator pool. Revalidate all four modes before changing these.
TORCH_VERSION = "2.9.1+cu130"
CAPABILITY = (12, 0)
TRITON_VERSION = "3.5.1"
BNB_VERSION = "0.50.2"


def validate_options(args, values, bits_schedule):
    graph = values["unet_cuda_graph"]
    pack = values["adam_unet_pack"]
    limit = values["unet_cuda_graph_max_buckets"]
    if limit is not None and (not graph or not 1 <= limit <= MAX_BUCKETS):
        raise ValueError(f"--unet_cuda_graph_max_buckets requires --unet_cuda_graph and a value in 1..{MAX_BUCKETS}")

    enabled = " ".join(f"--{name}" for name in ("unet_cuda_graph", "adam_unet_pack") if values[name])
    if getattr(args, "network_dim", None) != 4 or getattr(args, "train_batch_size", 1) != 1:
        raise ValueError(f"{enabled} requires --network_dim 4 and --train_batch_size 1")
    if getattr(args, "persistent_data_loader_workers", False) and not getattr(args, "max_data_loader_n_workers", 0):
        raise ValueError("--persistent_data_loader_workers requires --max_data_loader_n_workers greater than zero")
    lr = getattr(args, "unet_lr", None)
    if (getattr(args, "learning_rate", None) if lr is None else lr) == 0:
        raise ValueError(f"{enabled} requires a nonzero U-Net training rate (--unet_lr)")
    for name in ("network_train_text_encoder_only", "dataset_class", "full_fp16", "full_bf16", "network_weights",
                 "dim_from_weights", "torch_compile", "fused_backward_pass"):
        if getattr(args, name, None):
            raise ValueError(f"{enabled} is incompatible with --{name}")
    for item in getattr(args, "network_args", None) or ():
        if item.partition("=")[0] != "rank_dropout":
            raise ValueError(f"{enabled} supports only rank_dropout in --network_args, got {item.partition('=')[0]}")

    if pack:
        if (getattr(args, "optimizer_type", None) or "").lower() != "adamw8bitfast":
            raise ValueError("--adam_unet_pack requires --optimizer_type AdamW8bitFast")
        # The existing rank-4 DQ autograd function can catch PyTorch's
        # _StopRecomputationError as a failed kernel and retry inside checkpoint.
        # Refuse this combination before loading. Do not change legacy dispatch.
        has_8bit = values["dq_delta_bits"] == 8 or any(bits == 8 for _, bits in bits_schedule)
        if (not graph and getattr(args, "gradient_checkpointing", False)
                and getattr(args, "mixed_precision", None) not in ("bf16", "no")
                and has_8bit and values["dq_delta_use_triton"] and values["dq_delta_triton_rank4"]):
            raise ValueError("--adam_unet_pack with --gradient_checkpointing and FP16 8-bit Triton DQ "
                             "requires --no-dq_delta_triton_rank4")
        for option in getattr(args, "optimizer_args", None) or ():
            name, _, raw = option.partition("=")
            if name not in ("betas", "eps", "weight_decay", "min_8bit_size"):
                raise ValueError(f"--adam_unet_pack does not support --optimizer_args {name}")
            if name == "betas":
                betas = ast.literal_eval(raw)
                if not isinstance(betas, (tuple, list)) or len(betas) != 2:
                    raise ValueError("--adam_unet_pack requires exactly two betas")

    if graph:
        if getattr(args, "mixed_precision", None) != "fp16" or not getattr(args, "sdpa", False):
            raise ValueError("--unet_cuda_graph requires --mixed_precision fp16 --sdpa")
        for name in ("gradient_checkpointing", "cpu_offload_checkpointing", "blocks_to_swap", "fp8_base", "fp8_base_unet",
                     "mem_eff_attn", "xformers", "sample_at_first", "sample_every_n_steps", "sample_every_n_epochs"):
            if getattr(args, name, None):
                raise ValueError(f"--unet_cuda_graph is incompatible with --{name}")
        if getattr(args, "max_token_length", None) not in (None, 75):
            raise ValueError("--unet_cuda_graph requires the default 77-token context")
        if values["dq_delta_auto_range_mul"] or values["dq_delta_bits_sched"]:
            raise ValueError("--unet_cuda_graph cannot capture --dq_delta_auto_range_mul or --dq_delta_bits_sched")
        if values["dq_delta_bits"] is not None and (values["dq_delta_bits"] != 8 or not values["dq_delta_use_triton"]):
            raise ValueError("--unet_cuda_graph with DQ requires fixed --dq_delta_bits 8 --dq_delta_use_triton")


def _check_environment(values):
    import torch

    if not torch.cuda.is_available() or torch.__version__ != TORCH_VERSION:
        raise ValueError(f"U-Net acceleration requires CUDA and PyTorch {TORCH_VERSION}, found {torch.__version__}")
    capability = torch.cuda.get_device_capability()
    if capability != CAPABILITY:
        raise ValueError(f"U-Net acceleration requires CUDA capability {CAPABILITY}, found {capability}")
    build = dict(torch=str(torch.__version__), capability=list(capability), device=torch.cuda.get_device_name())
    if values["unet_cuda_graph"]:
        if torch.cuda.memory.get_allocator_backend() != "native" or torch.backends.cuda.matmul.allow_fp16_accumulation:
            raise ValueError("--unet_cuda_graph requires the native CUDA allocator and default FP16 accumulation policy")
        if values["dq_delta_bits"] is not None:
            from library import triton_quant

            build["triton"] = getattr(triton_quant.triton, "__version__", None)
            if not triton_quant.is_triton_available() or build["triton"] != TRITON_VERSION:
                raise ValueError(f"--unet_cuda_graph with DQ requires Triton {TRITON_VERSION}, found {build['triton']}")
    if values["adam_unet_pack"]:
        from library.adamw8bit_fast import BITSANDBYTES_VERSION

        build["bitsandbytes"] = BITSANDBYTES_VERSION
        if BITSANDBYTES_VERSION != BNB_VERSION:
            raise ValueError(f"--adam_unet_pack requires bitsandbytes {BNB_VERSION}, found {BITSANDBYTES_VERSION}")
    return build


class UnetFastPaths:
    """Own only the selected paths for one run. All counters refer to actual calls."""

    def __init__(self, values):
        self.build = _check_environment(values)
        self.values = values
        self.graph = self.pack = self.optimizer = None
        self.steps = self.guardian_skips = 0

    def prepare(self, accelerator, network, unet, dataset, dq):
        if accelerator.device.type != "cuda" or accelerator.num_processes != 1 or accelerator.gradient_accumulation_steps != 1:
            raise ValueError("U-Net acceleration requires one CUDA process and accumulation 1")
        modules = network.unet_loras
        if self.values["adam_unet_pack"]:
            from library.adam_unet_pack import AdamUnetPack

            self.pack = AdamUnetPack(self.optimizer, modules)
            self.optimizer.unet_pack = self.pack
        if self.values["unet_cuda_graph"]:
            from library.unet_cuda_graph import UnetCudaGraph

            limit = self.values["unet_cuda_graph_max_buckets"] or MAX_BUCKETS
            self.graph = UnetCudaGraph(unet, modules, dq, dataset, limit)
        # Rich formatting can consume Python RNG. Keep opt-in diagnostics out of that path.
        print(f"U-Net acceleration: cuda_graph={self.graph is not None}, adam_pack={self.pack is not None}")

    def publish(self, run, status):
        from library.training_run import write_json

        path = run.directory / "unet_fast_paths.json"
        graph = self.graph.summary() if self.graph is not None else None
        pack = self.pack.summary() if self.pack is not None else None
        if pack is not None:
            # AMP can decline optimizer.step() entirely. These attempts must not
            # be counted as individual Adam updates or optimizer fallbacks.
            pack["no_update"] = max(0, self.steps - pack["packed"] - pack["individual"])
        data = dict(schema_version=1, status=status, build=self.build, completed_attempts=self.steps,
                    guardian_skips=self.guardian_skips, unet_cuda_graph=graph, adam_unet_pack=pack)
        write_json(path, data)
        run.set_artifact("unet_fast_paths", path, schema_version=1, status=status)
        if status != "running":
            print(f"U-Net acceleration ({status}): graph replays={graph and graph['replays']}, "
                  f"packed updates={pack and pack['packed']}. See {path.name}")

    def close(self):
        if self.optimizer is not None:
            self.optimizer.unet_pack = None
        if self.graph is not None:
            self.graph.close()
