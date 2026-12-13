"""Exercise the SDXL batch path with real noise sampling and tiny synthetic inputs."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from library import loss as loss_util
from library.maruo_training_config import resolve_training_config
from library.sdxl_lora_training import SdxlLoraTraining
from sdxl_train_network import SdxlNetworkTrainer, parse_training_args, setup_parser


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("enabled,training", [(False, True), (True, True), (True, False)])
def test_noise_and_text_share_the_expected_rng_sequence(monkeypatch, device, enabled, training):
    argv = ["--network_module", "networks.lora", "--dq_delta_bits", "8", "--dq_delta_begin", "0.5",
            "--noise_offset", "0.1", "--adaptive_noise_scale", "0.1"]
    if enabled:
        argv.append("--noise_before_text_encoder")
    args = parse_training_args(setup_parser(), argv)
    trainer = SdxlNetworkTrainer()
    trainer.maruo_config = resolve_training_config(args)
    trainer.training_session = SdxlLoraTraining(args, trainer.maruo_config)
    metadata = {}
    trainer.update_metadata(metadata, args)
    assert metadata.get("ss_noise_before_text_encoder") == ("True" if enabled else None)

    accelerator = SimpleNamespace(device=torch.device(device), autocast=nullcontext, unwrap_model=lambda m: m)
    scheduler = SimpleNamespace(config=SimpleNamespace(num_train_timesteps=1000), alphas_cumprod=torch.ones(1),
                                add_noise=lambda x, noise, t: x + noise)
    latents = torch.ones(1, 4, 4, 4, device=device)
    batch = {"latents": latents, "input_ids_list": [torch.ones(1, 2, dtype=torch.long)],
             "loss_weights": torch.ones(1, device=device)}
    calls = []

    def encode(*_):
        calls.append("text")
        return [torch.rand(1, device=device)]

    def predict(args, acc, model, x, t, cond, batch, dtype):
        calls.append("unet")
        assert torch.equal(x, expected_input)
        assert torch.equal(t, expected_t)
        assert torch.equal(cond[0], expected_text)
        return torch.zeros_like(x)

    sample = loss_util.get_noise_noisy_latents_and_timesteps

    def trace_sample(*params):
        calls.append("noise")
        return sample(*params)

    monkeypatch.setattr(loss_util, "get_noise_noisy_latents_and_timesteps", trace_sample)
    monkeypatch.setattr(trainer, "call_unet", predict)
    early = enabled and training
    # Fork the RNG for the reference so the real batch starts from exactly the same state.
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device == "cuda" else []):
        if not early:
            expected_text = torch.rand(1, device=device)
        expected_noise, expected_input, expected_t = sample(args, scheduler, trainer.shift_scale_latents(args, latents))
        if early:
            expected_text = torch.rand(1, device=device)
        next_cpu = torch.rand(4)
        next_device = torch.rand(4, device=device)

    loss = trainer.process_batch(batch, [None, None], None, None, None, scheduler, torch.float32, torch.float32,
                                 accelerator, args, SimpleNamespace(encode_tokens=encode), None, is_train=training)
    assert calls == (["noise", "text", "unet"] if early else ["text", "noise", "unet"])
    torch.testing.assert_close(loss, expected_noise.square().mean())
    assert torch.equal(torch.rand(4), next_cpu)
    assert torch.equal(torch.rand(4, device=device), next_device)
