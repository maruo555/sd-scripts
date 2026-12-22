"""Rank-4 dispatch, graph and RNG checks against the ordinary DQ path."""
import logging
from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch

from library import dq_rank4
from library.dq_training import DQTraining
from library.maruo_training_config import resolve_training_config
from networks.lora import LoRAModule


def adapter(rank, device, channels=640, name="lora_unet_mid_attn2_to_v"):
    base = torch.nn.Linear(12, channels, bias=False).to(device)
    m = LoRAModule(name, base, lora_dim=rank, alpha=1, dropout=0.3, rank_dropout=0.2).to(device)
    torch.nn.init.normal_(m.lora_up.weight, std=0.025)
    m.apply_to()
    return m


def configure(modules, **options):
    args = dict(network_module="networks.lora", dq_delta_use_triton=True, dq_delta_bits=8, dq_delta_range_mul=2.7)
    net = SimpleNamespace(unet_loras=modules, text_encoder_loras=[])
    return DQTraining(resolve_training_config(Namespace(**{**args, **options})), net,
                      total_steps=10, lr_warmup_steps=0, num_processes=1)


def test_mixed_ranks_and_no_triton_or_opt_out(monkeypatch):
    modules = [adapter(4, "cpu"), adapter(8, "cpu", name="lora_unet_mid_attn2_to_k")]
    monkeypatch.setattr(dq_rank4, "supported_build", lambda: True)
    dq = configure(modules)
    assert hasattr(modules[0].delta_quantizer, "rank4_forward")
    assert not hasattr(modules[1].delta_quantizer, "rank4_forward")
    dq.begin_attempt(0)
    for m in modules:
        assert m(torch.ones(1, 77, 12)).shape == (1, 77, 640)
    assert not modules[0].delta_quantizer.rank4_forward.func.checked
    for switch in ("dq_delta_triton_rank4", "dq_delta_use_triton"):
        configure(modules, **{switch: False})
        assert all(not hasattr(m.delta_quantizer, "rank4_forward") for m in modules)
    monkeypatch.setattr(dq_rank4, "supported_build", lambda: False)
    configure(modules)
    assert all(not hasattr(m.delta_quantizer, "rank4_forward") for m in modules)


@pytest.mark.parametrize("installed", ["different_torch", "different_triton", "missing_triton"])
def test_unsupported_build_warns_once_for_in_scope_rank4(monkeypatch, caplog, installed):
    torch_version = "0.0.test" if installed == "different_torch" else dq_rank4._TORCH_VERSION
    triton_version = "0.0.test" if installed == "different_triton" else dq_rank4._TRITON_VERSION
    triton = None if installed == "missing_triton" else SimpleNamespace(__version__=triton_version)
    modules = [adapter(4, "cpu"), adapter(4, "cpu", name="lora_unet_mid_attn2_to_k")]
    monkeypatch.setattr(dq_rank4.kernels, "triton", triton)
    monkeypatch.setattr(dq_rank4.kernels, "is_triton_available", lambda: triton is not None)
    monkeypatch.setattr(torch, "__version__", torch_version)
    with caplog.at_level(logging.WARNING, logger=dq_rank4.__name__):
        configure(modules)
    warnings = [r.getMessage() for r in caplog.records if r.name == dq_rank4.__name__]
    assert len(warnings) == 1
    detected = triton_version if triton is not None else "unavailable"
    assert f"DQ rank-4 fusion OFF: detected PyTorch {torch_version}, Triton {detected}" in warnings[0]
    assert f"Requires PyTorch {dq_rank4._TORCH_VERSION}, Triton {dq_rank4._TRITON_VERSION}" in warnings[0]
    assert all(not hasattr(m.delta_quantizer, "rank4_forward") for m in modules)


def test_no_build_warning_if_fusion_not_requested_or_no_targets(monkeypatch, caplog):
    monkeypatch.setattr(dq_rank4, "supported_build", lambda: False)
    with caplog.at_level(logging.INFO):
        configure([adapter(8, "cpu")])
        configure([adapter(4, "cpu")], dq_delta_triton_rank4=False)
        configure([adapter(4, "cpu")], dq_delta_use_triton=False)
    assert "no rank-4 modules in DQ scope" in caplog.text
    assert "OFF by configuration" in caplog.text
    assert "detected PyTorch" not in caplog.text


@pytest.mark.parametrize("attribute,shape", [("multiplier", (640,)), ("multiplier", ()), ("scale", ())])
def test_tensor_factors_preserve_broadcast_and_gradients(monkeypatch, attribute, shape):
    m = adapter(4, "cpu")
    factor = torch.ones(shape, requires_grad=True)
    setattr(m, attribute, factor)
    monkeypatch.setattr(dq_rank4, "supported_build", lambda: True)
    configure([m]).begin_attempt(0)

    def unexpected(*args):
        pytest.fail("Tensor factors must keep the original graph")

    m.delta_quantizer.rank4_forward = unexpected
    result = m(torch.ones(1, 77, 12))
    assert torch.autograd.grad(result.sum(), factor)[0].shape == shape


def run(m, x, grad, dtype=torch.float16):
    torch.manual_seed(837)
    with torch.autocast("cuda", dtype):
        y = m(x)
    grads = torch.autograd.grad(y, (x, m.lora_down.weight, m.lora_up.weight), grad)
    return [t.detach().contiguous().view(torch.uint8) for t in (y, *grads, torch.cuda.get_rng_state(), torch.get_rng_state())]


def assert_identical(result, ref):
    assert len(result) == len(ref)
    for actual, expected in zip(result, ref):
        assert torch.equal(actual, expected)


cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or not dq_rank4.supported_build() or torch.cuda.get_device_capability() != (12, 0),
    reason="requires the validated CUDA/Triton target",
)


@cuda
@pytest.mark.parametrize(
    "rows,channels", [(rows, c) for rows, channels in dq_rank4._LAYOUTS.items() for c in channels]
)
def test_six_variants_match_dropout_output_backward_and_rng(rows, channels):
    m = adapter(4, "cuda", channels)
    x = torch.randn((1, rows, 12), device="cuda", requires_grad=True)
    grad = torch.randn((1, rows, channels), device="cuda", dtype=torch.float16)
    args = dict(dq_delta_range_mul_attn2=3.75)
    configure([m], dq_delta_triton_rank4=False, **args).begin_attempt(0)
    ref = run(m, x, grad)
    configure([m], **args).begin_attempt(0)
    driver = m.delta_quantizer.rank4_forward.func
    for calls in (1, 2):
        assert_identical(run(m, x, grad), ref)
        assert driver.calls == calls and list(driver.checked.values()) == [True]


@cuda
@torch.no_grad()
def test_reference_rounding_boundaries():
    """Exercise tiny RMS changes that a single uniform draw can hide. Test only."""
    from library.dq_rank4_kernel import launch

    device = torch.device("cuda", torch.cuda.current_device())
    factor, mul = 0.3125, 3.0
    for rows, widths in dq_rank4._LAYOUTS.items():
        for channels in widths:
            gen = torch.Generator(device=device).manual_seed(109)
            z = torch.randn((1, rows, 4), generator=gen, device=device, dtype=torch.float16)
            w = torch.randn((channels, 4), generator=gen, device=device, dtype=torch.float16) * 0.025
            base = z.new_zeros((1, rows, channels))
            delta = torch.nn.functional.linear(z, w) * factor
            scale = dq_rank4.kernels.triton_compute_scale_bits_channel_rms(delta, bits=8, range_mul=mul, eps=1e-8)
            assert scale is not None, (rows, channels)
            # Straddle the reference's stochastic rounding threshold on a 24-bit grid.
            # Assign the two sides to different elements using a private generator.
            y = delta.float() / scale
            step = 2.0 ** -24
            high = ((y - y.floor()) / step).ceil() * step
            high.clamp_max_(1.0 - step)
            side = torch.rand(base.shape, generator=gen, device=device, dtype=torch.float32) < 0.5
            rand = torch.where(side, high, (high - step).clamp_min_(0.0))
            actual = launch(z, w, base, rand, factor, mul)
            expected = base + dq_rank4.quantize_delta_triton(
                delta, bits=8, range_mul=mul, observe=None, fused=False, rand=rand
            )
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16)), (rows, channels)


@cuda
def test_mixed_ranks_follow_active_attempt_and_return_after_stats():
    four = adapter(4, "cuda")
    eight = adapter(8, "cuda", name="lora_unet_mid_attn2_to_k")
    x = torch.randn((1, 77, 12), device="cuda", requires_grad=True)
    grad = torch.randn((1, 77, 640), device="cuda", dtype=torch.float16)

    def sequence(enabled):
        dq = configure([four, eight], dq_delta_triton_rank4=enabled, dq_delta_begin=0.1,
                       dq_delta_bits_sched="0.2:6,0.3:8", dq_delta_log=True, dq_delta_log_every=4)
        results = []
        for step in range(5):
            dq.begin_attempt(step)
            results.extend(run(four, x, grad))
            results.extend(run(eight, x, grad))
            results.extend(dq.totals.values())
            dq.finish_attempt(step + 1, epoch=1, guardian_skipped=False)
            if enabled:
                assert four.delta_quantizer.rank4_forward.func.calls == (0, 1, 1, 1, 2)[step]
                assert not hasattr(eight.delta_quantizer, "rank4_forward")
        return results

    assert_identical(sequence(True), sequence(False))


@cuda
@pytest.mark.parametrize("case", [
    "mismatch", "check_error", "launch_error", "unverified_gpu", "rank8", "layout", "batch", "bf16",
    "multiplier", "hook", "warmup", "stats", "auto", "bits", "outside_attempt", "eval",
])
def test_original_route_preserves_draws_and_gradients(monkeypatch, case, caplog):
    m = adapter(8 if case == "rank8" else 4, "cuda")
    n = 2 if case == "batch" else 1
    rows = 78 if case == "layout" else 77
    x = torch.randn((n, rows, 12), device="cuda", requires_grad=True)
    grad = torch.randn((n, rows, 640), device="cuda", dtype=torch.float16)
    dtype = torch.bfloat16 if case == "bf16" else torch.float16
    options = {
        "warmup": dict(dq_delta_begin=0.5),
        "stats": dict(dq_delta_log=True, dq_delta_log_every=1, dq_delta_triton_stats=True),
        "auto": dict(dq_delta_auto_range_mul=True, dq_delta_auto_every=1),
        "bits": dict(dq_delta_bits_sched="0:6"),
    }.get(case, {})
    if case == "multiplier":
        m.multiplier = 0.5
    if case == "hook":
        m.lora_up.register_forward_hook(lambda module, args, y: y * 0.5)
    if case == "eval":
        m.eval()

    def prepare(enabled):
        dq = configure([m], dq_delta_triton_rank4=enabled, **options)
        if case != "outside_attempt":
            dq.begin_attempt(0)
        return dq

    def exercise(dq):
        dq.totals.clear()
        result = run(m, x, grad, dtype)
        return result + list(dq.totals.values())

    ref = exercise(prepare(False))

    def fail(*args):
        raise RuntimeError("simulated kernel failure")

    if case == "check_error":
        monkeypatch.setattr(dq_rank4, "_check", fail)
    if case == "mismatch":
        monkeypatch.setattr(dq_rank4, "_check", lambda *args: False)
    if case == "launch_error":
        from library import dq_rank4_kernel
        monkeypatch.setattr(dq_rank4, "_check", lambda *args: True)
        monkeypatch.setattr(dq_rank4_kernel, "launch", fail)
    if case == "unverified_gpu":
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (8, 9))

    dq = prepare(True)
    for _ in range(2):
        assert_identical(exercise(dq), ref)
        if case == "rank8":
            assert not hasattr(m.delta_quantizer, "rank4_forward")
            continue
        driver = m.delta_quantizer.rank4_forward.func
        assert driver.calls == 0
        assert driver.disabled == (case in ("check_error", "launch_error", "unverified_gpu"))
        assert list(driver.checked.values()) == {"mismatch": [False], "launch_error": [True]}.get(case, [])

    if case == "unverified_gpu":
        assert caplog.text.count("DQ rank-4 fusion OFF: detected SM 8.9. Requires SM 12.0") == 1
