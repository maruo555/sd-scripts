"""Small upgrade checks on the pinned GPU build. No model, dataset or network access."""
from types import SimpleNamespace as NS

import pytest
import torch

from library.unet_cuda_graph import UnetCudaGraph
from library.unet_fast_paths import BNB_VERSION, CAPABILITY, TORCH_VERSION


@pytest.fixture(autouse=True)
def supported_gpu():
    if not torch.cuda.is_available() or torch.__version__ != TORCH_VERSION or torch.cuda.get_device_capability() != CAPABILITY:
        pytest.skip("requires the verified U-Net CUDA build")
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        yield


def same_bytes(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


class TinyUnet(torch.nn.Module):
    """Both a trainable projection and a four-input caller. Exercise both CUDA RNG operations."""

    def __init__(self):
        super().__init__()
        self.lora_dim = 4
        self.lora_down = torch.nn.Linear(64, 4, bias=False)
        self.lora_up = torch.nn.Linear(4, 64, bias=False)
        self.scale = self.multiplier = 1.0
        self.dropout, self.rank_dropout = 0.3, 0.2
        self.delta_quantizer = self.module_dropout = None

    def forward(self, x, t, text, vector):
        h = x.reshape(1, -1, 64) + text[:, :1, :] + vector[:, None, :] + t
        z = torch.nn.functional.dropout(self.lora_down(h), self.dropout)
        mask = torch.rand((1, 1, 4), device=z.device) > self.rank_dropout
        return (h + self.lora_up(z * mask)).reshape_as(x).float()


def test_graph_dynamic_inputs_gradients_random_draws_and_storage():
    model = TinyUnet().cuda()
    params = tuple(model.parameters())
    sizes = [(512, 512), (576, 512), (512, 576)]
    manager = NS(resos=sizes, buckets=[range(6), range(5), range(1)])
    dq = NS(attempt=1, common_mul=3.0, active_bits=8, observers={})
    graph = UnetCudaGraph(model, [model], dq, NS(datasets=[NS(bucket_manager=manager)]), 2)
    try:
        for i, choice in enumerate((0, 1, 0, 1, 2, 1, 0, 1, 0)):
            dq.observers = {"unet": object()} if i == 5 else {}
            w, h = sizes[choice]
            with torch.no_grad():
                for p in params:
                    p.add_(0.001)
            x = torch.randn((1, 4, h // 8, w // 8), device="cuda", dtype=torch.float16)
            text = torch.randn(1, 77, 64, device="cuda", dtype=torch.float16, requires_grad=True)
            vector = torch.randn(1, 64, device="cuda", dtype=torch.float16, requires_grad=True)
            inputs = (x, x.new_tensor([i / 10]), text, vector)
            start = torch.cuda.get_rng_state()
            with torch.autocast("cuda", dtype=torch.float16):
                expected = model(*inputs)
            expected_grads = torch.autograd.grad(expected.square().mean(), (text, vector, *params))
            end = torch.cuda.get_rng_state()
            torch.cuda.set_rng_state(start)
            with torch.autocast("cuda", dtype=torch.float16):
                actual = graph(*inputs)
            grads = torch.autograd.grad(actual.square().mean(), (text, vector, *params))
            same_bytes(expected, actual)
            for a, b in zip(expected_grads, grads):
                same_bytes(a, b)
            assert torch.equal(end, torch.cuda.get_rng_state())
            assert all(a is b for a, b in zip(params, model.parameters()))
            del actual, grads
        assert graph.summary()["replays"] == 5
        assert graph.eager_counts == {"bucket_limit": 1, "first_use": 2, "dq_statistics": 1}
        with torch.no_grad(), torch.autocast("cuda"):
            graph(*inputs)
        assert graph.eager_counts["evaluation"] == 1
        model.lora_up.weight = torch.nn.Parameter(model.lora_up.weight.detach().clone())
        with torch.autocast("cuda"), pytest.raises(RuntimeError, match="storage"):
            graph(*inputs)
    finally:
        graph.close()
    assert not graph.buckets and graph.pool is None


@pytest.mark.parametrize("during_capture", [False, True])
def test_warmup_oom_rewinds_rng_but_recording_errors_propagate(monkeypatch, during_capture):
    model = TinyUnet().cuda()
    original = tuple(model.parameters())
    manager = NS(resos=[(512, 512)], buckets=[range(5)])
    graph = UnetCudaGraph(model, [model], None, NS(datasets=[NS(bucket_manager=manager)]), 1)
    x = torch.randn(1, 4, 64, 64, device="cuda", dtype=torch.float16)
    inputs = (x, x.new_ones((1,)), x.new_ones((1, 77, 64)), x.new_ones((1, 64)))
    plain = model.forward
    injected = []

    def interrupt(*args):
        output = plain(*args)  # Dropout has already consumed RNG.
        if model.lora_down.weight is not original[0] and torch.cuda.is_current_stream_capturing() == during_capture:
            injected.append(True)
            raise torch.cuda.OutOfMemoryError("simulated")
        return output

    try:
        with torch.autocast("cuda"):
            graph(*inputs).sum().backward()
        start = torch.cuda.get_rng_state()
        with torch.autocast("cuda"):
            expected = model(*inputs)
        end = torch.cuda.get_rng_state()
        torch.cuda.set_rng_state(start)
        monkeypatch.setattr(model, "forward", interrupt)
        if during_capture:
            with pytest.raises(torch.cuda.OutOfMemoryError, match="simulated"), torch.autocast("cuda"):
                graph(*inputs)
            assert graph.failure == {"stage": "capture", "resolution": "512x512"}
            assert torch.equal(torch.cuda.get_rng_state(), start)
            assert graph.eager_counts == {"first_use": 1}
        else:
            with torch.autocast("cuda"):
                actual = graph(*inputs)
            assert graph.eager_counts == {"first_use": 1, "prepare_oom": 1}
            same_bytes(expected, actual)
            assert torch.equal(torch.cuda.get_rng_state(), end)
        assert injected == [True]
        assert not graph.buckets and all(a is b for a, b in zip(model.parameters(), original))
    finally:
        graph.close()


def adam_pair(monkeypatch):
    if pytest.importorskip("bitsandbytes").__version__ != BNB_VERSION:
        pytest.skip("requires the verified bitsandbytes version")
    from library import adam_unet_pack
    from library.adamw8bit_fast import AdamW8bitFast

    # Exercise more than one U-Net chunk with both 8-bit and 32-bit states.
    monkeypatch.setattr(adam_unet_pack, "_CHUNK", 8192)
    shapes = [(4, 640), (1280, 4), (4, 2048), (1024, 4), (4, 1280), (640, 4), (4, 1024), (1280, 4)]
    source = [torch.randn(shape, device="cuda") for shape in shapes]
    optimizers = []
    for use_pack in (False, True):
        ps = [torch.nn.Parameter(t.clone()) for t in source]
        modules = [NS(lora_down=NS(weight=a), lora_up=NS(weight=b)) for a, b in zip(ps[::2], ps[1::2])]
        other = torch.nn.Parameter(torch.ones(4096, device="cuda"))
        opt = AdamW8bitFast([dict(params=[other]), dict(params=ps)], lr=3e-4, betas=(0.9, 0.98))
        opt.use_fp32_state([ps[1]])  # Same override mechanism as kv_up
        if use_pack:
            opt.unet_pack = adam_unet_pack.AdamUnetPack(opt, modules)
        optimizers.append((opt, [other, *ps]))
    return optimizers


def test_packed_values_state_replacement_missing_gradient_and_clock(monkeypatch):
    (original, a), (new, b) = adam_pair(monkeypatch)
    expected = ["initial", "packed", "packed", "state_replaced", "packed", "gradient", "step_mismatch"]
    for i, outcome in enumerate(expected):
        if outcome == "state_replaced":
            state = new.state[b[-1]]
            state["state1"] = state["state1"].clone()
        for p, q in zip(a, b):
            grad = None if outcome == "gradient" and p is a[-1] else torch.randn_like(p)
            p.grad = grad
            q.grad = grad.clone() if grad is not None else None
        for opt in (original, new):
            opt.param_groups[1]["lr"] = i * 0.0001
            opt.step()
        assert new.unet_pack.last == outcome
        for p, q in zip(a, b):
            same_bytes(p, q)
            assert original.state[p].keys() == new.state[q].keys()
            for k, value in original.state[p].items():
                if torch.is_tensor(value):
                    same_bytes(value, new.state[q][k])
                else:
                    assert new.state[q][k] == value
    assert new.unet_pack.summary()["packed"] == 3
    assert set(new.state_dict()) == set(original.state_dict())


def test_failure_after_a_packed_write_never_retries(monkeypatch):
    _, (opt, params) = adam_pair(monkeypatch)
    from library import adam_unet_pack

    for p in params:
        p.grad = torch.randn_like(p)
    opt.step()
    real = adam_unet_pack._Chunk.update

    def fail_after_write(chunk, group, step):
        real(chunk, group, step)
        raise RuntimeError("partial update")

    monkeypatch.setattr(adam_unet_pack._Chunk, "update", fail_after_write)
    with pytest.raises(RuntimeError, match="partial update"):
        opt.step()
    assert {opt.state[p]["step"] for p in params[1:]} == {1, 2}
    assert opt.unet_pack.used == 0
