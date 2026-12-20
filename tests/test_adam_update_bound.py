"""Synthetic tests for the SDXL text-encoder AdamW update limit."""
from types import SimpleNamespace

import pytest
import torch

from library.adam_update_bound import AdamUpdateBound, adam_ratio_limit, limit_update


@pytest.mark.parametrize("step", [1, 2, 68, 5000])
@pytest.mark.parametrize("betas", [(0.9, 0.999), (0.5, 0.25), (0.0, 0.95), (0.7, 0.49)])
def test_bound_is_sharp_for_unquantized_adam(step, betas):
    b1, b2 = betas
    i = torch.arange(step, dtype=torch.float64)
    a = (1 - b1) * b1**i / (1 - b1**step)
    b = (1 - b2) * b2**i / (1 - b2**step)
    meaningful = b > 1e-260
    if not meaningful.all():
        # Avoid double underflow in the independent reference.
        if b1 * b1 == pytest.approx(b2):
            expected = (1 - b1) / (1 - b1**step) * ((1 - b2**step) / (1 - b2) * step)**0.5
            assert adam_ratio_limit(step, *betas) == pytest.approx(expected)
            return
    a, b = a[meaningful], b[meaningful]
    g = a / b
    attained = (g @ a) / (g.square() @ b).sqrt()
    assert adam_ratio_limit(step, *betas) == pytest.approx(attained.item(), rel=1e-10)


def test_clipping_respects_decay_center_sign_and_roundoff():
    pre = torch.tensor([1., 1., 1., 1., 1., 1.])
    post = torch.tensor([1., 0.95, 0.5, 1.2, float("inf"), 1.0000001])
    safe, mask, _ = limit_update(pre, post, 0.9, 0.1)
    assert mask.tolist() == [False, False, True, True, False, False]
    assert torch.equal(safe[~mask], post[~mask])
    assert torch.equal(safe[mask], torch.tensor([0.8, 1.0]))


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("support", [False, True])
def test_decay_order_changes_the_radius_but_not_the_center(late, support):
    p = torch.nn.Parameter(torch.tensor([.5, -.5]))
    p.grad = torch.ones_like(p)
    cfg = dict(betas=(.9, .999), lr=.125, weight_decay=.5, eps=1e-8, skip_zeros=False,
               optim_bits=8, min_8bit_size=2)
    opt = SimpleNamespace(param_groups=[dict(params=[p])], state={}, get_config=lambda *args: cfg,
                          decay_after_update=late)
    bound = AdamUpdateBound(opt, {id(p): "te1"}, apply=True, log=True, support_te1=support)
    saved = bound.before(opt)
    decay = 1 - cfg["lr"] * cfg["weight_decay"]
    center = p.detach().clone() * decay
    radius = cfg["lr"] * decay if late else cfg["lr"]
    codes = torch.zeros(2, dtype=torch.uint8)
    opt.state[p] = dict(step=1, state1=codes, state2=codes.clone())
    with torch.no_grad():
        p.copy_(center + torch.tensor([1., -1.]))
    bound.after(opt, saved)
    row, = bound.take_rows(1, 1)
    assert row["limit"] == pytest.approx(radius)
    assert row["over_count"] == 2
    assert torch.equal(p, center + torch.tensor([radius, -radius]))

    # A proposal between the two radii should arm variance support only
    # with post-update decay. The history comes from the same first step.
    p.grad.fill_(.5)
    saved = bound.before(opt)
    opt.state[p]["step"] = 2
    center = p.detach().clone() * decay
    raw = center + torch.tensor([.122, -.122])
    with torch.no_grad():
        p.copy_(raw)
    bound.after(opt, saved)
    row, = bound.take_rows(1, 2)
    assert row["over_count"] == (2 if late else 0)
    if not late:
        assert torch.equal(p, raw)
    elif not support:
        expected = radius * adam_ratio_limit(2, .9, .999)
        assert torch.allclose((p - center).abs(), torch.full_like(p, expected))
    else:
        assert opt.state[p]["bound_active"].tolist() == [1, 1]
        assert torch.allclose((p - center).abs(), torch.full_like(p, .122 * .5 / (.999 + .25) ** .5))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_bound_matches_the_installed_blockwise_cuda_decay_order():
    bnb = pytest.importorskip("bitsandbytes")
    from library.adamw8bit_fast import AdamW8bitFast

    # Large, exactly representable lr and decay make the two orders distinct.
    # Measure the adaptive displacement in the same kernel: its first step
    # need not be exactly one lr even for a unit gradient.
    init = torch.full((4096,), .5, device="cuda")
    init[1::2].neg_()
    stock_p, fast_p = [torch.nn.Parameter(init.clone()) for _ in range(2)]
    delta = torch.nn.Parameter(torch.zeros_like(init))
    unscaled = bnb.optim.AdamW8bit([delta], lr=.125, weight_decay=0.)
    stock = bnb.optim.AdamW8bit([stock_p], lr=.125, weight_decay=.5)
    fast = AdamW8bitFast([fast_p], lr=.125, weight_decay=.5)
    bound = AdamUpdateBound(fast, {id(fast_p): "te2"}, apply=True, log=True, support_te2=True)
    fast.adam_update_bound = bound
    delta.grad = stock_p.grad = fast_p.grad = init.sign()
    unscaled.step()
    stock.step()
    fast.step()
    row, = bound.take_rows(1, 1)
    decay = 1 - .125 * .5
    late = (init + delta.detach()) * decay
    early = init * decay + delta.detach()
    assert (late - early).abs().min() > .007
    expected = late if bound.decay_after_update else early
    torch.testing.assert_close(stock_p.detach(), expected, rtol=0., atol=torch.finfo(init.dtype).eps)
    assert row["limit"] == pytest.approx(.125 * (decay if bound.decay_after_update else 1.))
    assert row["over_count"] == 0
    assert torch.equal(stock_p, fast_p)


@pytest.mark.parametrize("apply,log", [(False, True), (True, False), (True, True)])
def test_scope_state_counters_and_skips(apply, log):
    params = [torch.nn.Parameter(torch.zeros(4)) for _ in range(5)]
    te1, te2, small, inactive, unet = params
    state = {p: dict(step=n, state1=torch.full((4,), 100, dtype=torch.uint8),
                     state2=torch.zeros(4, dtype=torch.uint8)) for p, n in zip(params, (1, 70, 6, 0, 20))}
    state[small]["state1"] = state[small]["state1"].float()
    config = dict(betas=(0.9, 0.999), lr=1e-3, weight_decay=0.01, skip_zeros=False)
    opt = SimpleNamespace(param_groups=[dict(params=params)], state=state, get_config=lambda *args: config,
                          decay_after_update=True)
    for p in params:
        if p is not inactive:
            p.grad = torch.ones_like(p)
    owners = {id(p): "te2" if p is te2 else "te1" for p in params[:-1]}
    bound = AdamUpdateBound(opt, owners, apply=apply, log=log)
    for i in (1, 2):
        saved = bound.before(opt)
        with torch.no_grad():
            for p in params:
                if p.grad is not None:
                    p.add_(0.5)
                    state[p]["step"] += 1
        bound.after(opt, saved)
        out = bound.take_rows(1, i)
        assert bound.take_rows(1, i+1) == []
        if log:
            assert [r["tensor_step"] for r in out] == [1 + i, 70 + i]
            assert all(r["over_count"] == 4 and r["max_streak"] == i for r in out)
            assert all(r["prior_m_only_codes"] == 4 for r in out)
        else:
            assert not out
        assert inactive.count_nonzero() == 0
        for p in (small, unet):
            assert (p == i * 0.5).all()
        if apply:
            assert te1[0] < te2[0] < .01
        else:
            assert (te1 == te2).all() and (te2 == i * 0.5).all()
    config["lr"] = 0.0
    assert bound.before(opt) == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_real_bnb_synthetic_outlier_and_zero_lr():
    pytest.importorskip("bitsandbytes")
    from library.adamw8bit_fast import AdamW8bitFast

    def run(apply, log):
        p, unet = [torch.nn.Parameter(torch.zeros(4096, device="cuda")) for _ in range(2)]
        opt = AdamW8bitFast([p, unet], lr=0.0)
        if apply or log:
            opt.adam_update_bound = AdamUpdateBound(opt, {id(p): "te1"}, apply=apply, log=log)
        cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        for param in (p, unet):
            param.grad = torch.ones_like(param)
        opt.step()
        assert not p.count_nonzero()
        opt.param_groups[0]["lr"] = 1e-3
        for param in (p, unet):
            opt.state[param]["state2"].zero_()
            param.grad.zero_()
        opt.step()
        assert torch.equal(cpu_rng, torch.get_rng_state()) and torch.equal(cuda_rng, torch.cuda.get_rng_state())
        return p.detach(), unet.detach(), opt.state[p], opt.adam_update_bound

    original, reference, state, _ = run(False, False)
    observed, u1, _, observer = run(False, True)
    limited, u2, final, bound = run(True, True)
    plain, u3, _, no_log = run(True, False)
    assert torch.equal(original, observed) and torch.equal(plain, limited)
    assert no_log.take_rows(1, 2) == []
    assert all(torch.equal(reference, u) for u in (u1, u2, u3))
    assert original.abs().min() > 0.01
    decay = 1 - 1e-3 * .01 if bound.decay_after_update else 1.
    assert float(limited.abs().max()) == pytest.approx(1e-3 * decay * adam_ratio_limit(2, .9, .999))
    assert all(torch.equal(v, final[k]) if torch.is_tensor(v) else v == final[k] for k, v in state.items())
    for instance in (observer, bound):
        row, = instance.take_rows(1, 2)
        assert row["over_count"] == 4096 and row["tensor_step"] == 2


def test_one_way_runs_count_crossings_once_and_reset_on_reversal():
    p = torch.nn.Parameter(torch.zeros(2))
    p.grad = torch.ones_like(p)
    state = dict(step=1, state1=torch.ones(2, dtype=torch.uint8), state2=torch.zeros(2, dtype=torch.uint8))
    cfg = dict(betas=(.9, .999), lr=.001, weight_decay=0., skip_zeros=False)
    opt = SimpleNamespace(state={p: state}, param_groups=[dict(params=[p])], get_config=lambda *args: cfg,
                          decay_after_update=True)
    guard = AdamUpdateBound(opt, {id(p): "te1"}, apply=False, log=True)
    for n in range(1, 132):
        batches = guard.before(opt)
        state["step"] += 1
        with torch.no_grad():
            p.add_(torch.tensor([1. if n <= 129 else -1., (-1.)**n]))
        guard.after(opt, batches)
        row, = guard.take_rows(1, n)
        assert row["max_streak"] == n
        assert row["max_same_direction"] == (n if n <= 129 else n - 129)
        for event in (8, 32, 128):
            assert row[f"reached_{event}"] == int(n == event)


def test_zero_lr_establishes_fixed_betas_before_positive_lr():
    p = torch.nn.Parameter(torch.ones(2))
    p.grad = torch.ones_like(p)
    cfg = dict(betas=(0.85, 0.99), lr=0., weight_decay=0., skip_zeros=False, optim_bits=8, min_8bit_size=2)
    opt = SimpleNamespace(param_groups=[dict(params=[p])], state={}, get_config=lambda *args: cfg,
                          decay_after_update=True)
    bound = AdamUpdateBound(opt, {id(p): "te1"}, apply=False, log=True)
    assert bound.before(opt) == []
    cfg.update(betas=(0.95, 0.99), lr=0.001)
    with pytest.raises(ValueError, match="fixed betas"):
        bound.before(opt)
    assert not opt.state and torch.equal(p, torch.ones_like(p))


def test_reject_unsupported_path_and_empty_coverage():
    p = torch.nn.Parameter(torch.ones(4))
    cfg = dict(betas=(0.9, 0.999), skip_zeros=False, optim_bits=8, min_8bit_size=4)
    opt = SimpleNamespace(param_groups=[dict(params=[p])], state={}, get_config=lambda *args: cfg,
                          decay_after_update=True)

    def create():
        return AdamUpdateBound(opt, {id(p): "te2"}, apply=True, log=False)

    assert create().coverage["te2"]["eligible"] == 1
    cfg["block_wise"] = False
    with pytest.raises(ValueError, match="blockwise"):
        create()
    cfg.update(block_wise=True, min_8bit_size=5)
    with pytest.raises(ValueError, match="min_8bit_size"):
        create()
    cfg.update(min_8bit_size=4)
    p.requires_grad_(False)
    with pytest.raises(ValueError, match="frozen"):
        create()
