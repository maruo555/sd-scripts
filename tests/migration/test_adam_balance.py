"""The balanced presets only correct current, selected 8-bit displacements."""
from types import SimpleNamespace

import pytest
import torch

from library.adam_update_bound import AdamUpdateBound, _previous_variance, balance_update


def test_band_endpoints_fallback_direction_protection_and_ceiling():
    # Construct exact denominator ratios using a zero current gradient and beta2=1/2.
    r = torch.tensor([.9, 1.1, .5, 2., 2., .5, 2., .5, .5, 2., float("nan"), float("inf")])
    prev = 2 * r.square()
    before = torch.zeros_like(r)
    std = torch.ones_like(r)
    std[6] = 0
    move = torch.ones_like(r).double()
    move[5] = -1
    move[8] = 4
    move[9] = float("inf")
    protected = torch.zeros_like(r, dtype=torch.bool)
    protected[4] = protected[7] = True
    for sign in (1, -1):
        result, ratio = balance_update(before, sign * std, sign * move, prev, before, torch.ones_like(r),
                                       2, 1., 4., .5, 1.e-12, protected)
        assert torch.equal(ratio[:2], r[:2])
        expected = torch.tensor([1., 1., .5, 1.25, 1., 1., 0., .5, 1.25, 1., 1., 1.])
        assert torch.equal(result, sign * expected)


def test_cap_around_decay_center_and_fallback_if_fp32_rounds_past_it():
    before = torch.tensor([2., 2., 2.])
    # Two ulps above 1 round to the even neighbor. Three ulps scaled by
    # 1.25 round up to four, which must fall back to the original three.
    ulp = torch.finfo(torch.float32).eps
    std = torch.tensor([1.5, 1. + 2 * ulp, 1. + 3 * ulp])
    result, _ = balance_update(before, std, std.double() - 1, torch.full_like(std, 8.), torch.zeros_like(std),
                               torch.ones_like(std), 2, .5, .5625, .5, 1.e-8, torch.zeros_like(std, dtype=torch.bool))
    assert torch.equal(result, torch.tensor([1.5625, std[1], std[2]]))


def test_variance_decode_respects_partial_blocks_and_per_tensor_tables():
    table = torch.arange(256, dtype=torch.float32)

    def state(n, scales, qmap=table):
        return dict(state2=torch.ones(n, dtype=torch.uint8), absmax2=torch.tensor(scales), qmap2=qmap)

    for states in ([state(256, [2.]), state(256, [3.])],
                   [state(257, [2., 4.]), state(255, [3.], 2 * table)]):
        codes = torch.cat([s["state2"] for s in states])
        v = _previous_variance(states, codes)
        assert torch.equal(v[:256], torch.full((256,), 2.))
        assert v[256] == (4. if states[0]["state2"].numel() == 257 else 3.)
        assert v[-1] == 3 * states[1]["qmap2"][1]
        for s in states:
            s["absmax2"].zero_()
        assert (v > 0).all()
    with pytest.raises(RuntimeError, match="256-element"):
        _previous_variance([state(257, [2.])], torch.ones(257, dtype=torch.uint8))
    with pytest.raises(RuntimeError, match="256-element"):
        _previous_variance([state(256, [2.], table.view(16, 16))], torch.ones(256, dtype=torch.uint8))


@torch.no_grad()
def test_balance_uses_pre_update_variance_and_the_individual_tensor_clock():
    # Start one tensor later and leave the third at LR zero. The optimizer
    # overwrites its scales before the post-update hook can read them.
    p, q, r = [torch.nn.Parameter(torch.zeros(4)) for _ in range(3)]
    cfg = dict(lr=0., betas=(.9, .5), eps=1e-12, weight_decay=0., skip_zeros=False, optim_bits=8, min_8bit_size=4)
    groups = [dict(cfg, params=[v]) for v in (p, q, r)]
    opt = SimpleNamespace(param_groups=groups, state={}, get_config=lambda gi, pi, group: group, decay_after_update=False)
    bound = AdamUpdateBound(opt, {id(v): "te2" for v in (p, q, r)}, apply=True, log=True, support_te2=True,
                            balance_scopes=("te2",))

    def advance(attempt):
        batches = bound.before(opt)
        for group in groups:
            v, = group["params"]
            if v.grad is None:
                continue
            state = opt.state.setdefault(v, dict(step=0, state1=torch.ones_like(v, dtype=torch.uint8),
                                                 state2=torch.ones_like(v, dtype=torch.uint8),
                                                 qmap2=torch.arange(256, dtype=torch.float32), absmax2=torch.zeros(1)))
            state["step"] += 1
            state["absmax2"].fill_(2. if attempt == 1 else .125)
            v.add_(group["lr"] * .125)
        bound.after(opt, batches)
        return bound.take_balance_rows(1, attempt)

    p.grad, r.grad = torch.ones_like(p), torch.ones_like(r)
    assert not advance(1)
    groups[0]["lr"] = groups[1]["lr"] = 1.
    p.grad, q.grad = torch.zeros_like(p), torch.ones_like(q)
    row, = advance(2)
    assert row["numel"] == row["ratio_high"] == row["enlarged"] == p.numel()
    assert row["tensor_step"] == 2 and row["max_factor"] == 1.25
    assert torch.equal(p, torch.full_like(p, .15625))
    assert torch.equal(q, torch.full_like(q, .125))
    assert not r.any() and opt.state[r]["bound_variance"].eq(.75).all()


def test_invalid_scope_or_missing_variance_is_rejected():
    for scope in ("te1", "other"):
        with pytest.raises(ValueError, match="variance support"):
            AdamUpdateBound(None, {}, apply=True, log=False, balance_scopes=(scope,))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("scopes", [("te2",), ("te1",), ("te1", "te2")])
def test_correct_selected_groups_only_and_leave_optimizer_state_untouched(scopes):
    pytest.importorskip("bitsandbytes")
    from library.adamw8bit_fast import AdamW8bitFast

    def run(enabled, log):
        # Include a partial block, a packed tensor and a small FP32 state.
        ps = [torch.nn.Parameter(torch.zeros(n, device="cuda")) for n in (4111, 4096, 256)]
        opt = AdamW8bitFast(ps, lr=0.)
        bound = opt.adam_update_bound = AdamUpdateBound(
            opt, {id(p): s for p, s in zip(ps, ("te1", "te2", "te2"))}, apply=True, log=log,
            support_te1=True, support_te2=True, share_limit=.98, share_limit_te2=.93, balance_scopes=enabled)
        cpu, gpu = torch.get_rng_state(), torch.cuda.get_rng_state()
        for p in ps:
            p.grad = torch.ones_like(p)
        opt.step()
        assert not bound.take_balance_rows(1, 1)
        for p in ps[:2]:
            # One half under-records v, the other over-records it.
            opt.state[p]["absmax2"][::2].mul_(.75**2)
            opt.state[p]["absmax2"][1::2].mul_(2.**2)
        for p in ps:
            p.grad.zero_()
        opt.param_groups[0]["lr"] = .001
        opt.step()
        rows = bound.take_balance_rows(1, 2)
        assert not bound.take_balance_rows(1, 3)
        assert {r["scope"] for r in rows} == (set(enabled) if log else set())
        for r in rows:
            assert r["reduced"] == r["ratio_low"] > 0
            assert 0 < r["enlarged"] <= r["ratio_high"]
            assert r["protected"] == 0 and 1. < r["max_factor"] <= 1.25
        assert torch.equal(cpu, torch.get_rng_state()) and torch.equal(gpu, torch.cuda.get_rng_state())
        return [(p.detach(), opt.state[p]) for p in ps]

    for scope, (base, expected), (active, state), (quiet, hidden) in zip(
            ("te1", "te2", "small"), run((), True), run(scopes, True), run(scopes, False)):
        assert torch.equal(active, quiet)
        assert torch.equal(base, active) == (scope not in scopes)
        assert expected.keys() == state.keys() == hidden.keys()
        for k, v in expected.items():
            if isinstance(v, torch.Tensor):
                assert torch.equal(v, state[k]) and torch.equal(v, hidden[k])
            else:
                assert v == state[k] == hidden[k]
