"""Isolated tests for text encoder gradient share limiting."""
from types import SimpleNamespace

import pytest
import torch

from library.adam_gradient_share import EncoderShareLimit
from library.adam_update_bound import AdamUpdateBound


def test_share_limit_tracks_actual_gradients_and_restores_on_failure():
    p, q, te2 = [torch.nn.Parameter(torch.zeros(3)) for _ in range(3)]
    opt = SimpleNamespace(param_groups=[dict(params=[p, q, te2])], state={})
    bound = SimpleNamespace(targets=[(0, i, scope, id(t)) for i, (scope, t) in
                                     enumerate([("te1", p), ("te1", q), ("te2", te2)])],
                            fixed_betas={id(p): (.9, .8), id(q): (.9, .7)}, calls=0)
    gate = EncoderShareLimit("te1", .9)
    for i in range(1, 17):
        p.grad = torch.full_like(p, 100. if i == 16 else 1.)
        q.grad = torch.ones_like(q)
        with gate.adjust(opt, bound):
            assert gate.last[1] == 1.
            for t in (p, q):
                opt.state.setdefault(t, {})["step"] = i
            bound.calls += 1
    te2.grad = torch.ones_like(te2)
    g = p.grad = torch.full_like(p, 10000.)
    h = q.grad = -g
    prior = .8 * opt.state[p]["te1_second_moment_sum"] + .7 * opt.state[q]["te1_second_moment_sum"]
    with pytest.raises(RuntimeError, match="cancelled"):
        with gate.adjust(opt, bound):
            assert 0 < gate.last[1] < 1
            raise RuntimeError("cancelled")
    assert p.grad is g and q.grad is h and gate.hits == 0
    with gate.adjust(opt, bound):
        assert torch.equal(p.grad, -q.grad) and torch.equal(te2.grad, torch.ones_like(te2))
        part = .2 * p.grad.double().square().sum() + .3 * q.grad.double().square().sum()
        assert float(part / (prior + part)) == pytest.approx(.9)
        for t in (p, q):
            opt.state[t]["step"] += 1
        bound.calls += 1
    assert p.grad is g and q.grad is h and gate.hits == 1
    assert sum(opt.state[t]["te1_second_moment_sum"] for t in (p, q)) == pytest.approx(prior + float(part))
    assert te2 not in opt.state
    p.grad = q.grad = None
    with gate.adjust(opt, bound):
        assert gate.last is None
    p.grad = torch.zeros_like(p)
    del opt.state[p]["te1_second_moment_sum"]
    with pytest.raises(ValueError, match="history"):
        with gate.adjust(opt, bound):
            pytest.fail("missing history was accepted")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_share_limit_matches_manual_scaling_with_variance_support():
    pytest.importorskip("bitsandbytes")
    from library.adamw8bit_fast import AdamW8bitFast

    def run(limit):
        p, te2 = [torch.nn.Parameter(torch.zeros(4096, device="cuda")) for _ in range(2)]
        opt = AdamW8bitFast([p, te2], lr=0.)
        bound = AdamUpdateBound(opt, {id(p): "te1", id(te2): "te2"}, apply=True, log=True,
                                support_te1=True, share_limit=limit)
        opt.adam_update_bound = bound
        rng = torch.cuda.get_rng_state()
        for i in range(1, 20):
            opt.param_groups[0]["lr"] = 0. if i == 1 else .001
            g = torch.full_like(p, 1000. if i == 17 else 1.)
            p.grad, te2.grad = g, g.clone()
            if i == 17 and limit is None:
                # Previous history for sixteen unit gradients, decayed once more.
                p.grad = g * ((.999 * (1 - .999**16) * 99 / (.001 * 1000**2)) ** .5)
            original = p.grad
            opt.step()
            assert p.grad is original and torch.equal(te2.grad, g)
        if limit is not None:
            assert bound.share_limits["te1"].hits == 1
            assert "te1_second_moment_sum" not in opt.state[te2]
        assert torch.equal(rng, torch.cuda.get_rng_state())
        return p.detach(), te2.detach(), opt.state[p]

    p, q, state = run(.99)
    ref, ref2, expected = run(None)
    assert torch.equal(p, ref) and torch.equal(q, ref2)
    for k in ("bound_variance", "bound_active", "state1", "state2", "absmax1", "absmax2"):
        assert torch.equal(state[k], expected[k])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_independent_encoder_limits_and_restore_on_second_failure():
    pytest.importorskip("bitsandbytes")
    from library.adamw8bit_fast import AdamW8bitFast

    def run(enabled):
        ps = [torch.nn.Parameter(torch.zeros(4096, device="cuda")) for _ in range(3)]
        opt = AdamW8bitFast(ps, lr=.0001)
        bound = AdamUpdateBound(
            opt, {id(ps[0]): "te1", id(ps[1]): "te2"}, apply=True, log=False,
            support_te1=True, support_te2=True, share_limit=.95 if enabled else None,
            share_limit_te2=.90 if enabled else None,
        )
        opt.adam_update_bound = bound
        rng = torch.cuda.get_rng_state()
        for step in range(1, 20):
            for p in ps:
                p.grad = torch.ones_like(p)
            if step == 17:
                for p in ps:
                    p.grad.fill_(1000.)
                if not enabled:
                    for p, ratio in zip(ps, (19, 9)):
                        p.grad.mul_((.999 * (1 - .999**16) * ratio / (.001 * 1000**2)) ** .5)
                else:
                    saved = opt.state[ps[1]].pop("te2_second_moment_sum")
                    originals = [p.grad for p in ps]
                    with pytest.raises(ValueError, match="TE2"):
                        opt.step()
                    assert all(p.grad is g for p, g in zip(ps, originals))
                    assert bound.calls == 16 and all(gate.hits == 0 for gate in bound.share_limits.values())
                    opt.state[ps[1]]["te2_second_moment_sum"] = saved
            original = [p.grad for p in ps]
            opt.step()
            assert all(p.grad is g for p, g in zip(ps, original))
        assert torch.equal(torch.cuda.get_rng_state(), rng)
        if enabled:
            assert [bound.share_limits[key].hits for key in ("te1", "te2")] == [1, 1]
            assert "te2_second_moment_sum" not in opt.state[ps[0]]
            assert "te1_second_moment_sum" not in opt.state[ps[1]]
        assert "bound_variance" not in opt.state[ps[2]]
        return [(p.detach(), opt.state[p]) for p in ps]

    for (p, actual), (q, expected) in zip(run(True), run(False)):
        assert torch.equal(p, q)
        for key in ("state1", "state2", "absmax1", "absmax2", "bound_variance", "bound_active"):
            if key in expected:
                assert torch.equal(actual[key], expected[key])
