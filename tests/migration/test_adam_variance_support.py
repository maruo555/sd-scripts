"""Synthetic checks for the TE1 second-moment fallback."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from library.adam_update_bound import AdamUpdateBound, supported_update
from library.avg_training import reset_optimizer_moments


def test_factor_uses_unbounded_move_and_preserves_rounding_direction():
    # A factor of 1/2 on a raw step of 4 still reaches a limit of 1.
    before = torch.zeros(3)
    move = torch.tensor([4., .5, .5], dtype=torch.float64)
    safe = torch.tensor([1., .5, .5])
    actual = supported_update(before, safe, move, torch.tensor([True, True, False]),
                              torch.ones(3), torch.ones(3), 1, 1., 1., .75, 1e-12)
    assert torch.equal(actual, torch.tensor([1., .25, .5]))

    # The nearest FP32 value to the center is on the wrong side in both cases.
    before = torch.tensor([1., -1.])
    decay = 1 - 1e-8
    safe = torch.nextafter(before, torch.zeros_like(before))
    move = -before.double() * .1
    actual = supported_update(before, safe, move, torch.ones_like(before, dtype=torch.bool),
                              torch.zeros_like(before), torch.ones_like(before), 2, decay, .1, .999, 1e-8)
    assert torch.equal(actual, safe)


@pytest.mark.parametrize("scope, other", [("te1", "te2"), ("te2", "te1")])
def test_arm_continue_release_and_clear_without_modifying_native_moments(scope, other):
    p = torch.nn.Parameter(torch.zeros(4))
    cfg = dict(lr=0., betas=(.9, .999), eps=1e-8, weight_decay=0., skip_zeros=False,
               optim_bits=8, min_8bit_size=4)
    opt = SimpleNamespace(state={}, param_groups=[dict(params=[p])], get_config=lambda *args: cfg,
                          decay_after_update=True)
    owners = {id(p): scope}
    flags = {"support_" + scope: True}
    with pytest.raises(ValueError, match=scope.upper()):
        AdamUpdateBound(opt, {id(p): other}, apply=True, log=False, **flags)
    bound = AdamUpdateBound(opt, owners, apply=True, log=False, **flags)

    @torch.no_grad()
    def update(move, m=(1, 1, 1, 1), v=(0, 0, 0, 0)):
        saved = bound.before(opt)
        state = opt.state.setdefault(p, {"step": 0})
        state["step"] += 1
        codes = [torch.tensor(values, dtype=torch.uint8) for values in (m, v)]
        state["state1"], state["state2"] = [x.clone() for x in codes]
        p.add_(torch.tensor(move))
        bound.after(opt, saved)
        assert all(torch.equal(codes[j], state[f"state{j+1}"]) for j in range(2))
        return state["bound_active"].tolist()

    p.grad = torch.ones_like(p)
    assert update([0.]*4, m=(1, 127, 1, 1), v=(0, 0, 1, 0)) == [0]*4
    assert torch.allclose(opt.state[p]["bound_variance"], torch.full_like(p, .001))
    p.grad = None
    assert bound.before(opt) == []
    assert opt.state[p]["step"] == 1
    cfg["lr"] = .001
    p.grad = torch.zeros_like(p)
    assert update([.1, .1, .1, .0005]) == [1, 0, 0, 0]
    assert 0 <= p[0] < 1e-6 and p[1] == p[2] > .001 and p[3] == .0005
    # The averaging controller preserves bitsandbytes history. Its auxiliary
    # state must have the same lifetime, including on an average adoption.
    snapshot = deepcopy(opt.state[p])
    reset_optimizer_moments(opt)
    for key in ("state1", "state2", "bound_active", "bound_variance"):
        assert torch.equal(opt.state[p][key], snapshot[key])
    assert update([.0005]*4, m=(127, 1, 1, 1)) == [1, 0, 0, 0]
    assert p[0] < 1e-6
    assert update([.0005]*4) == [0]*4
    assert update([.0005]*4) == [0]*4
    assert p[0] > .00099
    opt.state.clear()
    assert update([.0005]*4) == [0]*4
    assert not opt.state[p]["bound_variance"].any()
    del opt.state[p]["bound_variance"]
    with pytest.raises(ValueError, match="history"):
        bound.before(opt)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_bnb_history_roundtrip_logging_and_scope():
    pytest.importorskip("bitsandbytes")
    from library.adamw8bit_fast import AdamW8bitFast

    def run(enabled, log, reload):
        p, te2 = [torch.nn.Parameter(torch.zeros(4096, device="cuda")) for _ in range(2)]
        owners = {id(p): "te1", id(te2): "te2"}

        def make(state=None):
            opt = AdamW8bitFast([p, te2], lr=0.)
            if state is not None:
                opt.load_state_dict(state)
            opt.adam_update_bound = AdamUpdateBound(opt, owners, apply=True, log=log, support_te1=enabled)
            return opt

        opt = make()
        cpu, cuda = torch.get_rng_state(), torch.cuda.get_rng_state()
        for param in (p, te2):
            param.grad = torch.ones_like(param)
        opt.step()
        opt.param_groups[0]["lr"] = .001
        for param in (p, te2):
            opt.state[param]["state2"].zero_()
            param.grad.zero_()
        opt.step()
        if reload:
            opt = make(deepcopy(opt.state_dict()))
        opt.step()
        assert torch.equal(cpu, torch.get_rng_state()) and torch.equal(cuda, torch.cuda.get_rng_state())
        assert "bound_variance" not in opt.state[te2]
        assert ("bound_variance" in opt.state[p]) == enabled
        return p.detach(), te2.detach(), opt.state[p]

    control, other, native = run(False, True, False)
    assert torch.equal(control, other)
    corrected, _, _ = run(True, False, False)
    assert (corrected.abs() < control.abs()).all()
    for reload in (False, True):
        w, te2, state = run(True, True, reload)
        assert torch.equal(w, corrected) and torch.equal(te2, other)
        for key, val in native.items():
            assert torch.equal(val, state[key]) if torch.is_tensor(val) else val == state[key]
