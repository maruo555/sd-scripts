"""U-Net K/V state selection must not change any other Adam update."""

from types import SimpleNamespace as NS

import pytest
import torch

pytest.importorskip("bitsandbytes")
from library.adam_unet_state import configure_kv_up
from library.adamw8bit_fast import AdamW8bitFast
from library.adamw_bnb import AdamWBnb


def layer(name, param):
    return NS(lora_name=name, lora_up=NS(weight=param))


def make_case(device):
    def param(n=4096):
        return torch.nn.Parameter(torch.linspace(-0.2, 0.3, n, device=device))

    k, v, small, q, self_k, down, te = (param(n) for n in (4096, 5120, 2560, 4096, 4096, 8192, 4096))
    layers = [layer("lora_unet_input_blocks_4_1_transformer_blocks_0_" + name, p)
              for name, p in zip(("attn2_to_k", "attn2_to_v", "attn2_to_q", "attn1_to_k"), (k, v, q, self_k))]
    layers[0].lora_down = NS(weight=down)
    layers.append(layer("lora_unet_output_blocks_1_1_transformer_blocks_0_attn2_to_v", small))
    layers.append(layer("lora_te1_unused_attn2_to_k", te))
    return NS(unet_loras=layers), [k, v, small, q, self_k, down, te]


def make_opt(params, cls=AdamW8bitFast):
    return cls([{"params": [params[0], *params[2:4]]}, {"params": [params[1], *params[4:]]}], lr=3e-4)


def test_local_precision_selection_and_untouched_shared_settings():
    net, params = make_case("cpu")
    fast = make_opt(params)
    plain = make_opt(params)
    assert configure_kv_up(net, fast) == dict(promoted=2, elements=9216, already_fp32=1)
    for gi, group in enumerate(fast.param_groups):
        for pi, p in enumerate(group["params"]):
            cfg = fast.get_config(gi, pi, group)
            assert cfg["optim_bits"] == (32 if p is params[0] or p is params[1] else 8)
            assert plain.get_config(gi, pi, plain.param_groups[gi])["optim_bits"] == 8
    assert not fast.state and not plain.state
    with pytest.raises(ValueError, match="no trainable"):
        configure_kv_up(NS(unet_loras=[]), plain)
    with pytest.raises(ValueError, match="AdamW8bitFast"):
        configure_kv_up(net, make_opt(params, AdamWBnb))
    plain.state[params[0]]["step"] = 3
    with pytest.raises(ValueError, match="existing state"):
        configure_kv_up(net, plain)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA optimizer kernels")
def test_real_kv_up_matches_32bit_and_remainder_matches_8bit():
    net, mix = make_case("cuda")
    _, fast = make_case("cuda")
    _, fp = make_case("cuda")
    a, b, c = make_opt(mix), make_opt(fast), make_opt(fp, AdamWBnb)
    configure_kv_up(net, a)
    for i in range(1, 6):
        for x, y, z in zip(mix, fast, fp):
            g = torch.sin(torch.arange(x.numel(), device="cuda") * (0.001 + i * 0.003))
            for p in (x, y, z):
                p.grad = g.clone()
        for opt in (a, b, c):
            opt.step()
        for j, (x, y, z) in enumerate(zip(mix, fast, fp)):
            target, owner = (z, c) if j < 2 else (y, b)
            assert torch.equal(x, target)
            for key in ("state1", "state2"):
                state = a.state[x][key]
                assert state.dtype == (torch.float32 if j < 3 else torch.uint8)
                assert torch.equal(state, owner.state[target][key])
    assert not torch.equal(fast[0], fp[0])
    assert not torch.equal(fast[-1], fp[-1])
