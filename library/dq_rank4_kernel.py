"""SDXL LoRA rank-4 FP16 projection, channel RMS, stochastic rounding and residual add.

The caller checks the device, shape and dtype before importing this module.
"""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["rows"], do_not_specialize_on_alignment=["rows"])
def _rank4_kernel(
    z_ptr, weight_ptr, rand_ptr, base_ptr, output_ptr, rows, channels,
    factor, range_mul, limit, eps, SEGMENTS: tl.constexpr, SMALL_C: tl.constexpr,
):
    # 16 output channels per tile, with four real and twelve zero K lanes.
    c = tl.program_id(0) * 16 + tl.arange(0, 16)
    k = tl.arange(0, 16)
    weight = tl.load(weight_ptr + c[None, :] * 4 + k[:, None], k[:, None] < 4, other=0.0)
    lane = tl.arange(0, 128)
    if SMALL_C:
        # Reproduce the 1D reduction tree of _scale_bits_channel_rms_kernel
        # on SM120. Wider layers already use a 16-column tile in triton_quant.
        order = (lane % 16) * 2 + lane // 64 + (lane // 16 % 4) * 32
    else:
        order = lane

    sums = tl.full((128, 16), 0.0, tl.float32)
    deltas = ()
    for i in tl.static_range(0, SEGMENTS):
        r = order + i * 128
        z = tl.load(z_ptr + r[:, None] * 4 + k[None, :], (r[:, None] < rows) & (k[None, :] < 4), other=0.0)
        projected = tl.dot(z, weight, out_dtype=tl.float32).to(tl.float16)
        delta = (projected.to(tl.float32) * factor).to(tl.float16)
        deltas = deltas + (delta,)
        x = delta.to(tl.float32)
        sums += x * x
    scale = tl.sqrt(tl.sum(sums, axis=0) / rows + eps) * range_mul / limit

    for j in tl.static_range(0, SEGMENTS):
        r = order + j * 128
        offsets = r[:, None] * channels + c[None, :]
        mask = r[:, None] < rows
        u = tl.load(rand_ptr + offsets, mask, other=1.0)
        x = deltas[j].to(tl.float32)
        y = tl.div_rn(x, scale[None, :])
        floor = tl.floor(y)
        prob = tl.minimum(tl.maximum(y - floor, 0.0), 1.0)
        q = floor + (u < prob).to(tl.float32)
        rounded = (tl.minimum(tl.maximum(q, -127), 127) * scale[None, :]).to(tl.float16)
        # Keep BOTH intermediate FP16 roundings of x + (rounded - x).detach().
        correction = (rounded.to(tl.float32) - x).to(tl.float16)
        restored = (x + correction.to(tl.float32)).to(tl.float16)
        base = tl.load(base_ptr + offsets, mask, other=0.0).to(tl.float32)
        tl.store(output_ptr + offsets, base + restored.to(tl.float32), mask)


def launch(z, weight, base, rand, factor, range_mul):
    _, rows, channels = base.shape
    out = torch.empty_like(base)
    segments = triton.cdiv(triton.next_power_of_2(rows), 128)
    _rank4_kernel[(channels // 16,)](
        z, weight, rand, base, out, rows, channels, factor, range_mul, 127.0, 1e-8,
        SEGMENTS=segments, SMALL_C=channels < 4096, num_warps=8,
    )
    return out
