"""Conservative dispatch for the rank-4 SDXL training kernel. No eager Triton dependency."""
import logging
import math

import torch
from torch.nn.modules import module as module_hooks

from library.dq_triton import kernels, quantize_delta_triton

logger = logging.getLogger(__name__)

# Only the NLC layouts measured against the two original Triton reductions.
# These form 3 row tile sizes (128, 512, 2048) x 2 reduction orders.
_LAYOUTS = {
    77: (640, 768, 1280, 3072, 5120),
    **dict.fromkeys((448, 468, 480, 484, 504), (1280, 10240)),
    **dict.fromkeys((1792, 1872, 1920, 1936, 2016), (640, 5120)),
}


# Keep the build gate even if _check passes. A different compiler can change
# the reference RMS reduction order while the sampled FP16 outputs still match.
# Before extending this list, compare every layout (including rounding boundaries),
# gradients and RNG against BOTH the candidate and the pinned reference build.
# See tests/migration/README.md#dq-rank4 for the upgrade checklist.
_TORCH_VERSION = "2.9.1+cu130"
_TRITON_VERSION = "3.5.1"
_DEVICE_CAPABILITY = (12, 0)


def supported_build():
    return (
        kernels.is_triton_available() and getattr(kernels.triton, "__version__", None) == _TRITON_VERSION
        and torch.__version__ == _TORCH_VERSION
    )


def warn_unsupported_build():
    logger.warning(
        "DQ rank-4 fusion OFF: detected PyTorch %s, Triton %s. Requires PyTorch %s, Triton %s. "
        "Using original DQ. See tests/migration/README.md#dq-rank4 before changing versions.",
        torch.__version__,
        getattr(kernels.triton, "__version__", "unavailable"),
        _TORCH_VERSION,
        _TRITON_VERSION,
    )


def _plain_linear(up):
    # Bypassing Module.__call__ must not bypass hooks or a customized projection.
    return (
        type(up) is torch.nn.Linear and up.bias is None and "forward" not in vars(up) and up._compiled_call_impl is None
        and not up._forward_hooks and not up._forward_pre_hooks
        and not up._backward_hooks and not up._backward_pre_hooks
        and not module_hooks._global_forward_hooks and not module_hooks._global_forward_pre_hooks
        and not module_hooks._global_backward_hooks and not module_hooks._global_backward_pre_hooks
    )


def _eligible(up, z, base):
    if not (
        z.is_cuda and z.dtype == base.dtype == torch.float16 and z.ndim == base.ndim == 3
        and z.shape[0] == 1 and z.shape[-1] == 4 and base.shape[:2] == z.shape[:2]
        and base.shape[2] in _LAYOUTS.get(z.shape[1], ())
        and z.is_contiguous() and base.is_contiguous() and _plain_linear(up)
        and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.float16
        and not torch.backends.cuda.matmul.allow_fp16_accumulation
    ):
        return False
    w = up.weight
    return (
        w.shape == (base.shape[2], 4) and w.dtype in (torch.float32, torch.float16) and w.is_contiguous()
        and w.device == z.device == base.device and z.device.index == torch.cuda.current_device()
        and not (z.storage_offset() % 8 or base.storage_offset() % 8 or w.storage_offset() % 8)
        and not torch.cuda.is_current_stream_capturing()
    )


class _Rank4(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, weight, base, rand, factor, range_mul, launch):
        ctx.save_for_backward(z, weight)
        ctx.factor = factor
        return launch(z, weight, base, rand, factor, range_mul)

    @staticmethod
    def backward(ctx, grad):
        # The straight-through estimator passes the gradient through the delta.
        # Match the autocast linear's FP16 input and weight gradients.
        z, weight = ctx.saved_tensors
        g = (grad * ctx.factor).reshape(-1, weight.shape[0])
        dz = (g @ weight).view_as(z) if ctx.needs_input_grad[0] else None
        dw = g.T @ z.reshape(-1, 4) if ctx.needs_input_grad[1] else None
        return dz, dw, grad, None, None, None, None


@torch.no_grad()
def _check(launch, device, rows, channels, factor, mul):
    # A private generator also exercises nonzero up weights at initialization.
    # A zero base exposes the entire STE result instead of hiding tiny errors.
    gen = torch.Generator(device=device).manual_seed(109)
    z = torch.randn((1, rows, 4), generator=gen, device=device, dtype=torch.float16)
    w = torch.randn((channels, 4), generator=gen, device=device, dtype=torch.float16) * 0.025
    base = z.new_zeros((1, rows, channels))
    rand = torch.rand(base.shape, generator=gen, device=device, dtype=torch.float32)
    actual = launch(z, w, base, rand, factor, mul)
    delta = torch.nn.functional.linear(z, w) * factor
    expected = base + quantize_delta_triton(delta, bits=8, range_mul=mul, observe=None, fused=False, rand=rand)
    return torch.equal(actual.view(torch.int16), expected.view(torch.int16))


class Rank4DQ:
    """One cache per DQ run. Return None only before consuming the training draw."""

    def __init__(self, dq):
        self.dq = dq
        self.launch = None
        self.checked = {}
        self.disabled = False
        self.calls = 0

    def __call__(self, fixed_mul, up, z, base, scale):
        dq = self.dq
        if (self.disabled or dq.attempt is None or dq.active_bits != 8 or dq.observers
                or dq.triton_quantizer is not quantize_delta_triton or torch.compiler.is_compiling()
                or not _eligible(up, z, base)):
            return None

        mul = float(dq.common_mul if fixed_mul is None else fixed_mul)
        factor = float(scale)
        if not (0 < factor < math.inf and 0 < mul < math.inf):
            return None
        key = (z.device, base.shape[1], base.shape[2], factor, mul)
        if key not in self.checked:
            try:
                capability = torch.cuda.get_device_capability(z.device)
                if capability != _DEVICE_CAPABILITY:
                    self.disabled = True
                    logger.warning(
                        "DQ rank-4 fusion OFF: detected SM %d.%d. Requires SM %d.%d. Using original DQ.",
                        *capability, *_DEVICE_CAPABILITY,
                    )
                    return None
                from library.dq_rank4_kernel import launch

                self.launch = launch
                self.checked[key] = _check(launch, *key)
            except Exception as exc:
                self.disabled = True
                logger.warning("DQ rank-4 check failed. Using original DQ: %s", exc)
                return None
            if not self.checked[key]:
                logger.warning("DQ rank-4 bitwise mismatch for %s. Using original DQ for this configuration.", key)
            elif not self.calls:
                logger.info("DQ rank-4 fusion active after bitwise check. Additional shapes checked on first use.")
        if not self.checked[key]:
            return None

        rand = torch.rand_like(base, dtype=torch.float32)
        try:
            out = _Rank4.apply(z, up.weight.half(), base, rand, factor, mul, self.launch)
        except Exception as exc:
            # A failed launch has already consumed the rounding draw. Replay the
            # ordinary graph with that exact draw, including the original STE.
            self.disabled = True
            logger.warning("DQ rank-4 launch failed. Using original DQ: %s", exc)
            delta = up(z) * 1.0 * scale
            return base + quantize_delta_triton(delta, bits=8, range_mul=mul, observe=None, fused=False, rand=rand)
        self.calls += 1
        return out
