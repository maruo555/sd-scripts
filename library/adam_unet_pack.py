"""Batch U-Net AdamW8bitFast calls using temporary storage, never optimizer-state views.

The kernel arguments follow bitsandbytes Optimizer2State.update_step (MIT, see
third_party/bitsandbytes-LICENSE.txt). Recheck both signatures, quantization block
boundaries and state layout on upgrades. See docs/maruo-unet-fast-paths.md.
"""
from collections import Counter, defaultdict

import torch
from bitsandbytes import functional as bnb

from library.adamw8bit_fast import AdamW8bitFast


_BLOCK = 256  # bitsandbytes 0.50.2 blockwise Adam
_CHUNK = 1 << 20  # elements. A parameter never straddles two chunks.


def _supported(optimizer, group):
    return (
        optimizer.optimizer_name == "adam" and not optimizer.is_paged
        and not optimizer.mng.pid2config and not optimizer.mng.index2config
        and optimizer.args.optim_bits == 8 and not optimizer.args.skip_zeros
        and not optimizer.args.max_unorm and getattr(optimizer.args, "percentile_clipping", 100) == 100
        and len(group["betas"]) == 2 and type(group["lr"]) in (int, float)
    )


def _chunks(rows):
    chunk = []
    size = 0
    for row in rows:
        n = row[0].numel()
        if chunk and size + n > _CHUNK:
            yield chunk
            chunk, size = [], 0
        chunk.append(row)
        size += n
    if chunk:
        yield chunk


class _Chunk:
    """Reuse the same buffers across successive launches on the current stream."""

    def __init__(self, rows, scratch):
        self.params, self.states = zip(*rows)
        first = self.states[0]
        self.fp32 = first["state1"].dtype == torch.float32
        names = ("state1", "state2") if self.fp32 else ("state1", "state2", "absmax1", "absmax2")
        self.original = {"p": list(self.params)}
        self.original.update({name: [s[name] for s in self.states] for name in names})
        self.flat = {}
        self.views = {}
        for key, items in {**self.original, "grad": self.params}.items():
            sizes = [t.numel() for t in items]
            length = sum(sizes)
            slot = (key, items[0].dtype)
            if slot not in scratch or scratch[slot].numel() < length:
                scratch[slot] = items[0].new_empty(length)
            buf = scratch[slot][:length]
            self.flat[key] = buf
            self.views[key] = [v.view_as(t) for v, t in zip(buf.split(sizes), items)]

    def update(self, group, step):
        # Do not retain gradients across zero_grad(set_to_none=True). The scheduler
        # can change the LR every step. Always use the current group's values.
        for name, src in self.original.items():
            torch._foreach_copy_(self.views[name], src)
        torch._foreach_copy_(self.views["grad"], [p.grad for p in self.params])
        b = self.flat
        b1, b2 = group["betas"]
        alpha = group.get("alpha", 0.0)
        if self.fp32:
            bnb.optimizer_update_32bit(
                "adam", b["grad"], b["p"], b["state1"], b1, group["eps"], step, group["lr"], b["state2"],
                b2, 0.0, alpha, group["weight_decay"], 1.0, None, max_unorm=0.0, skip_zeros=False,
            )
        else:
            state = self.states[0]
            bnb.optimizer_update_8bit_blockwise(
                "adam", b["grad"], b["p"], b["state1"], b["state2"], b1, b2, 0.0, alpha,
                group["eps"], step, group["lr"], state["qmap1"], state["qmap2"], b["absmax1"], b["absmax2"],
                group["weight_decay"], gnorm_scale=1.0, skip_zeros=False,
            )
        for name, dst in self.original.items():
            torch._foreach_copy_(dst, self.views[name])
        for state in self.states:
            state["step"] = step


def _matches(tensor, param, dtype, shape):
    return (type(tensor) is torch.Tensor and tensor.device == param.device and tensor.dtype == dtype
            and tensor.shape == shape and tensor.is_contiguous())


class AdamUnetPack:
    """One exact U-Net group, split by actual moment precision and codebook identity."""

    def __init__(self, optimizer, modules):
        if type(optimizer) is not AdamW8bitFast:
            raise ValueError("--adam_unet_pack requires AdamW8bitFast")
        params = [layer.weight for m in modules for layer in (m.lora_down, m.lora_up)]
        ids = set(map(id, params))
        groups = [(i, g) for i, g in enumerate(optimizer.param_groups)
                  if len(g["params"]) == len(params) and set(map(id, g["params"])) == ids]
        if not params or len(ids) != len(params) or len(groups) != 1 or not _supported(optimizer, groups[0][1]):
            raise ValueError("--adam_unet_pack requires one unmodified optimizer group containing exactly the U-Net LoRA")
        if any(p.ndim != 2 or min(p.shape) != 4 or p.numel() % _BLOCK or not p.is_cuda
               or not p.requires_grad or p.dtype != torch.float32 or not p.is_contiguous() for p in params):
            raise ValueError("--adam_unet_pack requires dense rank-4 FP32 U-Net matrices aligned to 256 elements")
        self.index, group = groups[0]
        self.params = tuple((p, p.shape) for p in group["params"])
        self.chunks = None
        self.refs = []
        self.reasons = Counter()
        self.used = 0
        self.last = None
        self.kernels = 0

    def _prepare(self, optimizer, group):
        parts = defaultdict(list)
        refs = []
        for i, (p, _) in enumerate(self.params):
            s = optimizer.state[p]
            config = optimizer.get_config(self.index, i, group)
            fp32 = config["optim_bits"] == 32 or p.numel() < config["min_8bit_size"]
            dtype = torch.float32 if fp32 else torch.uint8
            if not all(_matches(s.get(k), p, dtype, p.shape) for k in ("state1", "state2")):
                return "moment_layout"
            if not fp32:
                if not all(_matches(s.get(k), p, torch.float32, (p.numel() // _BLOCK,)) for k in ("absmax1", "absmax2")):
                    return "block_layout"
                if not all(_matches(s.get(k), p, torch.float32, (_BLOCK,)) for k in ("qmap1", "qmap2")):
                    return "codebook_layout"
            parts[fp32, id(s.get("qmap1")), id(s.get("qmap2"))].append((p, s))
            refs.append((s, s["state1"], s["state2"], s.get("absmax1"), s.get("absmax2"), s.get("qmap1"), s.get("qmap2")))
        if len(parts) > 3:
            return "codebooks"
        scratch = {}
        self.chunks = [_Chunk(chunk, scratch) for rows in parts.values() for chunk in _chunks(rows)]
        self.refs = refs
        return None

    def _check(self, optimizer, group):
        if not _supported(optimizer, group) or len(group["params"]) != len(self.params):
            return "configuration"
        states = optimizer.state
        step = None
        for actual, (p, shape) in zip(group["params"], self.params):
            if p is not actual or p.shape != shape or p.dtype != torch.float32 or not p.is_contiguous():
                return "parameter_layout"
            if p.grad is None or not p.grad.is_contiguous():
                return "gradient"
            state = states.get(p)
            if not state:
                return "initial"
            if step is None:
                step = state.get("step")
            if type(step) is not int or state.get("step") != step:
                return "step_mismatch"
        if self.chunks is None:
            try:
                return self._prepare(optimizer, group)
            except torch.cuda.OutOfMemoryError:
                # No update has run yet. Never catch OOM in _Chunk.update().
                return "scratch_memory"
        # bnb overrides load_state_dict. Check objects instead of relying on PyTorch load hooks.
        for (p, _), (s, a, b, c, d, q1, q2) in zip(self.params, self.refs):
            if (states[p] is not s or s.get("state1") is not a or s.get("state2") is not b
                    or s.get("absmax1") is not c or s.get("absmax2") is not d
                    or s.get("qmap1") is not q1 or s.get("qmap2") is not q2):
                return "state_replaced"
        return None

    def fallback(self, reason):
        if reason != "initial" and not self.reasons[reason]:
            print(f"U-Net Adam: using ordinary updates ({reason})")
        self.last = reason
        self.reasons[reason] += 1
        self.chunks = None
        self.refs = []
        return False

    def try_update(self, optimizer, index, group):
        if index != self.index:
            return False
        reason = self._check(optimizer, group)
        if reason:
            return self.fallback(reason)
        step = self.refs[0][0]["step"] + 1
        for chunk in self.chunks:
            chunk.update(group, step)  # Any failure here is fatal. A retry could apply Adam twice.
        self.used += 1
        self.kernels += len(self.chunks)
        self.last = "packed"
        return True

    def summary(self):
        return dict(packed=self.used, individual=sum(self.reasons.values()), individual_by_reason=dict(self.reasons),
                    tensors_per_update=len(self.params), packed_kernel_calls=self.kernels)
