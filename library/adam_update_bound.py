"""Optional TE-only limiter for the blockwise 8-bit AdamW update.

This runs on either side of a real optimizer step, after AMP/Guardian decisions.
Only the parameter is corrected. The moments, gradients and training RNG are not
modified. The clock is each tensor's own Adam step, including zero-LR steps.
"""
from __future__ import annotations

from collections import defaultdict
import math

import torch


def adam_ratio_limit(step, beta1, beta2):
    """Cauchy-Schwarz bound sqrt(sum(a_i**2 / b_i)) for normalized EMA weights."""
    if step < 1 or not 0 <= beta1 < 1 or not 0 < beta2 < 1:
        raise ValueError("Adam update bound requires step >= 1, 0 <= beta1 < 1 and 0 < beta2 < 1")
    if beta1 == 0:
        return math.sqrt(-math.expm1(step * math.log(beta2)) / (1 - beta2))
    # Use expm1 to avoid loss of precision near beta1**2 == beta2.
    log_ratio = 2 * math.log(beta1) - math.log(beta2)
    if log_ratio * step > 700 and step > 1:
        return math.inf  # No finite fp32 update can reach this limit at ordinary learning rates.
    series = step if step == 1 or log_ratio == 0 else math.expm1(step * log_ratio) / math.expm1(log_ratio)
    first = (1 - beta1) / -math.expm1(step * math.log(beta1))
    return first * math.sqrt(series * -math.expm1(step * math.log(beta2)) / (1 - beta2))


def limit_update(before, after, decay, limit):
    """bitsandbytes blockwise AdamW applies decoupled decay *after* the adaptive step."""
    center = before.double() * decay
    move = after - center
    slack = 4 * torch.finfo(torch.float32).eps * (center.abs() + limit)
    mask = (move.abs() > limit + slack) & torch.isfinite(move)
    limited = (center + move.sign() * limit).float()
    return torch.where(mask, limited, after), mask, move


def _pack(tensors):
    return torch.cat([t.reshape(-1) for t in tensors])


class AdamUpdateBound:
    """Group active TE tensors by effective hyperparameters and optimizer clock."""

    @classmethod
    def from_network(cls, network, optimizer, *, apply, log):
        # Legacy LoRA keeps the two encoders in separate lists, indexed from zero.
        owners = {
            id(p): f"te{i}"
            for i, modules in enumerate(network._text_encoder_loras_by_encoder, start=1)
            for mod in modules
            for p in mod.parameters()
        }
        # Resolve module overrides before checking the effective state precision.
        if not optimizer.initialized:
            optimizer.check_overrides()
        bound = cls(optimizer, owners, apply=apply, log=log)
        # Keep training-time messages independent of the logging handler's RNG.
        print(f"AdamW8bitFast TE tensors: {bound.coverage}")
        return bound

    def __init__(self, optimizer, owners, *, apply, log):
        self.apply = apply
        self.log = log
        self.calls = 0
        self.pending = []
        self.streaks = {}
        self.targets = []
        self.fixed_betas = {}
        self.observed_groups = 0
        self.coverage = {key: dict(eligible=0, fp32_state=0, frozen=0) for key in ("te1", "te2")}
        for gi, group in enumerate(optimizer.param_groups):
            for pi, p in enumerate(group["params"]):
                scope = owners.get(id(p))
                if scope not in self.coverage:
                    continue
                counts = self.coverage[scope]
                if not p.requires_grad:
                    counts["frozen"] += 1
                    continue
                cfg = optimizer.get_config(gi, pi, group)
                if not self._uses_8bit(p, cfg, optimizer.state.get(p)):
                    counts["fp32_state"] += 1
                    continue
                self._validate(p, cfg)
                counts["eligible"] += 1
                self.targets.append((gi, pi, scope, id(p)))
        if not self.targets:
            raise ValueError(f"No trainable 8-bit text-encoder LoRA tensors. Check min_8bit_size and TE groups: {self.coverage}")

    @staticmethod
    def _uses_8bit(p, cfg, state):
        if state:
            return state["state1"].dtype == torch.uint8
        return cfg["optim_bits"] == 8 and p.numel() >= cfg["min_8bit_size"]

    @staticmethod
    def _validate(p, cfg):
        # Some bitsandbytes versions also offer a non-blockwise path.
        if not cfg.get("block_wise", True):
            raise ValueError("Adam update bound requires blockwise 8-bit AdamW")
        if p.dtype != torch.float32 or cfg["skip_zeros"] or len(cfg["betas"]) != 2:
            raise ValueError("Adam update bound needs fp32 parameters, two fixed betas and skip_zeros=False")
        b1, b2 = cfg["betas"]
        if not (0 <= b1 < 1 and 0 < b2 < 1):
            raise ValueError("Adam update bound requires 0 <= beta1 < 1 and 0 < beta2 < 1")

    def finish(self):
        if not self.observed_groups:
            print("AdamW8bitFast: no eligible positive-LR TE updates were observed.")

    @torch.no_grad()
    def before(self, optimizer):
        grouped = defaultdict(list)
        for gi, pi, scope, identity in self.targets:
            group = optimizer.param_groups[gi]
            p = group["params"][pi]
            if id(p) != identity:
                raise RuntimeError("Adam update bound requires stable optimizer parameter groups")
            if p.grad is None:
                continue
            cfg = optimizer.get_config(gi, pi, group)
            state = optimizer.state.get(p)
            self._validate(p, cfg)
            if not self._uses_8bit(p, cfg, state):
                raise ValueError("Adam update bound requires stable 8-bit state precision")
            # Zero-LR calls also advance the moments and establish the EMA coefficients.
            betas = tuple(cfg["betas"])
            if self.fixed_betas.setdefault(identity, betas) != betas:
                raise ValueError("Adam update bound requires fixed betas throughout training")
            lr = float(cfg["lr"])
            decay = 1.0 - lr * float(cfg["weight_decay"])
            if lr < 0 or not math.isfinite(lr) or not 0 < decay <= 1:
                raise ValueError("Invalid learning rate or weight decay for Adam update bound")
            if not lr:
                self.streaks.pop(id(p), None)
                continue
            step = state["step"] + 1 if state else 1
            limit = lr * decay * adam_ratio_limit(step, *betas)
            grouped[scope, step, decay, limit].append(p)

        batches = []
        for key, params in grouped.items():
            # Snapshot v and m codes before bitsandbytes updates them in place.
            zero_v = None
            if self.log and key[1] > 1:
                states = [optimizer.state[p] for p in params]
                # bnb dynamic/udynamic maps encode exact zero as 127 and 0 respectively.
                zero_v = (_pack([s["state2"] for s in states]) == 0) & (_pack([s["state1"] for s in states]) != 127)
            batches.append((key, params, _pack(params), zero_v))
        return batches

    @torch.no_grad()
    def after(self, optimizer, batches):
        self.calls += 1
        self.pending = []
        for key, params, before, zero_v in batches:
            _, step, decay, limit = key
            for p in params:
                state = optimizer.state[p]
                if (state["step"] != step or state["state1"].dtype != torch.uint8
                        or state["state2"].dtype != torch.uint8 or "max1" in state):
                    raise RuntimeError("Unexpected Adam update clock or state precision")
            self.observed_groups += 1
            after = _pack(params)
            safe, mask, move = limit_update(before, after, decay, limit)
            sizes = [p.numel() for p in params]
            if self.apply:
                blocks = safe.split(sizes)
                torch._foreach_copy_(params, [v.view_as(p) for v, p in zip(blocks, params)])
            if not self.log:
                continue

            self._record(key, params, sizes, zero_v, before, after, safe, mask, move)

    def _record(self, key, params, sizes, zero_v, before, after, safe, mask, move):
        scope, step, decay, limit = key
        # Track same-direction streaks separately from alternating exceedances.
        for p in params:
            if id(p) not in self.streaks:
                self.streaks[id(p)] = torch.zeros((2, p.numel()), dtype=torch.int32, device=p.device)
        counters = [self.streaks[id(p)] for p in params]
        previous, signed = torch.cat(counters, dim=1).unbind()
        streak = (previous + 1) * mask
        direction = move.sign().int() * mask
        signed = direction * (1 + torch.where(direction == signed.sign(), signed.abs(), 0))
        torch._foreach_copy_(counters, list(torch.stack((streak, signed)).split(sizes, dim=1)))
        same = signed.abs()
        # One small device transfer per group. Log counterfactual corrections in observe-only mode too.
        stats = torch.stack([mask.sum(), (streak > 1).sum(), streak.max(), same.max(),
                             (same == 8).sum(), (same == 32).sum(), (same == 128).sum(),
                             (mask & zero_v).sum() if zero_v is not None else mask.new_zeros(()),
                             move.abs().max() / limit, torch.linalg.vector_norm(after.double() - safe),
                             torch.linalg.vector_norm(move), torch.linalg.vector_norm(safe.double() - before.double() * decay)])
        hits, repeats, longest, one_way, at8, at32, at128, mismatch, ratio, difference, original, bounded = stats.tolist()
        self.pending.append(dict(scope=scope, tensor_step=step, numel=after.numel(), limit=limit,
                                 over_count=int(hits), repeated_count=int(repeats), max_streak=int(longest),
                                 max_same_direction=int(one_way), reached_8=int(at8), reached_32=int(at32),
                                 reached_128=int(at128),
                                 prior_m_only_codes=int(mismatch), max_ratio=ratio, correction_l2=difference,
                                 original_l2=original, bounded_l2=bounded))

    def take_rows(self, epoch, attempt_step):
        rows, self.pending = self.pending, []
        return [dict(epoch=epoch, attempt_step=attempt_step, optimizer_calls_after=self.calls,
                     mode="te" if self.apply else "observe", **row) for row in rows]
