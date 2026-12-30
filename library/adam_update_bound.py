"""Optional TE-only limiter for the blockwise 8-bit AdamW update.

This runs on either side of a real optimizer step, after AMP/Guardian decisions.
Only the parameter is corrected. The optional FP32 history is separate from
the native moments. The clock is each tensor's own Adam step, including zero-LR steps.
"""
from __future__ import annotations

from collections import defaultdict
import math

import torch


# Ratios compare the native and reference denominators, not the gradients.
_BALANCE_LOW, _BALANCE_HIGH = 0.9, 1.1
_BALANCE_MAX_FACTOR = 1.25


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
    """Measure displacement from the decay-only center, common to both CUDA update orders."""
    center = before.double() * decay
    move = after - center
    slack = 4 * torch.finfo(torch.float32).eps * (center.abs() + limit)
    mask = (move.abs() > limit + slack) & torch.isfinite(move)
    limited = (center + move.sign() * limit).float()
    return torch.where(mask, limited, after), mask, move


def _pack(tensors):
    return torch.cat([t.reshape(-1) for t in tensors])


def _previous_variance(states, codes):
    """Decode bitsandbytes blockwise Adam v *before* the in-place update."""
    # bitsandbytes uses a separate absmax array for every parameter.
    block = 256
    table = states[0].get("qmap2")
    packed = True
    for state in states:
        n = state["state2"].numel()
        if (state["state2"].dtype != torch.uint8
                or "qmap2" not in state or state["qmap2"].shape != (256,)
                or "absmax2" not in state or state["absmax2"].shape != ((n + block - 1) // block,)):
            raise RuntimeError("Adam variance correction requires bitsandbytes blockwise uint8 Adam with 256-element blocks")
        packed &= n % block == 0 and state["qmap2"] is table
    if packed:
        scales = _pack([s["absmax2"] for s in states])
        return (table[codes.long()].view(-1, block) * scales[:, None]).flatten()

    # A final partial block belongs to just one parameter. Do not let its
    # scale spill into the next parameter, even if the packed size is aligned.
    parts = []
    for state in states:
        code = state["state2"].flatten()
        scale = state["absmax2"].repeat_interleave(block)[:code.numel()]
        parts.append(state["qmap2"][code.long()] * scale)
    return _pack(parts)


def _denominator_ratio(previous_v, grad, variance, step, beta2, eps):
    # Both denominators include the current, share-limited gradient exactly once.
    e = eps * math.sqrt(1 - beta2**step)
    native = (previous_v * beta2 + grad.square() * (1 - beta2)).sqrt() + e
    return native / (variance.sqrt() + e)


def balance_update(before, standard, move, previous_v, grad, variance, step, decay, limit, beta2, eps, protected):
    """Correct both tails of the denominator error without changing either Adam history."""
    ratio = _denominator_ratio(previous_v, grad, variance, step, beta2, eps)
    center = before.double() * decay
    original = standard.double() - center
    # Start from the raw displacement. Preserve both FP32 rounding points:
    # first at the Adam bound, then at the ceiling relative to standard.
    raw = (center + (move * ratio.double()).clamp(-limit, limit)).float()
    delta = raw.double() - center
    use = ((ratio < _BALANCE_LOW) | (ratio > _BALANCE_HIGH)) & (original != 0) & (original * delta >= 0)
    use &= torch.isfinite(ratio) & torch.isfinite(variance) & torch.isfinite(move) & torch.isfinite(original)
    ceiling = torch.where(protected, original.abs(), _BALANCE_MAX_FACTOR * original.abs())
    candidate = (center + delta.clamp(-ceiling, ceiling)).float()
    applied = candidate.double() - center
    # Rounding to the next representable weight can cross the center or the ceiling.
    valid = use & (applied * original >= 0) & (applied.abs() <= ceiling)
    return torch.where(valid, candidate, standard), ratio


def _balance_metrics(before, safe, applied, decay, balance):
    """Keep diagnostics on device until the existing per-group transfer."""
    standard, ratio, protected = balance
    reference = standard.double() - before.double() * decay
    grew = applied.abs() > reference.abs()
    factor = torch.where(grew, applied.abs() / reference.abs(), 1.)
    return (
        torch.linalg.vector_norm(reference), torch.linalg.vector_norm(safe.double() - standard),
        (ratio < _BALANCE_LOW).sum(), (ratio > _BALANCE_HIGH).sum(), protected.sum(), grew.sum(),
        (applied.abs() < reference.abs()).sum(), factor.max(),
    )


def supported_update(before, safe, move, active, grad, variance, step, decay, limit, beta2, eps):
    """Scale the raw displacement once, then enforce the existing bound."""
    center = before.double() * decay
    e = eps * math.sqrt(1 - beta2**step)
    factor = (math.sqrt(1 - beta2) * grad.double().abs() + e) / (variance.double().sqrt() + e)
    adjusted = (move * factor.clamp(0, 1)).clamp(-limit, limit)
    candidate = (center + adjusted).float()
    # The nearest FP32 value can cross the exact decay-only center. In that
    # case take the adjacent representable value toward the bounded weight.
    original = safe.double() - center
    crosses = (candidate.double() - center) * original < 0
    candidate = torch.where(crosses, torch.nextafter(candidate, safe), candidate)
    delta = candidate.double() - center
    valid = active & torch.isfinite(move) & torch.isfinite(variance)
    valid &= (delta * original >= 0) & (delta.abs() <= original.abs())
    return torch.where(valid, candidate, safe)


def _advance_support(states, params, step, beta2, zero_v, mask):
    # Create auxiliary state only AFTER bitsandbytes has initialized its own
    # buffers. Clearing an optimizer state also clears this tensor's history.
    if step == 1:
        for state, p in zip(states, params):
            state["bound_variance"] = torch.zeros_like(p)
            state["bound_active"] = torch.zeros_like(p, dtype=torch.uint8)
    variances = [s["bound_variance"] for s in states]
    flags = [s["bound_active"] for s in states]
    grads = [p.grad for p in params]
    torch._foreach_mul_(variances, beta2)
    torch._foreach_addcmul_(variances, grads, grads, value=1 - beta2)
    if zero_v is None:
        return None
    active = _pack(flags).bool()
    if mask is not None:
        active |= mask
    # Release on either code recovering. A later mismatch requires a new hit.
    active &= zero_v
    parts = active.split([p.numel() for p in params])
    torch._foreach_copy_(flags, [v.view_as(p) for v, p in zip(parts, params)])
    return active, _pack(grads), _pack(variances)


class AdamUpdateBound:
    """Group active TE tensors by effective hyperparameters and optimizer clock."""

    @classmethod
    def from_network(cls, network, optimizer, *, apply, log, support_te1=False, support_te2=False,
                     share_limit=None, share_limit_te2=None, balance_scopes=()):
        owners = {
            id(p): f"te{module.text_encoder_index}"
            for module in network.text_encoder_loras
            if module.text_encoder_index in (1, 2)
            for p in module.parameters()
        }
        # Resolve module overrides before checking the effective state precision.
        if not optimizer.initialized:
            optimizer.check_overrides()
        bound = cls(optimizer, owners, apply=apply, log=log, support_te1=support_te1, support_te2=support_te2,
                    share_limit=share_limit, share_limit_te2=share_limit_te2, balance_scopes=balance_scopes)
        # Keep training-time messages independent of the logging handler's RNG.
        print(f"AdamW8bitFast TE tensors: {bound.coverage}")
        if bound.balance_scopes:
            names = ", ".join(scope.upper() for scope in bound.balance_scopes)
            print(f"AdamW8bitFast balanced: {names}, ratio outside [{_BALANCE_LOW}, {_BALANCE_HIGH}], "
                  f"expansion up to {_BALANCE_MAX_FACTOR}x")
        return bound

    def __init__(self, optimizer, owners, *, apply, log, support_te1=False, support_te2=False,
                 share_limit=None, share_limit_te2=None, balance_scopes=()):
        if (support_te1 or support_te2) and not apply:
            raise ValueError("Variance support requires the Adam update bound")
        self.support_te1 = support_te1
        self.support_te2 = support_te2
        self.balance_scopes = tuple(balance_scopes)
        for scope in self.balance_scopes:
            if not {"te1": support_te1, "te2": support_te2}.get(scope):
                raise ValueError("Balanced correction requires variance support for each selected TE")
        self.balance_rows = []
        self.decay_after_update = optimizer.decay_after_update
        self.apply = apply
        self.log = log
        self.calls = 0
        self.pending = []
        self.adjustments = {}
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
        self.share_limits = {}
        for scope, support, limit in (("te1", support_te1, share_limit), ("te2", support_te2, share_limit_te2)):
            if (support or limit is not None) and not self.coverage[scope]["eligible"]:
                raise ValueError(f"{scope.upper()} Adam options require trainable 8-bit {scope.upper()} tensors")
            if limit is not None or (log and self.coverage[scope]["eligible"]):
                from library.adam_gradient_share import EncoderShareLimit

                if limit is not None and not apply:
                    raise ValueError("Gradient share limits require the Adam update bound")
                self.share_limits[scope] = EncoderShareLimit(scope, limit)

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
        for scope, gate in self.share_limits.items():
            if gate.limit is not None:
                print(f"AdamW8bitFast {scope.upper()} share limit: {gate.hits} interventions")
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
            step = state["step"] + 1 if state else 1
            support = None
            if (scope == "te1" and self.support_te1) or (scope == "te2" and self.support_te2):
                eps = float(cfg["eps"])
                if not math.isfinite(eps) or eps <= 0:
                    raise ValueError(f"{scope.upper()} variance support requires a positive finite epsilon")
                if step > 1 and ("bound_variance" not in state or "bound_active" not in state):
                    raise ValueError(f"{scope.upper()} variance support requires the full optimizer history from step 1")
                support = (betas[1], eps)
            if not lr:
                self.streaks.pop(id(p), None)
                if support is None:
                    continue
                grouped[scope, step, decay, 0.0, support].append(p)
                continue
            # Old CUDA kernels use d * (w + delta), newer ones use d * w + delta.
            # Keep the old multiplication order for exact legacy results.
            limit = (lr * decay if self.decay_after_update else lr) * adam_ratio_limit(step, *betas)
            grouped[scope, step, decay, limit, support].append(p)

        batches = []
        for key, params in grouped.items():
            scope, step, _, limit, support = key
            # Snapshot v and m codes before bitsandbytes updates them in place.
            zero_v = None
            previous_v = None
            if (self.log or support is not None) and step > 1:
                states = [optimizer.state[p] for p in params]
                # bnb dynamic/udynamic maps encode exact zero as 127 and 0 respectively.
                codes = _pack([s["state2"] for s in states])
                zero_v = (codes == 0) & (_pack([s["state1"] for s in states]) != 127)
                if limit > 0 and scope in self.balance_scopes:
                    previous_v = _previous_variance(states, codes)
            # Preserve the ordinary snapshot layout unless the extra estimate is needed.
            batch = (key[:4] if support is None else key, params, _pack(params), zero_v)
            batches.append(batch if previous_v is None else (*batch, previous_v))
        return batches

    @torch.no_grad()
    def after(self, optimizer, batches):
        self.calls += 1
        self.pending = []
        self.adjustments = {}
        self.balance_rows = []
        for key, params, before, zero_v, *snapshot in batches:
            _, step, decay, limit = key[:4]
            support = key[4] if len(key) == 5 else None
            for p in params:
                state = optimizer.state[p]
                if (state["step"] != step or state["state1"].dtype != torch.uint8
                        or state["state2"].dtype != torch.uint8 or "max1" in state):
                    raise RuntimeError("Unexpected Adam update clock or state precision")
            if support is not None and limit == 0:
                _advance_support([optimizer.state[p] for p in params], params, step, support[0], zero_v, None)
                continue
            self.observed_groups += 1
            after = _pack(params)
            safe, mask, move = limit_update(before, after, decay, limit)
            capped = safe if support is not None and self.log else None
            balance = None
            if support is not None:
                history = _advance_support([optimizer.state[p] for p in params], params, step, support[0], zero_v, mask)
                if history is not None:
                    safe = supported_update(before, safe, move, *history, step, decay, limit, *support)
                    if snapshot:
                        # Keep the same uncorrected displacement for both estimates. Applying the
                        # ratio to the already limited displacement would compensate twice.
                        protected = mask | history[0]
                        standard = safe
                        safe, ratio = balance_update(
                            before, standard, move, snapshot[0], history[1], history[2], step, decay, limit, *support, protected
                        )
                        if self.log:
                            balance = standard, ratio, protected
            sizes = [p.numel() for p in params]
            if self.apply:
                blocks = safe.split(sizes)
                torch._foreach_copy_(params, [v.view_as(p) for v, p in zip(blocks, params)])
            if not self.log:
                continue

            self._record(key[:4], params, sizes, zero_v, before, after, safe, mask, move, capped, balance)

    def _record(self, key, params, sizes, zero_v, before, after, safe, mask, move, capped, balance=None):
        scope, step, decay, limit = key
        # Track same-direction streaks separately from alternating exceedances.
        for p in params:
            if step == 1 or id(p) not in self.streaks:
                count = 3 if self.apply else 2
                self.streaks[id(p)] = torch.zeros((count, p.numel()), dtype=torch.int32, device=p.device)
        counters = [self.streaks[id(p)] for p in params]
        previous, signed, *applied_previous = torch.cat(counters, dim=1).unbind()
        streak = (previous + 1) * mask
        direction = move.sign().int() * mask
        signed = direction * (1 + torch.where(direction == signed.sign(), signed.abs(), 0))
        updated = [streak, signed]
        applied = safe.double() - before.double() * decay
        extra = []
        if self.apply:
            old = applied_previous[0]
            near = (applied.abs() >= .999 * limit) & torch.isfinite(applied)
            sign = applied.sign().int() * near
            current = sign * (1 + torch.where(sign == old.sign(), old.abs(), 0))
            updated.append(current)
            extra.append(current.abs().max())
            if capped is not None:
                # Keep the variance-support counters comparable across presets.
                standard = balance[0] if balance is not None else safe
                changed = (standard != capped) & torch.isfinite(standard) & torch.isfinite(capped)
                extra.extend([changed.sum(), (changed & ~mask).sum(), torch.linalg.vector_norm(standard.double() - capped)])
                if balance is not None:
                    extra.extend(_balance_metrics(before, safe, applied, decay, balance))
        torch._foreach_copy_(counters, list(torch.stack(updated).split(sizes, dim=1)))
        same = signed.abs()
        # One small device transfer per group. Log counterfactual corrections in observe-only mode too.
        stats = torch.stack([mask.sum(), (streak > 1).sum(), streak.max(), same.max(),
                             (same == 8).sum(), (same == 32).sum(), (same == 128).sum(),
                             (mask & zero_v).sum() if zero_v is not None else mask.new_zeros(()),
                             move.abs().max() / limit, torch.linalg.vector_norm(after.double() - safe),
                             torch.linalg.vector_norm(move), torch.linalg.vector_norm(applied), *extra])
        hits, repeats, longest, one_way, at8, at32, at128, mismatch, ratio, difference, original, bounded, *extra = stats.tolist()
        self.pending.append(dict(scope=scope, tensor_step=step, numel=after.numel(), limit=limit,
                                 over_count=int(hits), repeated_count=int(repeats), max_streak=int(longest),
                                 max_same_direction=int(one_way), reached_8=int(at8), reached_32=int(at32),
                                 reached_128=int(at128),
                                 prior_m_only_codes=int(mismatch), max_ratio=ratio, correction_l2=difference,
                                 original_l2=original, bounded_l2=bounded))
        if self.apply:
            # A share decision spans all groups of one encoder. Merge disjoint
            # positive-LR groups here so each decision appears exactly once.
            row = self.adjustments.setdefault(scope, dict(positive_numel=0, applied_same_direction=0, applied_l2=0.))
            row["positive_numel"] += after.numel()
            row["applied_same_direction"] = max(row["applied_same_direction"], int(extra[0]))
            row["applied_l2"] = math.hypot(row["applied_l2"], bounded)
            if capped is not None:
                row["support_changed"] = row.get("support_changed", 0) + int(extra[1])
                row["support_continued"] = row.get("support_continued", 0) + int(extra[2])
                row["support_delta_l2"] = math.hypot(row.get("support_delta_l2", 0.), extra[3])
                if balance is not None:
                    reference, distance, low, high, protected, grew, shrank, peak = extra[4:]
                    self.balance_rows.append(dict(
                        scope=scope, tensor_step=step, numel=after.numel(), ratio_low=int(low), ratio_high=int(high),
                        protected=int(protected), enlarged=int(grew), reduced=int(shrank), max_factor=peak,
                        standard_l2=reference, balance_delta_l2=distance, applied_l2=bounded,
                    ))

    def take_balance_rows(self, epoch, attempt_step):
        rows, self.balance_rows = self.balance_rows, []
        return [dict(epoch=epoch, attempt_step=attempt_step, optimizer_calls_after=self.calls, **row) for row in rows]

    def take_rows(self, epoch, attempt_step):
        rows, self.pending = self.pending, []
        return [dict(epoch=epoch, attempt_step=attempt_step, optimizer_calls_after=self.calls,
                     mode="te" if self.apply else "observe", **row) for row in rows]

    def take_adjustment_rows(self, epoch, attempt_step):
        """Drain completed encoder decisions once, including zero-LR moment updates."""
        rows, self.adjustments = self.adjustments, {}
        for scope, gate in self.share_limits.items():
            if gate.observation is not None:
                rows.setdefault(scope, {}).update(gate.observation)
                gate.observation = None
        return [dict(epoch=epoch, attempt_step=attempt_step, optimizer_calls_after=self.calls,
                     scope=scope, **rows[scope]) for scope in sorted(rows)]
