"""Measure or cap a single update's share of one encoder's second moment."""
from contextlib import contextmanager
import math

import torch


class EncoderShareLimit:
    """Track unquantized sums per tensor, using each tensor's own Adam clock."""

    def __init__(self, scope, limit):
        if scope not in ("te1", "te2"):
            raise ValueError("Gradient share limiting requires a text encoder")
        if limit is not None and not 0 < limit < 1:
            raise ValueError(f"The {scope.upper()} share limit must be strictly between 0 and 1")
        self.scope = scope
        self.state_key = f"{scope}_second_moment_sum"
        self.limit = limit
        self.hits = 0
        self.last = None
        self.observation = None
        # With logging alone, keep scalar sums out of the optimizer and its checkpoints.
        self._observed = {}

    @staticmethod
    def _squares(params):
        return torch.stack([p.grad.double().square().sum() for p in params]).tolist()

    @contextmanager
    def adjust(self, optimizer, bound):
        """Run after AMP/gradient clipping and restore the original gradients on exit."""
        self.last = None
        self.observation = None
        params, steps, previous, betas = [], [], [], []
        for gi, pi, scope, identity in bound.targets:
            if scope != self.scope:
                continue
            p = optimizer.param_groups[gi]["params"][pi]
            if p.grad is None:
                continue
            state = optimizer.state.get(p)
            step = state["step"] + 1 if state else 1
            prior = 0.
            if step > 1:
                if self.limit is None:
                    clock, prior = self._observed.get(identity, (None, None))
                    if clock != step - 1:
                        # Incomplete history (e.g. a resumed run) is not a zero history.
                        yield
                        return
                elif self.state_key not in state:
                    raise ValueError(f"The {scope.upper()} share limit requires optimizer history from step 1")
                else:
                    prior = state[self.state_key]
            beta = bound.fixed_betas[identity][1]
            params.append(p)
            steps.append(step)
            previous.append(beta * prior)
            betas.append(beta)
        if not params:
            yield
            return

        # E is the current contribution and H the decayed previous history.
        # Solve s^2 E / (H + s^2 E) = limit for the common gradient factor s.
        squares = self._squares(params)
        history = math.fsum(previous)
        incoming = math.fsum((1 - b) * g2 for b, g2 in zip(betas, squares))
        if not math.isfinite(history + incoming):
            if self.limit is None:
                yield
                return
            raise FloatingPointError(f"Non-finite {self.scope.upper()} gradient energy")
        share = incoming / (history + incoming) if incoming else 0.
        scale = 1.
        eligible = min(steps) > 16 and history > 0
        if self.limit is not None and eligible and share > self.limit:
            scale = min(1., math.sqrt((history / incoming) * (self.limit / (1 - self.limit))))
        self.last = (share, scale)
        originals = []
        try:
            if scale < 1:
                for p in params:
                    originals.append(p.grad)
                    p.grad = p.grad * scale
                # The next decision must use the actual FP32 values sent to Adam.
                squares = self._squares(params)
            yield
            for p, step, prior, beta, g2 in zip(params, steps, previous, betas, squares):
                updated = prior + (1 - beta) * g2
                if self.limit is None:
                    self._observed[id(p)] = (step, updated)
                else:
                    optimizer.state[p][self.state_key] = updated
            if getattr(bound, "log", False):
                actual = math.fsum((1 - b) * g2 for b, g2 in zip(betas, squares)) if scale < 1 else incoming
                applied = actual / (history + actual) if actual else 0.
                self.observation = dict(
                    share_numel=sum(p.numel() for p in params), share_min_step=min(steps),
                    share_eligible=eligible, share_limit=self.limit, share_before=share,
                    share_after=applied if self.limit is not None else None,
                    gradient_factor=scale if self.limit is not None else None,
                )
            if scale < 1:
                self.hits += 1
                print(f"AdamW8bitFast {self.scope.upper()} share limit: optimizer call {bound.calls}, "
                      f"share={share:.8g}, scale={scale:.8g}")
        finally:
            for p, grad in zip(params, originals):
                p.grad = grad
