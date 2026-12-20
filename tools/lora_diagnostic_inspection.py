"""Coordinates for post-training inspection. No training imports or log mutation."""
import math
from collections import Counter, defaultdict

from tools.lora_diagnostic_numbers import safe_float


def _unique(rows, *fields):
    coords = [tuple(row.get(k) for k in fields) for row in rows]
    counts = Counter(coords)
    return {key: row for key, row in zip(coords, rows) if None not in key and counts[key] == 1}


def _section(data, key):
    value = data.get(key) if isinstance(data, dict) else None
    return value if isinstance(value, dict) else {}


def gradient_inspection(grad, opportunities, images, resolved):
    """Join before JSON sanitization, preserving ambiguous, missing and nonfinite cases."""
    rows = grad["rows"]
    grad_index = {(r["epoch"], r["batch_index"]): i for i, r in enumerate(rows)}
    by_batch = _unique(opportunities, "epoch", "batch_index")
    by_attempt = _unique(opportunities, "attempt_step")
    image_key = ("dataset_index", "subset_index", "image_id")
    image_index = {tuple(r[k] for k in image_key): i for i, r in enumerate(images)}
    # Reuse existing grad.rows and opportunity.images. Neither file order nor a chart's
    # observation index is a reliable attempt number, especially in partial reports.
    links = {k: [] for k in ("grad_index", "epoch", "attempt", "call", "outcome", "lr_nonzero", "image", "timestep")}
    for coord, row in by_batch.items():
        epoch, batch = coord
        step = row.get("attempt_step")
        if epoch < 1 or batch < 0 or not step or step < 1 or by_attempt.get((step,)) is not row:
            continue
        img = image_index.get(tuple(row.get(k) for k in image_key))
        if img is not None and any(images[img].get(k) != row.get(k) for k in ("image_index", "bucket_reso")):
            img = None
        outcome = row.get("outcome")
        if outcome not in ("optimizer_step", "guardian_skip", "amp_skip"):
            outcome = "unknown"
        t = row.get("timestep")
        for key, value in zip(links, (grad_index.get(coord), epoch, step, row.get("optimizer_calls_after"),
                                      outcome, row.get("lr_nonzero"), img, t if t is not None and t >= 0 else None)):
            links[key].append(value)

    settings = resolved or {}
    precision = _section(settings, "args").get("mixed_precision")
    # A blank fp16 scale (or an invalid cell) must not silently become 1.
    unscaled = precision in ("bf16", "no")
    mode = _section(settings, "guardian").get("mode")
    initial = []
    nonfinite = []
    for i, row in enumerate(rows):
        norm = row.get("grad_norm")
        if norm is not None and not math.isfinite(norm):
            nonfinite.append(i)
    # Only label the initial Guardian window if the sequence is known from its start.
    if mode in ("stable", "stable_no_threshoff", "gamble"):
        known = 0
        for index, (step, i) in enumerate(sorted(zip(links["attempt"], links["grad_index"])), 1):
            if step != index or i != index - 1 or rows[i].get("grad_norm") is None:
                break
            if index == 1 and (rows[i]["epoch"], rows[i]["batch_index"]) != (1, 0):
                break
            known += int(mode == "stable" or math.isfinite(rows[i]["grad_norm"]))
            if known >= 200:
                break
            initial.append(i)
    return dict(links=links, nonfinite=nonfinite, unscaled=unscaled, initial=initial,
                unmatched=len(rows) - sum(i is not None for i in links["grad_index"]),
                ambiguous=len(opportunities) - len(links["attempt"]))


def _beta_status(resolved, scope):
    """Per-tensor betas are fixed by the bound, but need not be equal across groups."""
    settings = resolved or {}
    groups = settings.get("optimizer_groups_at_start") if isinstance(settings, dict) else None
    if not isinstance(groups, list) or not groups:
        return "unknown"
    mapping = _section(_section(settings, "opportunity"), "component_groups")
    targets = mapping.get(scope)
    values = {}
    for group in groups:
        if not isinstance(group, dict) or type(group.get("index")) is not int or group["index"] in values:
            return "unknown"
        betas = _section(group, "options").get("betas")
        values[group["index"]] = safe_float(betas[1]) if isinstance(betas, list) and len(betas) == 2 else None
    if not targets:
        # Without the scope mapping a uniform value for all groups is sufficient.
        targets = list(values)
        if len(set(values.values())) > 1:
            return "unknown"
    if not isinstance(targets, list) or not all(type(i) is int for i in targets):
        return "unknown"
    used = {values.get(i) for i in targets}
    if not used or None in used or not all(0 < b < 1 for b in used):
        return "unknown"
    return "uniform" if len(used) == 1 else "mixed"


def share_intervals(groups, adjustments, opportunities, resolved):
    """Mark breaks *before* projection to scatter columns drops target counts.

    Only adjacent calls on the same observed clock can be multiplied. Attempt
    numbers may jump because Guardian and AMP can both bypass the optimizer.
    """
    unique = _unique(adjustments, "scope", "attempt_step")
    calls = Counter((r.get("scope"), r.get("optimizer_calls_after")) for r in adjustments)
    by_attempt = _unique(opportunities, "attempt_step")
    seen = {r.get("attempt_step") for r in opportunities}
    by_scope = defaultdict(list)
    for r in adjustments:
        if (r.get("attempt_step") or 0) > 0:
            by_scope[r.get("scope")].append(r)
    for group in groups:
        scope = group["scope"]
        valid = {x for epoch in group["epochs"] for x in epoch.get("samples", {}).get("attempt_step", [])}
        starts, invalid = [], []
        prev = None
        for row in sorted(by_scope[scope], key=lambda r: r["attempt_step"]):
            step, call = row["attempt_step"], row.get("optimizer_calls_after")
            if step not in valid or unique.get((scope, step)) is not row:
                prev = None
                continue
            # If both streams cover a step, don't let either override the other.
            op = by_attempt.get((step,))
            mismatch = step in seen and (op is None or op.get("outcome") != "optimizer_step"
                                         or op.get("epoch") != row["epoch"] or op.get("optimizer_calls_after") != call)
            observed = row.get("share_limit") is None
            inconsistent = (row.get("gradient_factor") == 1 and row.get("share_after") != row.get("share_before"))
            if calls[scope, call] != 1 or mismatch or inconsistent:
                invalid.append(step)
                prev = None
                continue
            if (prev is None or call != prev["optimizer_calls_after"] + 1
                    or row["share_min_step"] != prev["share_min_step"] + 1
                    or row["share_numel"] != prev["share_numel"]
                    or row["epoch"] not in (prev["epoch"], prev["epoch"] + 1)
                    or observed != (prev.get("share_limit") is None)):
                starts.append(step)
            prev = row
        group["history"] = dict(starts=starts, invalid=invalid, beta=_beta_status(resolved, scope))
