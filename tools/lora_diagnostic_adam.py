"""Aggregate TE Adam measurements without confusing elements, groups and encoder decisions."""
from collections import Counter, defaultdict
import math

from tools.lora_diagnostic_numbers import safe_float


def _bound_stats(rows):
    size = sum(r["numel"] for r in rows)
    count = sum(r["over_count"] for r in rows)
    prior = [r.get("prior_m_only_codes") for r in rows]
    ratios = [safe_float(r.get("max_ratio")) for r in rows]
    return dict(numel=size, over_count=count, over_ppm=1e6 * count / size,
                max_streak=max(r["max_streak"] for r in rows),
                max_same_direction=max(r["max_same_direction"] for r in rows),
                prior_m_only_codes=sum(prior) if None not in prior else None,
                max_ratio=max((v for v in ratios if v is not None), default=None))


def analyze_adam_bound(rows):
    """A call may update several groups with different learning rates or clocks."""
    buckets = defaultdict(list)
    for row in rows:
        key = row.get("scope"), row.get("mode")
        size, hits = row.get("numel"), row.get("over_count")
        streak, same = row.get("max_streak"), row.get("max_same_direction")
        if (key[0] not in ("te1", "te2") or key[1] not in ("te", "observe")
                or None in (size, hits, streak, same) or size <= 0 or not 0 <= hits <= size or not 0 <= same <= streak):
            continue
        buckets[key].append(row)
    groups = []
    for (scope, mode), records in sorted(buckets.items()):
        epochs = defaultdict(list)
        for r in records:
            if (r.get("epoch") or 0) > 0:
                epochs[r["epoch"]].append(r)
        groups.append(dict(scope=scope, mode=mode, **_bound_stats(records),
                           epochs=[dict(epoch=e, **_bound_stats(v)) for e, v in sorted(epochs.items())]))
    return dict(groups=groups, omitted=len(rows) - sum(map(len, buckets.values())))


def _nonnegative(value):
    return value is not None and math.isfinite(value) and value >= 0


def analyze_adam_balance(rows):
    """Pool by element count and L2 energy across groups of different sizes."""
    buckets = defaultdict(list)
    names = ("ratio_low", "ratio_high", "protected", "enlarged", "reduced")
    for row in rows:
        size = row.get("numel")
        if (row.get("scope") not in ("te1", "te2") or not size or size < 0 or (row.get("tensor_step") or 0) < 2
                or not all(row.get(k) is not None and 0 <= row[k] <= size for k in names)
                or not row["enlarged"] + row["reduced"] <= row["ratio_low"] + row["ratio_high"] <= size
                or row["enlarged"] > size - row["protected"] or not 1 <= (row.get("max_factor") or 0) <= 1.25
                or not all(_nonnegative(row.get(k)) for k in ("standard_l2", "balance_delta_l2", "applied_l2"))):
            continue
        buckets[row["scope"]].append(row)
    groups = []
    for scope, records in sorted(buckets.items()):
        size = sum(r["numel"] for r in records)
        enlarged = sum(r["enlarged"] for r in records)
        reduced = sum(r["reduced"] for r in records)
        reference = math.hypot(*(r["standard_l2"] for r in records))
        distance = math.hypot(*(r["balance_delta_l2"] for r in records))
        groups.append(dict(scope=scope, numel=size, enlarged=enlarged, reduced=reduced,
                           changed_pct=100 * (enlarged + reduced) / size, max_factor=max(r["max_factor"] for r in records),
                           distance_pct=100 * distance / reference if reference else None))
    return dict(groups=groups, omitted=len(rows) - sum(map(len, buckets.values())))


def _valid(row):
    # Optional blocks are blank for zero-LR updates, disabled features or missing history.
    if row.get("scope") not in ("te1", "te2") or any(
            (row.get(k) or 0) <= 0 for k in ("epoch", "attempt_step", "optimizer_calls_after")):
        return False
    n, changed = row.get("positive_numel"), row.get("support_changed")
    if n is not None and (n <= 0 or not _nonnegative(row.get("applied_same_direction"))
                          or not _nonnegative(row.get("applied_l2"))):
        return False
    if changed is not None and (not n or row.get("support_continued") is None
                                or not 0 <= row["support_continued"] <= changed <= n
                                or not _nonnegative(row.get("support_delta_l2"))):
        return False
    before, limit = row.get("share_before"), row.get("share_limit")
    if before is None:
        return n is not None and limit is None
    if not (0 <= before <= 1 and (row.get("share_numel") or 0) > 0 and (row.get("share_min_step") or 0) > 0
            and isinstance(row.get("share_eligible"), bool)):
        return False
    if row["share_eligible"] and row["share_min_step"] <= 16:
        return False
    after, factor = row.get("share_after"), row.get("gradient_factor")
    if limit is None:
        return after is None and factor is None
    return (0 < limit < 1 and after is not None and 0 <= after <= 1 and factor is not None and 0 < factor <= 1
            and (factor == 1 or (row["share_eligible"] and before > limit)))


def _summary(rows):
    positive = [r for r in rows if r.get("positive_numel")]
    supported = [r for r in positive if r.get("support_changed") is not None]
    observed = [r for r in rows if r.get("share_before") is not None]
    judged = sorted(r["share_before"] for r in observed if r["share_eligible"])
    limits = {r.get("share_limit") for r in observed}
    triggered = [r for r in observed if _fired(r)]
    result = dict(positive_numel=sum(r["positive_numel"] for r in positive),
                  applied_same_direction=max((r["applied_same_direction"] for r in positive), default=None),
                  measured=len(observed), eligible=len(judged), interventions=len(triggered),
                  share_limit=next(iter(limits)) if len(limits) == 1 else None, mixed_limits=len(limits) > 1,
                  share_peak=100 * judged[-1] if judged else None,
                  share_p95=100 * judged[math.ceil(.95 * len(judged)) - 1] if judged else None)
    if supported:
        n = sum(r["positive_numel"] for r in supported)
        changed = sum(r["support_changed"] for r in supported)
        continued = sum(r["support_continued"] for r in supported)
        delta = math.hypot(*(r["support_delta_l2"] for r in supported))
        movement = math.hypot(*(r["applied_l2"] for r in supported))
        result.update(support_numel=n, support_changed=changed, support_continued=continued,
                      hit_change_ppm=1e6 * (changed - continued) / n, continuation_ppm=1e6 * continued / n,
                      distance_pct=100 * delta / movement if movement > 0 else None)
    return result


def _fired(row):
    return row.get("gradient_factor") is not None and row["gradient_factor"] < 1


def _coord(row):
    return (row.get("scope"), row.get("epoch"), row.get("attempt_step"), row.get("optimizer_calls_after"))


def _proposal(row, bounds):
    # Only join exact clocks. Groups in the upper-bound CSV are disjoint.
    groups = bounds.get(_coord(row))
    if not groups:
        return None, None, None
    size = sum(g["numel"] for g in groups)
    if ((row.get("positive_numel") is not None and row["positive_numel"] != size)
            or size > row["share_numel"] or len({g["mode"] for g in groups}) != 1):
        return None, None, None
    prior = [g.get("prior_m_only_codes") for g in groups]
    ratios = [safe_float(g.get("max_ratio")) for g in groups]
    return (sum(g["over_count"] for g in groups), sum(prior) if None not in prior else None,
            max(ratios) if None not in ratios else None)


def analyze_adam_adjustment(rows, opportunities, bound_rows=()):
    """Emit epoch summaries and lossless scatter samples for the standalone report."""
    keys = ("scope", "attempt_step")
    counts = Counter(tuple(r.get(k) for k in keys) for r in rows)
    buckets = defaultdict(list)
    for r in rows:
        if counts[tuple(r.get(k) for k in keys)] == 1 and _valid(r):
            buckets[r["scope"]].append(r)
    # Only mark confirmed skips. A gap in the Adam stream alone has several possible causes.
    skips = defaultdict(list)
    timesteps = {}
    occurrences = Counter(r.get("attempt_step") for r in opportunities)
    for r in opportunities:
        if ((r.get("attempt_step") or 0) <= 0 or (r.get("epoch") or 0) <= 0
                or occurrences[r["attempt_step"]] != 1):
            continue
        if r.get("outcome") in ("guardian_skip", "amp_skip"):
            skips[r["epoch"]].append([r["attempt_step"], r["outcome"]])
        elif r.get("outcome") == "optimizer_step":
            timesteps[_coord(r)[1:]] = r.get("timestep")
    bounds = defaultdict(list)
    for r in bound_rows:
        if (r.get("mode") in ("te", "observe") and (r.get("numel") or 0) > 0
                and r.get("over_count") is not None and 0 <= r["over_count"] <= r["numel"]):
            bounds[_coord(r)].append(r)
    groups = []
    for scope, records in sorted(buckets.items()):
        by_epoch = defaultdict(list)
        for r in sorted(records, key=lambda r: r["attempt_step"]):
            by_epoch[r["epoch"]].append(r)
        epochs = []
        for e, steps in sorted(by_epoch.items()):
            epoch = dict(epoch=e, **_summary(steps))
            # Column arrays keep long training runs compact. Retain both clocks.
            samples = [r for r in steps if r.get("share_before") is not None]
            if samples:
                epoch["samples"] = {field: [r.get(field) for r in samples] for field in (
                    "attempt_step", "optimizer_calls_after", "share_min_step", "share_eligible", "share_before")}
                points = epoch["samples"]
                if timesteps:
                    points["timestep"] = [timesteps.get(_coord(r)[1:]) for r in samples]
                if bounds:
                    proposals = zip(*(_proposal(r, bounds) for r in samples))
                    for field, values in zip(("over_count", "prior_m_only_codes", "max_ratio"), proposals):
                        points[field] = list(values)
                if "support_changed" in epoch:
                    for field in ("support_changed", "support_continued"):
                        points[field] = [r.get(field) for r in samples]
                if epoch["mixed_limits"]:
                    epoch["samples"]["share_limit"] = [r.get("share_limit") for r in samples]
                epoch["hits"] = [dict(attempt_step=r["attempt_step"], share_after=r["share_after"],
                                      gradient_factor=r["gradient_factor"]) for r in samples if _fired(r)]
            epochs.append(epoch)
        groups.append(dict(scope=scope, epochs=epochs, **_summary(records)))
    return dict(groups=groups, skips=dict(skips), omitted=len(rows) - sum(map(len, buckets.values())))
