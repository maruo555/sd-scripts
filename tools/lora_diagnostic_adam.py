"""Aggregate TE Adam measurements without confusing elements, groups and encoder decisions."""
from collections import Counter, defaultdict
import math

import csv
from pathlib import Path


def safe_float(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


_INTS = set(("epoch attempt_step optimizer_calls_after tensor_step numel over_count max_streak max_same_direction "
             "prior_m_only_codes positive_numel applied_same_direction support_changed support_continued "
             "share_numel share_min_step timestep").split())


def _cell(key, value):
    if not value:
        return None
    if key in ("scope", "mode", "outcome"):
        return value
    if key == "share_eligible":
        return {"true": True, "false": False}.get(value.lower())
    if key in _INTS:
        return int(value) if value.isdecimal() else None
    return safe_float(value)


def read_adam_data(root, name, *, run_paths=None):
    """Only manual rebuilds discover logs by output name in the shared directory."""
    def rows(kind, keys=None):
        if run_paths is None:
            path = Path(root) / f"{kind}+{name}.csv"
        elif run_paths.get(kind) is not None:
            path = Path(run_paths[kind])
        else:
            return None
        if not path.is_file():
            return None
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return [{key: _cell(key, value) for key, value in record.items() if key and (not keys or key in keys)}
                    for record in csv.DictReader(stream)]

    data = {}
    bounds = rows("adam_bound")
    if bounds is not None:
        data["adam_bound"] = dict(status="complete", path=f"adam_bound+{name}.csv", **analyze_adam_bound(bounds))
    events = rows("adam_adjustment")
    images = rows("opportunity", {"epoch", "attempt_step", "optimizer_calls_after", "outcome", "timestep"})
    if images is not None:
        outcomes = Counter(row.get("outcome") for row in images)
        data["opportunity_summary"] = {key: outcomes[key] for key in ("optimizer_step", "guardian_skip", "amp_skip")}
    if events is not None:
        data["adam_adjustment"] = dict(status="complete", path=f"adam_adjustment+{name}.csv",
                                       **analyze_adam_adjustment(events, images or [], bounds or []))
    return data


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
