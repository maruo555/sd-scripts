"""Offline regression cases for the gradient shortlist and TE contribution traces."""
import json
import math
from pathlib import Path
import shutil
import subprocess

import pytest

from library.training_diagnostics import RunCsvWriter
from library.training_run import TrainingRun
from library.training_settings import save_settings
from tools.lora_diagnostic_adam import analyze_adam_adjustment
from tools.lora_diagnostic_analysis import analyze_gradient, analyze_opportunity
from tools.lora_diagnostic_inspection import gradient_inspection, share_intervals
from tools.lora_report_publication import HTML_PATH, read_published_report
from tools.lora_run_reader import RunReader
from tools.make_lora_diagnostic_report import Options, generate_report


def grad(batch, norm, scale=8.0, epoch=1):
    return dict(epoch=epoch, batch_index=batch, grad_norm=norm, grad_scale=scale, threshold=80., loss=.25)


def attempt(step, call, batch, outcome="optimizer_step", **change):
    row = dict(epoch=1, batch_index=batch, attempt_step=step, optimizer_calls_after=call, outcome=outcome,
               image_id="I0000000000000000", dataset_index=0, subset_index=0, image_index=1, timestep=50,
               bucket_reso="512x512", lr_nonzero=True)
    for part in ("unet", "te1", "te2"):
        for field in ("min", "max"):
            row[f"{part}_lr_{field}"] = 0.
    return {**row, **change}


def share(step, call, value=.25, **change):
    row = dict(scope="te1", epoch=1, attempt_step=step, optimizer_calls_after=call, share_before=value,
               share_numel=8, share_min_step=call, share_eligible=call > 16, share_limit=.8,
               share_after=value, gradient_factor=1.)
    return {**row, **change}


def settings(*betas):
    return dict(args=dict(mixed_precision="fp16"), guardian=dict(mode="stable_no_threshoff"),
                optimizer_groups_at_start=[dict(index=i, options=dict(betas=[.9, v])) for i, v in enumerate(betas)],
                opportunity=dict(component_groups=dict(te1=list(range(len(betas))))))


def history(rows, opp=(), cfg=None):
    groups = analyze_adam_adjustment(rows, opp)["groups"]
    share_intervals(groups, rows, opp, cfg)
    return groups[0]["history"]


def test_join_only_unique_coordinates():
    g = analyze_gradient([grad(0, 4.), grad(1, math.inf), grad(3, 4.), grad(0, 8., epoch=2)], 1)
    o = [attempt(1, 1, 0), attempt(2, 1, 1, "amp_skip"), attempt(3, 2, 2),
         attempt(4, 3, 3), attempt(5, 4, 3), attempt(6, 5, 0, epoch=2)]
    stats = gradient_inspection(g, o, analyze_opportunity(o)["images"], settings(.999))
    links = stats["links"]
    assert links["attempt"] == [1, 2, 3, 6]
    assert links["grad_index"] == [0, 1, None, 3]
    assert links["image"] == [0] * 4 and stats["nonfinite"] == [1]
    assert stats["ambiguous"] == 2 and stats["unmatched"] == 1
    assert stats["initial"] == [0, 1] and not stats["unscaled"]
    o[1]["attempt_step"] = 1
    stats = gradient_inspection(g, o, [], {"args": {"mixed_precision": "bf16"}})
    assert stats["links"]["attempt"] == [3, 6] and stats["unscaled"]


def test_segments_respect_both_clocks_target_and_beta():
    a = [share(1, 1), share(3, 2), share(4, 3, epoch=2), share(6, 5, epoch=2),
         share(7, 6, epoch=2, share_numel=9), share(8, 7, epoch=2, share_numel=9, share_min_step=1)]
    assert history(a, [attempt(2, 1, 1, "guardian_skip")], settings(.99, .99)) == {
        "starts": [1, 6, 7, 8], "invalid": [], "beta": "uniform"}
    assert history(a, [attempt(3, 1, 2)])["invalid"] == [3]
    assert history(a, [attempt(3, 2, 2, "amp_skip")])["invalid"] == [3]
    assert history(a, cfg=settings(.99, .999))["beta"] == "mixed"
    assert history(a)["beta"] == "unknown"
    assert history([share(1, 1), share(2, 1)])["invalid"] == [1, 2]
    assert history([share(1, 1), share(2, 2), share(2, 2), share(3, 3)])["starts"] == [1, 3]
    assert history([share(1, 1), share(2, 2, share_after=.4), share(3, 3)])["invalid"] == [2]


def test_published_inspection_and_browser_math(tmp_path):
    run = TrainingRun.create(tmp_path, "example", 42)
    save_settings(run, {}, resolved=settings(.999))
    writer = RunCsvWriter(run, ["gradient", "opportunity", "adam_adjustment"])
    writer.append("gradient", [grad(2, math.inf), grad(0, 8.), grad(1, 16., 32.), grad(3, 4., None)])
    writer.append("opportunity", [attempt(17, 17, 0), attempt(18, 18, 1, lr_nonzero=False),
                                  attempt(19, 18, 2, "amp_skip"), attempt(20, 19, 3)])
    rows = [share(17, 17, .96, share_after=.8, gradient_factor=.4), share(18, 18, .25),
            share(20, 19, .5), share(21, 20, 0., epoch=2)]
    rows.extend(share(i+1, i, 0., epoch=2) for i in range(21, 218))
    rows.extend([share(219, 218, 0., epoch=2, share_numel=16),
                 share(17, 17, .6, scope="te2", share_limit=None, share_after=None, gradient_factor=None)])
    writer.append("adam_adjustment", rows)
    assert writer.close()
    run.finish("completed", "complete")
    generate_report(run, Options(skip_lora_analysis=True))
    report, error = read_published_report(RunReader(run.directory))
    assert not error
    assert report["inspection"]["nonfinite"] == [2]
    assert report["adam_adjustment"]["groups"][0]["history"]["starts"] == [17, 219]
    html = (run.directory / HTML_PATH).read_text(encoding="utf-8")
    assert "D01" in html and "D02" in html and "mountInspection" in html
    assert "inspect-history" in html and "adam-inspect" in html and "@@ADAM_SCRIPT@@" not in html
    if not shutil.which("node"):
        return
    script = Path(__file__).resolve().parents[2] / "tools" / "lora_report_assets" / "inspection.js"
    code = "const reportData = {}, document = {getElementById() {return null}};\n"
    code += script.read_text(encoding="utf-8") + r"""
const assert = require('node:assert/strict');
const report = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
const {byStep} = inspectionIndex(report);
const a = byStep.get(17), b = byStep.get(18), c = byStep.get(19);
assert.equal(a.g, 1);
assert.equal(b.g, .5);
assert.equal(b.lr, false);
assert.equal(a.threshold, 10);
assert.equal(c.te1, undefined);
assert.equal(c.reason, '非有限');
assert.equal(byStep.get(20).g, null);
assert.equal(byStep.get(20).reason, '倍率不明');
assert.equal(a.te1.value, .8);
assert.equal(a.te2.observed, true);
assert.equal(a.te2.value, .6);
const trace = inspectionCurve(a.te1);
assert.equal(trace.points.length, 201);
assert.equal(trace.points[2].step, 20);
assert.equal(trace.interrupted, true);
assert(Math.abs(trace.values[200] - .3) < 1e-14);
assert.equal(inspectionShare(a.te1, 200), trace.values[200]);
assert.equal(inspectionShare(b.te1, 200), null);
assert.equal(inspectionShare(c.te1, 200), null);
"""
    subprocess.run(["node", "-e", code], input=json.dumps(report, allow_nan=False).encode(), check=True)
