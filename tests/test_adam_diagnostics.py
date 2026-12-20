"""The optional TE diagnostic stream must not alter training or double-count decisions."""
import json
from types import SimpleNamespace

import pytest
import torch

from library.adam_update_bound import AdamUpdateBound
from library.sdxl_step_controls import _Table, BOUND_COLUMNS, ADJUSTMENT_COLUMNS, check_report_paths
from tools.lora_diagnostic_adam import analyze_adam_adjustment
from tools.make_lora_diagnostic_report import main


@torch.no_grad()
def test_support_counts_continuations_and_mixed_learning_rates_once():
    p, q = [torch.nn.Parameter(torch.zeros(4)) for _ in range(2)]
    cfg = dict(lr=0., betas=(.9, .999), eps=1e-8, weight_decay=0., skip_zeros=False,
               optim_bits=8, min_8bit_size=4)
    groups = [dict(cfg, params=[v]) for v in (p, q)]
    opt = SimpleNamespace(param_groups=groups, state={}, get_config=lambda gi, pi, group: group,
                          decay_after_update=True)
    bound = AdamUpdateBound(opt, {id(t): "te1" for t in (p, q)}, apply=True, log=True, support_te1=True)

    def advance(attempt, gradient, move):
        for v in (p, q):
            v.grad = torch.full_like(v, gradient)
        batches = bound.before(opt)
        with bound.share_limits["te1"].adjust(opt, bound):
            for v in (p, q):
                state = opt.state.setdefault(v, dict(step=0, state1=torch.ones_like(v, dtype=torch.uint8),
                                                     state2=torch.zeros_like(v, dtype=torch.uint8)))
                state["step"] += 1
                v.add_(move)
            bound.after(opt, batches)
        base = bound.take_rows(1, attempt)
        row, = bound.take_adjustment_rows(1, attempt)
        assert not bound.take_adjustment_rows(1, attempt + 1)
        assert row["share_numel"] == 8 and row["attempt_step"] == attempt
        assert row["share_limit"] is None and row["share_after"] is None
        assert "te1_second_moment_sum" not in opt.state[p]
        return base, row

    base, first = advance(1, 1., 0.)
    assert not base and first["share_before"] == 1 and not first["share_eligible"]
    assert "support_changed" not in first
    groups[0]["lr"], groups[1]["lr"] = .001, .002
    base, second = advance(3, 0., .01)
    assert len(base) == 2 and second["support_changed"] == second["positive_numel"] == 8
    assert second["support_continued"] == 0 and second["applied_same_direction"] == 0
    assert second["optimizer_calls_after"] == 2
    base, third = advance(4, 0., .0005)
    assert third["support_changed"] == third["support_continued"] == 8
    assert third["support_delta_l2"] == pytest.approx((8 ** .5) * .0005, rel=.001)
    assert sum(g["over_count"] for g in base) == 0
    # A fresh observer cannot reconstruct a partial history, and must not stop training.
    observer = AdamUpdateBound(opt, {id(v): "te1" for v in (p, q)}, apply=False, log=True)
    observer.before(opt)
    with observer.share_limits["te1"].adjust(opt, observer):
        pass
    assert not observer.take_adjustment_rows(2, 5)


@pytest.mark.parametrize("limit", [None, .97])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_log_does_not_change_parameters_gradients_state_or_rng(limit):
    pytest.importorskip("bitsandbytes")
    from library.adamw8bit_fast import AdamW8bitFast

    def run(log):
        a, b, u = params = [torch.nn.Parameter(torch.zeros(4096, device="cuda")) for _ in range(3)]
        opt = AdamW8bitFast(params, lr=.001)
        bound = AdamUpdateBound(opt, {id(a): "te1", id(b): "te2"}, apply=True, log=log,
                                support_te1=True, support_te2=True, share_limit=limit, share_limit_te2=limit)
        opt.adam_update_bound = bound
        rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        for i in range(1, 20):
            for v in params:
                v.grad = torch.full_like(v, 1000. if i == 17 and v is not u else 1.)
            grads = [v.grad.clone() for v in params]
            opt.step()
            assert all(torch.equal(v.grad, g) for v, g in zip(params, grads))
            rows = bound.take_adjustment_rows(1, i)
            if log:
                assert [r["scope"] for r in rows] == ["te1", "te2"]
                for row in rows:
                    assert row["share_eligible"] == (i > 16)
                    if i == 17:
                        assert row["share_before"] > .99
                        if limit is None:
                            assert row["gradient_factor"] is row["share_after"] is None
                        else:
                            assert 0 < row["gradient_factor"] < 1
                            assert row["share_after"] == pytest.approx(limit)
            else:
                assert rows == []
        assert torch.equal(rng[0], torch.get_rng_state()) and torch.equal(rng[1], torch.cuda.get_rng_state())
        return [(v.detach(), opt.state[v]) for v in params]

    for (left, x), (right, y) in zip(run(False), run(True)):
        assert torch.equal(left, right) and x.keys() == y.keys()
        for k, v in x.items():
            assert torch.equal(v, y[k]) if torch.is_tensor(v) else v == y[k]


def sample(step, before, limit=None, **overrides):
    row = dict(epoch=1, attempt_step=step, optimizer_calls_after=step, scope="te1", share_min_step=step,
               share_eligible=step > 16, share_before=before, share_numel=16, share_limit=limit,
               share_after=before if limit else None, gradient_factor=1. if limit else None)
    row.update(overrides)
    return row


def test_missing_duplicate_and_ineligible_observations():
    early = sample(1, 1.)
    measured = sample(17, .6)
    rows = [early, sample(2, .5), sample(2, .4), measured, sample(18, float("nan")),
            sample(19, .8, support_changed=1, support_continued=None, positive_numel=16,
                   applied_l2=.3, applied_same_direction=2)]
    result = analyze_adam_adjustment(rows, [dict(epoch=1, attempt_step=3, outcome="guardian_skip")])
    entry, = result["groups"]
    assert result["omitted"] == 4 and entry["measured"] == 2 and entry["eligible"] == 1
    assert result["skips"] == {1: [[3, "guardian_skip"]]}
    assert entry["share_peak"] == 60 and entry["share_limit"] is None and "support_changed" not in entry


def test_neighbor_values_require_matching_clocks_and_complete_groups():
    row = sample(21, .95, optimizer_calls_after=18, positive_numel=16, applied_l2=.1,
                 applied_same_direction=3, support_changed=5, support_continued=3, support_delta_l2=.02)
    base = dict(scope="te1", mode="te", epoch=1, attempt_step=21, optimizer_calls_after=18,
                numel=8, over_count=2, prior_m_only_codes=1, max_ratio=1.05)
    other = dict(base, over_count=1, max_ratio=2.)
    opp = dict(epoch=1, attempt_step=21, optimizer_calls_after=18, outcome="optimizer_step", timestep=12)

    def joined(bounds, opportunities):
        stats = analyze_adam_adjustment([row], opportunities, bounds)
        return stats["groups"][0]["epochs"][0]["samples"]

    values = joined([base, other], [opp])
    assert values["over_count"] == [3] and values["max_ratio"] == [2.]
    assert values["prior_m_only_codes"] == [2] and values["timestep"] == [12]
    assert values["support_changed"] == [5] and values["support_continued"] == [3]
    assert joined([base], [opp])["over_count"] == [None]
    assert joined([base, dict(other, optimizer_calls_after=19)], [opp])["max_ratio"] == [None]
    assert joined([base, other], [dict(opp, epoch=2)])["timestep"] == [None]


def test_report_with_both_streams_and_no_opportunity_log(tmp_path):
    def write(kind, rows):
        columns = BOUND_COLUMNS if kind == "adam_bound" else ADJUSTMENT_COLUMNS
        table = _Table(tmp_path / f"{kind}+sample.csv", columns)
        for row in rows:
            table.append(row)
        table.flush()

    base = dict(scope="te1", mode="te", max_streak=4, max_same_direction=3)
    write("adam_bound", [dict(base, epoch=1, attempt_step=17, numel=4, over_count=1),
                                 dict(base, epoch=1, attempt_step=17, numel=12, over_count=0),
                                 dict(base, epoch=2, attempt_step=18, numel=16, over_count=0)])
    positive = dict(positive_numel=16, applied_l2=4., applied_same_direction=2, support_changed=2,
                    support_delta_l2=.5, support_continued=1)
    write("adam_adjustment", [sample(1, 1., .98), sample(17, .99, .98, share_after=.98, gradient_factor=.7, **positive),
                                      sample(18, .4, .98, epoch=2, **positive), sample(17, .25, scope="te2")])
    argv = ["--base_name", "sample", "--input_dir", str(tmp_path), "--skip_lora_analysis"]
    check_report_paths(tmp_path, "sample")
    main(argv, exclusive=True)
    root = tmp_path / "diagnostic_report"
    with pytest.raises(FileExistsError):
        check_report_paths(tmp_path, "sample")
    with pytest.raises(FileExistsError):
        main(argv, exclusive=True)
    report = json.loads((root / "sample_diagnostic.json").read_text(encoding="utf-8"))
    first, second = report["adam_adjustment"]["groups"]
    assert first["share_peak"] == 99 and first["interventions"] == 1 and first["eligible"] == 2
    assert first["support_continued"] == 2 and first["distance_pct"] == pytest.approx(12.5)
    assert first["epochs"][0]["hits"][0]["attempt_step"] == 17
    assert first["epochs"][1]["share_p95"] == 40 and second["share_limit"] is None
    assert report["charts"]["adam_bound"][0]["series"][0]["y"] == [62500., 0.]
    assert report["charts"]["adam_support"][0]["series"][0]["y"] == [3., 3.]
    assert report["charts"]["adam_share"][0]["series"][-1]["x"] == [1]
    html = (root / "sample_diagnostic.html").read_text(encoding="utf-8")
    assert "継続補助" in html and "観測のみ" in html and "mountAdamDetail" in html
    assert "@@ADAM_SCRIPT@@" not in html and "adam-points" in html
    for section in ("adam_bound", "adam_support", "adam_share"):
        assert html.count(f"id='charts-{section}'") == 1
        assert f"id='section-{section}'" not in html


def test_automatic_report_does_not_join_an_old_opportunity_log(tmp_path):
    # Two calls with the same output name, with different logging options.
    old = tmp_path / "opportunity+sample.csv"
    old.write_text("epoch,attempt_step,optimizer_calls_after,outcome,timestep\n"
                   "1,17,17,optimizer_step,900\n1,18,17,guardian_skip,50\n", encoding="utf-8")
    table = _Table(tmp_path / "adam_adjustment+sample.csv", ADJUSTMENT_COLUMNS)
    for step in (17, 18):
        table.append(sample(step, .65))
    table.flush()
    argv = ["--base_name", "sample", "--input_dir", str(tmp_path), "--skip_lora_analysis"]
    paths = dict(model=str(tmp_path / "sample.safetensors"), adam_adjustment=table.path)
    main(argv, run_paths=paths)
    output = tmp_path / "diagnostic_report" / "sample_diagnostic.json"
    data = json.loads(output.read_text(encoding="utf-8"))["adam_adjustment"]
    assert not data["skips"]
    assert "timestep" not in data["groups"][0]["epochs"][0]["samples"]
    with pytest.raises(FileExistsError):
        main(argv, run_paths=paths)
    # A manual rebuild can still discover the named files.
    main(argv)
    manual = json.loads(output.read_text(encoding="utf-8"))["adam_adjustment"]
    assert manual["groups"][0]["epochs"][0]["samples"]["timestep"] == [900, None]
    # If both are from the current run, the automatic join must match the manual one.
    current = tmp_path / "current"
    main([*argv, "--output_dir", str(current)], run_paths={**paths, "opportunity": old})
    joined = json.loads((current / output.name).read_text(encoding="utf-8"))
    assert joined["adam_adjustment"] == manual


@pytest.mark.parametrize("with_opportunity", [False, True])
def test_automatic_report_without_metric_logs(tmp_path, monkeypatch, with_opportunity):
    from tools import make_lora_diagnostic_report as report

    # Unused logs and settings from other runs must never be opened.
    for name in ("adam_adjustment+sample.csv", "adam_bound+sample.csv", "gradient_logs+sample.txt",
                 "rank_logs+sample.txt", "dq_delta_logs+sample.txt", "group_loss_epoch+sample.csv"):
        (tmp_path / name).write_bytes(b"\xff")
    stale = tmp_path / "run_records" / "previous"
    stale.mkdir(parents=True)
    (stale / "manifest.json").write_text("invalid", encoding="utf-8")
    model = tmp_path / "sample.safetensors"
    model.touch()
    paths = {"model": str(model)}
    monkeypatch.setattr(report, "analyze_lora_checkpoint", lambda path, bins: {"model": path})
    if with_opportunity:
        path = tmp_path / "opportunity+sample.csv"
        path.write_text("epoch,attempt_step,optimizer_calls_after,outcome,timestep\n"
                        "1,1,1,optimizer_step,42\n1,2,1,amp_skip,70\n", encoding="utf-8")
        paths["opportunity"] = path
    main(["--base_name", "sample", "--input_dir", str(tmp_path)], run_paths=paths)
    root = tmp_path / "diagnostic_report"
    data = json.loads((root / "sample_diagnostic.json").read_text(encoding="utf-8"))
    html = (root / "sample_diagnostic.html").read_text(encoding="utf-8")
    assert data["lora"]["model"] == str(model)
    assert data["training_settings"]["status"] == "unavailable"
    assert "adam_adjustment" not in data and "adam_bound" not in data
    assert not data["grad"] and not data["dq"] and not data["rank"] and not data["group_loss"]
    assert "推移を表示できる学習ログがありません" in html
    assert data["diagnostics"]["score"] is None
    assert "学習推移は未計測" in html
    if with_opportunity:
        assert data["opportunity_summary"] == {"optimizer_step": 1, "guardian_skip": 0, "amp_skip": 1}
        assert "画像別ログの集計" in html
    else:
        assert "opportunity_summary" not in data


def test_manual_report_still_rejects_an_empty_directory(tmp_path):
    with pytest.raises(FileNotFoundError, match="入力ログ"):
        main(["--base_name", "sample", "--input_dir", str(tmp_path)])
