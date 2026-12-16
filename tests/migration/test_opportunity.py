"""Per-image observations, losses and outcomes use distinct clocks."""

from types import SimpleNamespace as NS

import pytest
import torch

from library.opportunity import OpportunityObserver, image_id
from library.training_diagnostics import RunCsvWriter
from library.training_run import TrainingRun
from library.training_settings import save_settings
from tools.lora_diagnostic_analysis import analyze_opportunity
from tools.lora_report_publication import HTML_PATH, read_published_report
from tools.lora_run_reader import RunReader
from tools.make_lora_diagnostic_report import Options, generate_report


def fixture():
    unet, te = torch.nn.Linear(2, 1), torch.nn.Linear(1, 1)
    te.text_encoder_index = 2
    network = NS(unet_loras=[unet], text_encoder_loras=[te])
    groups = [dict(params=[unet.weight], lr=0.), dict(params=[unet.bias], lr=0.), dict(params=list(te.parameters()), lr=0.)]
    optimizer = NS(param_groups=groups, step_was_skipped=False)
    images = {"private/b": NS(num_repeats=2, bucket_reso=(320, 640)),
              "private/a": NS(num_repeats=3, bucket_reso=(320, 640))}
    dataset = NS(datasets=[NS(batch_size=1, image_data=images, seed=43)])
    return dataset, network, optimizer


def observations():
    dataset, network, opt = fixture()
    observer = OpportunityObserver(dataset, network, opt)
    assert observer.settings["dataset_seeds"] == [43]
    assert observer.settings["component_groups"] == {"unet": [0, 1], "te1": [], "te2": [2]}
    rows = []
    for i, (key, t) in enumerate(zip("aabba", [0, 50, 99, 100, 200])):
        observer.begin(dict(image_keys=["private/" + key], subset_indices=[(0, 1)], opportunity_position=(4-i, 0)))
        observer.before_step(torch.tensor([t]), i)
        # The flag remains stale when Guardian bypasses step. LR changes after every attempt here.
        opt.step_was_skipped = i in (1, 2)
        for j, group in enumerate(opt.param_groups):
            group["lr"] = (i+1) * (j+1) / 100
        rows.append(observer.finish(1, i+1, guardian_skipped=i == 2))
    return rows


def test_optimizer_outcomes_pre_step_lrs_and_privacy():
    rows = observations()
    assert all(r["sampled_timestep"] == r["timestep"] for r in rows)
    assert [r["outcome"] for r in rows] == ["optimizer_step", "amp_skip", "guardian_skip", "optimizer_step", "optimizer_step"]
    assert [r["optimizer_calls_after"] for r in rows] == [1, 1, 1, 2, 3]
    assert [r["lr_nonzero"] for r in rows] == [False, True, True, True, True]
    assert rows[0]["timestep"] == 0 and rows[0]["unet_lr_max"] == 0
    assert rows[1]["unet_lr_min"] == .01 and rows[1]["unet_lr_max"] == .02
    assert rows[1]["te1_lr_max"] is None and rows[1]["te2_lr_min"] == .03
    assert rows[0]["image_id"] == image_id("private/a") != image_id("other/a")
    assert rows[0]["sample_index"] == 4 and rows[0]["worker_epoch"] == 0 and rows[0]["image_index"] == 1
    assert rows[0]["num_repeats"] == 3 and rows[2]["num_repeats"] == 2
    assert "private" not in str(rows)


def test_sampled_and_applied_timestep_and_earlier_csv(tmp_path):
    from library.lora_run_schema import HEADERS
    from tools.lora_run_reader import read_csv
    columns = HEADERS["opportunity"][:-2]
    path = tmp_path / "old.csv"
    line = ",".join("160" if c == "timestep" else "" for c in columns)
    path.write_bytes((",".join(columns) + "\r\n" + line + "\r\n").encode("utf-8-sig"))
    assert read_csv(path, "opportunity").rows[0]["sampled_timestep"] == 160
    columns = HEADERS["opportunity"][:-1]
    path.write_bytes((",".join(columns) + "\r\n" + line + ",74\r\n").encode("utf-8-sig"))
    old = read_csv(path, "opportunity").rows[0]
    assert old["biased_timestep"] == old["sampled_timestep"] == 74 and old["timestep"] == 160


def test_standalone_report_and_flush(tmp_path):
    run = TrainingRun.create(tmp_path, "samples", 1)
    save_settings(run, {}, resolved={})
    writer = RunCsvWriter(run, ["opportunity"])
    writer.append("opportunity", observations())
    assert not RunReader(run.directory).stream("opportunity").rows
    writer.end_epoch(5)
    assert len(RunReader(run.directory).stream("opportunity").rows) == 5
    assert writer.close()
    run.finish("completed", "complete")
    generate_report(run, Options(skip_lora_analysis=True))
    reader = RunReader(run.directory)
    report, error = read_published_report(reader)
    assert not error
    stats = report["opportunity"]
    assert stats["counts"]["optimizer_step"] == 3 and stats["counts"]["nonzero_steps"] == 2
    assert stats["counts"]["lt100"] == 3 and stats["counts"]["lt100_optimizer_step"] == 1
    assert stats["counts"]["lt100_nonzero_steps"] == 0
    assert stats["counts"]["lt100_guardian_skip"] == stats["counts"]["lt100_amp_skip"] == 1
    assert stats["counts"]["adjacent"] == 2 and stats["counts"]["within_four"] == 3
    assert [r["expected_low"] for r in stats["images"]] == pytest.approx([1.8, 1.2])
    assert stats["images"][0]["lr_sum"]["unet_lr_max"] == pytest.approx(.08)
    html = (run.directory / HTML_PATH).read_text(encoding="utf-8")
    assert "画像別の学習機会" in html and "private/a" not in html
    assert reader.index["artifacts"]["opportunity"]["row_count"] == 5


def test_incomplete_log_does_not_join_neighbors_or_mix_buckets(tmp_path):
    rows = observations()
    rows[0]["bucket_reso"] = "64x64"
    stats = analyze_opportunity(rows + [rows[1]])
    assert stats["omitted"] == 2 and stats["gaps"] == 1
    assert stats["counts"]["within_four"] == stats["counts"]["adjacent"] == 1
    assert stats["images"][0]["expected_low"] == pytest.approx(1 + 1/3)
    run = TrainingRun.create(tmp_path, "partial", 1)
    writer = RunCsvWriter(run, ["opportunity"])
    for step in range(1, 102):
        writer.append("opportunity", [dict(rows[0], attempt_step=step)])
    assert len(RunReader(run.directory).stream("opportunity").rows) == 100
    assert not writer.close(interrupted=True)
    logged = RunReader(run.directory).stream("opportunity")
    assert logged.status == "partial" and len(logged.rows) == 101


def test_invalid_sample_is_not_attributed_to_first_image():
    dataset, network, optimizer = fixture()
    observer = OpportunityObserver(dataset, network, optimizer)
    with pytest.raises(ValueError, match="unregistered"):
        observer.begin(dict(image_keys=["missing"], subset_indices=[(0, 0)]))
    with pytest.raises(ValueError, match="one image"):
        observer.begin(dict(image_keys=["private/a", "private/b"], subset_indices=[(0, 0)]))
    dataset.datasets[0].batch_size = 2
    with pytest.raises(ValueError, match="batch size 1"):
        OpportunityObserver(dataset, network, optimizer)


def test_unconfirmed_call_and_registration_changes():
    dataset, network, optimizer = fixture()
    source = dataset.datasets[0].image_data["private/b"]
    original = OpportunityObserver(dataset, network, optimizer)
    source.caption = "second registration"
    updated = OpportunityObserver(dataset, network, optimizer)
    assert original.settings["registration_sha256"] != updated.settings["registration_sha256"]
    assert "second registration" not in str(updated.settings)
    del optimizer.step_was_skipped
    updated.begin(dict(image_keys=["private/b"], subset_indices=[(0, 1)]))
    updated.before_step(torch.tensor([1]), 0)
    row = updated.finish(1, 1, False)
    assert row["outcome"] == "unknown" and row["optimizer_calls_after"] is None
    stats = analyze_opportunity([row])
    assert stats["counts"]["unknown"] == 1 and stats["counts"]["optimizer_step"] == 0


@pytest.mark.parametrize("mode", ["observe", "te"])
def test_adam_report_without_other_logs(tmp_path, mode):
    run = TrainingRun.create(tmp_path, "test", 1)
    save_settings(run, {}, resolved={})
    writer = RunCsvWriter(run, ["adam_bound"])
    base = dict(scope="te1", mode=mode, max_streak=2, max_same_direction=1)
    writer.append("adam_bound", [
        dict(base, attempt_step=1, numel=400, over_count=2),
        dict(base, attempt_step=2, numel=600, over_count=1, max_same_direction=2),
        dict(base, attempt_step=1, scope="te2", numel=400, over_count=0, max_streak=0, max_same_direction=0),
        dict(base, attempt_step=3, numel=4, over_count=5),
    ])
    assert writer.close()
    run.finish("completed", "complete")
    generate_report(run, Options(skip_lora_analysis=True))
    report, error = read_published_report(RunReader(run.directory))
    assert not error
    stats = report["adam_bound"]
    te1, te2 = stats["groups"]
    assert stats["omitted"] == 1
    assert te1["over_ppm"] == 3000 and te1["mode"] == mode and te1["max_same_direction"] == 2
    assert te2["over_ppm"] == 0
    html = (run.directory / HTML_PATH).read_text(encoding="utf-8")
    assert "AdamW8bitFast の更新上限" in html and "3000.000" in html
