"""Synthetic SDXL step controls: image identity, LR timing and skip semantics."""
import argparse
import csv
import random
from types import SimpleNamespace as NS

import pytest
import torch

from library import sdxl_step_controls as controls


def options(*flags):
    parser = argparse.ArgumentParser()
    controls.add_arguments(parser)
    return parser.parse_args(flags, namespace=NS(
        seed=4, network_module="networks.lora", gradient_accumulation_steps=1, resume=None,
        min_timestep=None, max_timestep=None, optimizer_type="AdamW8bitFast",
        network_train_unet_only=False, full_fp16=False, full_bf16=False,
    ))


def dataset(i):
    subset = NS(subset_index=i)
    return NS(seed=i + 10, batch_size=1, subsets=[subset], image_to_subset={"key": subset},
              image_data={"key": NS(num_repeats=5, bucket_reso=(64, 128))})


def test_cli_default_off_and_independent():
    assert not controls.enabled(options())
    assert not controls.enabled(NS())
    for flags in [("--opportunity_log",), ("--adam_update_bound", "te"),
                  ("--adam_update_bound_log",)]:
        args = options(*flags)
        assert controls.enabled(args)
        controls.validate(args, NS(datasets=[dataset(0)]))
        if "--adam_update_bound" not in flags:
            assert args.adam_update_bound == "off"


def test_te_preset_matches_explicit_flags_and_does_not_select_unet():
    preset = options("--adam_te_preset", "standard")
    direct = options("--adam_update_bound", "te", "--adam_variance_support", "te",
                     "--adam_te1_share_limit", ".98", "--adam_te2_share_limit", ".93",
                     "--opportunity_log", "--adam_update_bound_log")
    for args in (preset, direct):
        assert controls.enabled(args)
        controls.validate(args, NS(datasets=[dataset(0)]))
        assert args.adam_unet_state_fp32 == "off" and not args.report_after_training
    assert {k: v for k, v in vars(preset).items() if k != "adam_te_preset"} == {
        k: v for k, v in vars(direct).items() if k != "adam_te_preset"
    }
    customized = options("--no-opportunity_log", "--adam_te2_share_limit", ".97",
                         "--adam_te_preset", "standard", "--no-adam_update_bound_log",
                         "--adam_unet_state_fp32", "kv_up", "--adam_variance_support", "te2")
    assert controls.enabled(customized)
    controls.validate(customized, NS(datasets=[]))
    assert not customized.opportunity_log and not customized.adam_update_bound_log
    meta = {}
    controls.update_metadata(customized, meta)
    assert meta == dict(ss_adam_te_preset="standard", ss_adam_update_bound="te", ss_adam_variance_support="te2",
                        ss_adam_te1_share_limit="0.98", ss_adam_te2_share_limit="0.97", ss_adam_unet_state_fp32="kv_up")


def test_kv_up_independent_of_te_and_report():
    args = options("--adam_unet_state_fp32", "kv_up")
    assert controls.enabled(args)
    args.network_train_unet_only = True
    controls.validate(args, NS(datasets=[]))
    assert args.adam_update_bound == "off" and not args.opportunity_log and not args.adam_update_bound_log
    for key, value in (("network_train_text_encoder_only", True), ("optimizer_type", "AdamWBnb"), ("resume", "path")):
        disabled = options("--adam_unet_state_fp32", "kv_up")
        setattr(disabled, key, value)
        with pytest.raises(ValueError, match="adam_unet_state_fp32"):
            controls.validate(disabled, NS())
    assert not controls.enabled(options("--report_after_training"))


@pytest.mark.parametrize("key,value", [
    ("adam_te_preset", "other"), ("adam_unet_state_fp32", "all"), ("adam_variance_support", "no"),
    ("adam_te1_share_limit", 0), ("adam_te2_share_limit", 1), ("adam_te1_share_limit", "0.9"),
    ("adam_te1_share_limit", float("nan")), ("report_after_training", "true"),
])
def test_bad_preset_config(key, value):
    args = options("--adam_te_preset", "standard")
    setattr(args, key, value)
    with pytest.raises(ValueError, match=key):
        controls.enabled(args)


@pytest.mark.parametrize("flags", [
    ["--adam_variance_support", "te1"], ["--adam_te2_share_limit", ".93"],
    ["--adam_te_preset", "standard", "--adam_update_bound", "off"],
])
def test_auxiliary_features_need_bound(flags):
    with pytest.raises(ValueError, match="adam_update_bound te"):
        controls.enabled(options(*flags))


def test_shared_output_adjustment_conflict_preserves_existing_files(tmp_path):
    args = options("--adam_te_preset", "standard")
    args.output_dir = tmp_path
    existing = tmp_path / "adam_adjustment+sample.csv"
    existing.write_text("previous", encoding="utf-8")
    with pytest.raises(FileExistsError, match="output_name"):
        controls.StepControls(args, NS(num_processes=1, gradient_accumulation_steps=1), None, None, None, "sample")
    assert list(tmp_path.iterdir()) == [existing]
    assert existing.read_text(encoding="utf-8") == "previous"


def test_legacy_encoder_lists_and_wrapped_optimizer_with_kv_preset(tmp_path):
    pytest.importorskip("bitsandbytes")
    from library.adamw8bit_fast import AdamW8bitFast

    args = options("--adam_te_preset", "standard", "--adam_unet_state_fp32", "kv_up")
    args.output_dir = tmp_path
    net = NS(unet_loras=[], _text_encoder_loras_by_encoder=[])
    for target in ("attn2_to_k", "attn2_to_q"):
        layer = torch.nn.Module()
        layer.lora_name = "lora_unet_middle_block_1_" + target
        layer.lora_up = torch.nn.Linear(4, 1024, bias=False)
        net.unet_loras.append(layer)
    te1, te2 = (torch.nn.Linear(4, 1024, bias=False) for _ in range(2))
    net._text_encoder_loras_by_encoder = [[te1], [te2]]
    params = [te1.weight, te2.weight, *(m.lora_up.weight for m in net.unet_loras)]
    raw = AdamW8bitFast([dict(params=[p]) for p in params])
    wrapped = NS(optimizer=raw, param_groups=raw.param_groups)
    accelerator = NS(num_processes=1, gradient_accumulation_steps=1, unwrap_model=lambda x: x)
    cpu = torch.get_rng_state()
    py = random.getstate()
    worker = controls.StepControls(args, accelerator, net, wrapped, NS(datasets=[dataset(0)]), "run")
    assert torch.equal(cpu, torch.get_rng_state()) and py == random.getstate()
    assert worker.bound is raw.adam_update_bound
    assert worker.bound.support_te1 and worker.bound.support_te2
    assert {k: g.limit for k, g in worker.bound.share_limits.items()} == {"te1": .98, "te2": .93}
    assert [raw.get_config(i, 0, g)["optim_bits"] for i, g in enumerate(raw.param_groups)] == [8, 8, 32, 8]
    assert worker.settings["unet_kv_up"] == dict(promoted=1, already_fp32=0, elements=4096)
    assert worker.groups == dict(te1=[0], te2=[1], unet=[2, 3])
    assert not raw.state
    worker.close()
    assert worker.report_paths() == {
        key: tmp_path / f"{key}+run.csv" for key in ("adam_adjustment", "adam_bound", "opportunity")
    }
    assert {p.name for p in tmp_path.iterdir()} == {f"{n}+run.csv" for n in ("adam_adjustment", "adam_bound", "opportunity")}


@pytest.mark.parametrize("key,value", [
    ("gradient_accumulation_steps", 2), ("cache_text_encoder_outputs_to_disk", True),
    ("resume", "a"), ("initial_step", 2), ("deepspeed", True), ("optimizer_type", "AdamW"),
    ("network_train_unet_only", True), ("full_fp16", True), ("full_bf16", True),
])
def test_reject_incompatible_configuration(key, value):
    args = options("--adam_update_bound_log")
    setattr(args, key, value)
    with pytest.raises(ValueError):
        controls.validate(args, NS(datasets=[dataset(0)]))


def test_nested_subset_identity_actual_calls_and_rates(tmp_path):
    a = options("--opportunity_log")
    a.output_dir = tmp_path
    datasets = NS(datasets=[dataset(0), dataset(1)])
    accelerator = NS(num_processes=1, gradient_accumulation_steps=1, unwrap_model=lambda x: x)
    u, t1, t2 = [torch.nn.Linear(1, 1) for _ in range(3)]
    net = NS(unet_loras=[u], _text_encoder_loras_by_encoder=[[t1], [t2]])
    opt = NS(param_groups=[dict(params=list(m.parameters()), lr=0.) for m in (t1, t2, u)])
    c = controls.StepControls(a, accelerator, net, opt, datasets, "test")
    assert c.settings["dataset_seeds"] == [10, 11]
    assert all(d.record_opportunity for d in datasets.datasets)
    skips = [(False, False), (True, True), (False, True), (False, False)]
    for i, (guard, amp) in enumerate(skips):
        state = random.getstate(), torch.get_rng_state()
        c.observe(dict(image_keys=["key"], subset_indices=[i % 2], opportunity_position=(i, 1)), 99, i)
        assert random.getstate() == state[0] and torch.equal(torch.get_rng_state(), state[1])
        opt.param_groups[1]["lr"] = (i + 1) / 100
        c.finish(1, i + 1, guard, amp)
    c.flush()
    assert c.report_paths() == {"opportunity": tmp_path / "opportunity+test.csv"}
    with (tmp_path / "opportunity+test.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["outcome"] for r in rows] == ["optimizer_step", "guardian_skip", "amp_skip", "optimizer_step"]
    assert [r["optimizer_calls_after"] for r in rows] == ["1", "1", "1", "2"]
    assert [r["lr_nonzero"] for r in rows] == ["false", "true", "true", "true"]
    assert float(rows[1]["te2_lr_max"]) == .01
    assert rows[0]["sampled_timestep"] == rows[1]["timestep"] == "99"
    assert rows[0]["timestep"] == "99"
    assert rows[0]["dataset_index"] == "0" and rows[1]["dataset_index"] == "1"
    assert rows[0]["subset_index"] == rows[1]["subset_index"] == "0"
    assert rows[0]["image_id"] == rows[1]["image_id"] and rows[0]["bucket_reso"] == "64x128"
    with pytest.raises(ValueError):
        c.observe(dict(image_keys=["key"], subset_indices=[2]), 99, 0)
    with pytest.raises(FileExistsError):
        controls.StepControls(a, accelerator, net, opt, datasets, "test")


@pytest.mark.parametrize("key,value", [
    ("adam_update_bound", "other"), ("adam_update_bound_log", "false"), ("opportunity_log", 1),
])
def test_toml_values_are_checked(key, value):
    args = options()
    setattr(args, key, value)
    with pytest.raises(ValueError, match=key):
        controls.enabled(args)


def test_observations_independent_of_optimizer():
    args = options("--opportunity_log")
    args.optimizer_type = "AdamW"
    group = NS(datasets=[dataset(0)])
    controls.validate(args, group)
    group.datasets[0].batch_size = 2
    with pytest.raises(ValueError, match="batch size"):
        controls.validate(args, group)

def test_non_sdxl_entry_rejects_toml_flags():
    from train_network import NetworkTrainer

    with pytest.raises(ValueError, match="sdxl_train_network"):
        NetworkTrainer().train(NS(opportunity_log=True))


def test_mixed_log_collision_creates_no_partial_run(tmp_path):
    args = options("--opportunity_log", "--adam_update_bound_log")
    args.output_dir = tmp_path
    existing = tmp_path / "adam_bound+test.csv"
    existing.write_bytes(b"previous")
    accelerator = NS(num_processes=1, gradient_accumulation_steps=1)
    with pytest.raises(FileExistsError, match="output_name"):
        controls.StepControls(args, accelerator, None, None, None, "test")
    assert existing.read_bytes() == b"previous"
    assert not (tmp_path / "opportunity+test.csv").exists()
