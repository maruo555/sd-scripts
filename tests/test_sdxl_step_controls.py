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
