"""Public SDXL settings, with real upstream CLI/TOML loading and no model or dataset I/O."""

import random
from unittest import mock

import pytest
import toml

from library import maruo_training_config as config
from sdxl_train_network import SdxlNetworkTrainer, parse_training_args, setup_parser


@pytest.fixture(scope="module")
def parser():
    return setup_parser()


def settings(parser, *argv):
    return config.resolve_training_config(parse_training_args(parser, ["--network_module", "networks.lora", *argv]))


def test_image_shuffle_seed_is_separate_and_opt_in(parser, tmp_path):
    assert settings(parser, "--seed", "39").values["image_shuffle_seed"] is None
    path = config_file(tmp_path, {"training": {"image_shuffle_seed": 0}})
    base = settings(parser, "--config_file", path)
    assert base.values["image_shuffle_seed"] == 0 and base.training_features == {"image_shuffle_seed"}
    configured = settings(parser, "--config_file", path, "--image_shuffle_seed", "39", "--seed", "7")
    assert configured.values["image_shuffle_seed"] == 39
    assert not configured.observation_features
    for invalid in ("-1", str(2**32)):
        with pytest.raises(ValueError, match="image_shuffle_seed"):
            settings(parser, "--image_shuffle_seed", invalid)
    with pytest.raises(ValueError, match="dataset_class"):
        settings(parser, "--image_shuffle_seed", "39", "--dataset_class", "custom.Dataset")


def test_rank4_switch_only_modifies_existing_triton_path(parser, tmp_path):
    flags = ["--dq_delta_bits", "8", "--dq_delta_use_triton"]
    default = settings(parser, *flags)
    assert default.values["dq_delta_triton_rank4"]
    old = settings(parser, *flags, "--no-dq_delta_triton_rank4")
    assert not old.values["dq_delta_triton_rank4"]
    assert default.training_features == old.training_features
    path = config_file(tmp_path, {"training": {"dq_delta_triton_rank4": False}})
    assert settings(parser, *flags, "--config_file", path).values == old.values
    assert not settings(parser, "--dq_delta_triton_rank4").changes_training


def test_opportunity_is_opt_in_and_observation_only(parser):
    assert not settings(parser).values["opportunity_log"]
    result = settings(parser, "--opportunity_log")
    assert result.observation_features == {"opportunity_log"} and not result.changes_training
    with pytest.raises(ValueError, match="gradient_accumulation_steps 1"):
        settings(parser, "--opportunity_log", "--gradient_accumulation_steps", "2")


def test_standard_preset_and_local_precision_are_independent(parser, tmp_path):
    fast = ["--optimizer_type", "AdamW8bitFast"]
    preset = ["--adam_te_preset", "standard"]
    kv = ["--adam_unet_state_fp32", "kv_up"]
    explicit = settings(parser, *fast, "--adam_update_bound", "te", "--adam_variance_support", "te",
                        "--adam_te1_share_limit", "0.98", "--adam_te2_share_limit", "0.93",
                        "--adam_update_bound_log", "--opportunity_log")
    current = settings(parser, *fast, *preset)
    assert current.values == dict(explicit.values, adam_te_preset="standard")
    assert current.observation_features == {"adam_update_bound_log", "opportunity_log"}
    assert current.training_features == explicit.training_features
    path = config_file(tmp_path, {"training": {"adam_te_preset": "standard", "adam_te1_share_limit": .95}})
    custom = settings(parser, *fast, "--adam_te2_share_limit", ".99", "--config_file", path,
                      "--no-opportunity_log", "--no-adam_update_bound_log", "--adam_variance_support", "te1")
    assert not custom.observation_features
    assert custom.values["adam_te1_share_limit"] == .95 and custom.values["adam_te2_share_limit"] == .99
    assert custom.values["adam_variance_support"] == "te1"
    mixed = settings(parser, *fast, *kv, *preset)
    config.require_wired_features(mixed)
    assert mixed.training_features == current.training_features | {"adam_unet_state_fp32"}
    assert settings(parser, *fast, *kv).observation_features == set()
    assert settings(parser, *fast).training_features == settings(parser, *fast, "--adam_unet_state_fp32", "off").training_features
    with pytest.raises(ValueError, match="AdamW8bitFast"):
        settings(parser, "--optimizer_type", "AdamWBnb", *kv)
    with pytest.raises(ValueError, match="U-Net"):
        settings(parser, *fast, *kv, "--network_train_text_encoder_only")
    with pytest.raises(ValueError, match="resume"):
        settings(parser, *fast, *kv, "--resume", "checkpoint")
    trainer = SdxlNetworkTrainer()
    trainer.maruo_config = mixed
    metadata = {}
    trainer.update_metadata(metadata, None)
    assert metadata["ss_adam_unet_state_fp32"] == "kv_up" and metadata["ss_adam_te_preset"] == "standard"
    assert metadata["ss_adam_update_bound"] == "te" and metadata["ss_adam_te2_share_limit"] == "0.93"


@pytest.mark.parametrize("name,scopes", [
    ("balanced_te2", ("te2",)), ("balanced_te1", ("te1",)), ("balanced_both", ("te1", "te2")),
])
def test_balanced_presets_select_scopes_and_preserve_standard_options(parser, tmp_path, name, scopes):
    fast = ["--optimizer_type", "AdamW8bitFast"]
    flags = [*fast, "--adam_te_preset"]
    baseline = settings(parser, *flags, "standard")
    current = settings(parser, *flags, name)
    assert current.values == dict(baseline.values, adam_te_preset=name)
    assert not config.adam_balance_scopes(baseline.values)
    assert config.adam_balance_scopes(current.values) == scopes
    path = config_file(tmp_path, {"training": {"adam_te_preset": name}})
    quiet = settings(parser, *fast, "--config_file", path, "--no-adam_update_bound_log", "--adam_te2_share_limit", ".96")
    assert config.adam_balance_scopes(quiet.values) == scopes
    assert quiet.values["adam_te2_share_limit"] == .96 and quiet.observation_features == {"opportunity_log"}
    with pytest.raises(ValueError, match="variance support"):
        settings(parser, *flags, name, "--adam_variance_support", "te2" if "te1" in scopes else "te1")
    with pytest.raises(ValueError, match="AdamW8bitFast"):
        settings(parser, "--optimizer_type", "AdamWBnb", "--adam_te_preset", name)
    trainer = SdxlNetworkTrainer()
    trainer.maruo_config = current
    metadata = {}
    trainer.update_metadata(metadata, None)
    assert metadata["ss_adam_te_preset"] == name
    assert "ss_adam_unet_state_fp32" not in metadata and "ss_image_shuffle_seed" not in metadata


def test_balanced_and_explicit_kv_precision_or_zero_shuffle_seed_are_independent(parser):
    flags = ["--optimizer_type", "AdamW8bitFast", "--adam_te_preset", "balanced_te2"]
    current = settings(parser, *flags, "--image_shuffle_seed", "0", "--adam_unet_state_fp32", "kv_up",
                       "--no-adam_update_bound_log", "--no-opportunity_log")
    assert config.adam_balance_scopes(current.values) == ("te2",)
    assert not current.observation_features
    config.require_wired_features(current)
    trainer = SdxlNetworkTrainer()
    trainer.maruo_config = current
    metadata = {}
    trainer.update_metadata(metadata, None)
    assert metadata["ss_adam_te_preset"] == "balanced_te2"
    assert metadata["ss_adam_unet_state_fp32"] == "kv_up" and metadata["ss_image_shuffle_seed"] == "0"
    for incompatible in ("--network_train_unet_only", "--full_fp16", "--full_bf16"):
        with pytest.raises(ValueError):
            settings(parser, *flags, incompatible)


def test_variance_support_is_opt_in_and_requires_the_te_bound(parser):
    common = ["--optimizer_type", "AdamW8bitFast", "--adam_update_bound", "te"]
    option = ["--adam_variance_support", "te1"]
    base = settings(parser, *common)
    assert base.values["adam_variance_support"] == "off"
    assert base.training_features == settings(parser, *common, "--adam_variance_support", "off").training_features
    cfg = settings(parser, *common, *option)
    config.require_wired_features(cfg)
    assert cfg.training_features == base.training_features | {"adam_variance_support"}
    assert not cfg.observation_features
    for resolved, expected in ((base, None), (cfg, "te1")):
        trainer = SdxlNetworkTrainer()
        trainer.maruo_config = resolved
        metadata = {}
        trainer.update_metadata(metadata, None)
        assert metadata.get("ss_adam_variance_support") == expected
    with pytest.raises(ValueError, match="requires --adam_update_bound te"):
        settings(parser, *option, "--adam_update_bound_log")
    with pytest.raises(ValueError, match="AdamW8bitFast"):
        settings(parser, "--optimizer_type", "AdamW8bit", "--adam_update_bound", "te", *option)
    with pytest.raises(ValueError, match="resume"):
        settings(parser, *common, *option, "--resume", "checkpoint")


def config_file(tmp_path, contents):
    path = tmp_path / "training.toml"
    path.write_text(toml.dumps(contents), encoding="utf-8")
    return str(path)


def test_te1_share_limit_cli_and_toml(parser, tmp_path):
    common = ["--optimizer_type", "AdamW8bitFast", "--adam_update_bound", "te"]
    option = "--adam_te1_share_limit"
    base = settings(parser, *common)
    assert base.values["adam_te1_share_limit"] is None
    with pytest.raises(ValueError, match="requires --adam_update_bound"):
        settings(parser, option, "0.99")
    for invalid in ("-0.1", "0", "1", "1.2", "nan", "inf"):
        with pytest.raises(ValueError, match="adam_te1_share_limit"):
            settings(parser, *common, option, invalid)
    cfg = settings(parser, *common, option, "0.99")
    config.require_wired_features(cfg)
    assert cfg.training_features == base.training_features | {"adam_te1_share_limit"}
    path = config_file(tmp_path, {"training": {"adam_te1_share_limit": 0.99}})
    assert settings(parser, *common, "--config_file", path).values == cfg.values
    trainer = SdxlNetworkTrainer()
    trainer.maruo_config = cfg
    metadata = {}
    trainer.update_metadata(metadata, None)
    assert metadata["ss_adam_te1_share_limit"] == "0.99"


@pytest.mark.parametrize("scope", ["te", "te1", "te2"])
def test_encoder_support_and_independent_share_settings(parser, tmp_path, scope):
    flags = ["--optimizer_type", "AdamW8bitFast", "--adam_update_bound", "te"]
    values = {"adam_variance_support": scope, "adam_te1_share_limit": .95, "adam_te2_share_limit": .90}
    cfg = settings(parser, *flags, "--config_file", config_file(tmp_path, {"training": values}))
    cmd = [item for key, value in values.items() for item in ("--" + key, str(value))]
    assert settings(parser, *flags, *cmd).values == cfg.values
    config.require_wired_features(cfg)
    assert set(values) <= cfg.training_features
    trainer = SdxlNetworkTrainer()
    trainer.maruo_config = cfg
    metadata = {}
    trainer.update_metadata(metadata, None)
    for key, value in values.items():
        assert metadata["ss_" + key] == str(value)


def test_te2_share_default_off_and_validation(parser):
    flags = ["--optimizer_type", "AdamW8bitFast", "--adam_update_bound", "te"]
    cli = "--adam_te2_share_limit"
    assert settings(parser, *flags).values["adam_te2_share_limit"] is None
    for value in ("-1", "0", "1", "nan", "inf"):
        with pytest.raises(ValueError, match="adam_te2_share_limit"):
            settings(parser, *flags, cli, value)
    for option in ([cli, ".95"], ["--adam_variance_support", "te2"], ["--adam_variance_support", "te"]):
        with pytest.raises(ValueError, match="requires --adam_update_bound"):
            settings(parser, *option)
    cfg = settings(parser, *flags, cli, ".93")
    assert cfg.training_features - settings(parser, *flags).training_features == {"adam_te2_share_limit"}
    assert cfg.values["adam_te1_share_limit"] is None


def test_output_root_preserved_without_creating_run(parser, tmp_path):
    output = tmp_path / "lora_output"
    args = parse_training_args(parser, ["--network_module", "networks.lora", "--output_dir", str(output)])
    resolved = config.resolve_training_config(args)
    assert resolved.output_dir == args.output_dir == str(output)
    assert not output.exists()


def test_all_off_passthrough(parser):
    before = random.getstate()
    args = parse_training_args(parser, ["--network_module", "networks.lora"])
    current = config.resolve_training_config(args)
    assert current.requested == {} and not current.changes_training and not current.observation_features
    assert current.text_encoder_lrs is None and current.bits_schedule == ()
    with mock.patch("train_network.NetworkTrainer.train", return_value=17) as upstream:
        trainer = SdxlNetworkTrainer()
        assert trainer.train(args) == 17
        upstream.assert_called_once_with(args)
    assert random.getstate() == before
    assert not hasattr(args, "dq_delta_mode")


@pytest.mark.parametrize("mode,granularity", [(False, False), (True, False), (False, True), (True, True)])
def test_split_dq_settings(parser, tmp_path, mode, granularity):
    cli = ["--dq_delta_bits", "8"]
    if mode:
        cli.extend(["--dq_delta_mode", "stoch"])
    path = config_file(tmp_path, {"training": {"dq_delta_granularity": "channel"}} if granularity else {})
    current = settings(parser, *cli, "--config_file", path)
    assert current.values["dq_delta_mode"] == "stoch" and current.values["dq_delta_granularity"] == "channel"
    assert ("dq_delta_mode" in current.requested) == mode
    assert ("dq_delta_granularity" in current.requested) == granularity
    assert current.training_features == {"dq"}


@pytest.mark.parametrize("source", ["cli", "toml"])
@pytest.mark.parametrize("dq_mode", ["disabled", "fixed", "automatic"])
def test_dq_configurations(parser, tmp_path, dq_mode, source):
    values = dict(optimizer_type="AdamW8bitFast", text_encoder_lr=0.0002, text_encoder_lr1=0.0003, text_encoder_lr2=0.0002,
                  te_mlp_fc_only=True, downscale_freq_shift=True, grad_norm_mode="stable_no_threshoff",
                  avg_cp=True, avg_cp_mode="promote", avg_mode="ema", avg_reset_stats=False, fp16_safe_norms_mode="strict",
                  avg_save_final_raw=True, rank_log=True, rank_log_mode="per_module", lr_warmup_steps=0.05)
    if dq_mode != "disabled":
        values.update(dq_delta_bits=8, dq_delta_scope="both", dq_delta_log=True, dq_delta_begin_after_lr_warmup=True,
                      dq_delta_use_triton=True, dq_delta_triton_stats=True, dq_delta_mode="stoch", dq_delta_granularity="channel")
    if dq_mode == "fixed":
        values.update(dq_delta_range_mul=2.7, dq_delta_range_mul_attn2=3.75, dq_delta_range_mul_te=3.75)
    if dq_mode == "automatic":
        values.update(dq_delta_range_mul=3.0, dq_delta_auto_range_mul=True, dq_delta_auto_preset="clip_rate_high",
                      dq_delta_auto_init_range_mul_from_band=True, dq_delta_auto_use_raw=True)
    if source == "cli":
        argv = []
        for key, value in values.items():
            if value is False:
                argv.append("--no-" + key)
            elif value is True:
                argv.append("--" + key)
            else:
                argv.extend(["--" + key, str(value)])
    else:
        argv = ["--config_file", config_file(tmp_path, {"train": values})]
    resolved = settings(parser, *argv)
    assert resolved.text_encoder_lrs == (0.0003, 0.0002)
    assert resolved.values["avg_reset_stats"] is False and "avg_reset_stats" in resolved.requested
    assert resolved.requested["avg_cp_mode"] == "promote" and "optimizer_fast" in resolved.training_features
    assert ("dq" in resolved.training_features) == (dq_mode != "disabled")
    if dq_mode == "fixed":
        assert resolved.values["dq_delta_range_mul_attn2"] == resolved.values["dq_delta_range_mul_te"] == 3.75
    if dq_mode == "automatic":
        assert resolved.requested["dq_delta_range_mul"] == 3.0
        assert (resolved.values["dq_delta_scope"], resolved.values["dq_delta_log_scope"], resolved.values["dq_delta_auto_scope"]) == (
            "both", "both", "unet"
        )


def test_cli_zero_and_false_override_toml(parser, tmp_path):
    path = config_file(tmp_path, {"text_encoder_lr2": 0.0002, "train": {"avg_reset_stats": True}})
    current = settings(parser, "--config_file", path, "--text_encoder_lr2", "0", "--no-avg_reset_stats")
    assert current.requested == {"text_encoder_lr2": 0.0, "avg_reset_stats": False}
    assert current.text_encoder_lrs[1] == 0


def test_noise_order_requires_dq_and_accepts_cli_or_toml(parser, tmp_path):
    flag = "--noise_before_text_encoder"
    with pytest.raises(ValueError, match="noise_before_text_encoder requires"):
        settings(parser, flag)
    with pytest.raises(ValueError, match="networks.lora"):
        parse_training_args(parser, ["--network_module", "other", flag])
    path = config_file(tmp_path, {"train": {"noise_before_text_encoder": True, "dq_delta_bits_sched": "0:8,0.5:6"}})
    for cfg in (settings(parser, "--dq_delta_bits", "8", flag), settings(parser, "--config_file", path)):
        config.require_wired_features(cfg)
        assert cfg.requested["noise_before_text_encoder"] is True
        assert cfg.training_features == {"dq", "noise_before_text_encoder"}
    disabled = config_file(tmp_path, {"train": {"noise_before_text_encoder": False}})
    assert not settings(parser, "--config_file", disabled).changes_training


@pytest.mark.parametrize("key", sorted(config.RETIRED))
def test_retired_rejected_from_cli_and_file(parser, tmp_path, key):
    flag = "--te-lr-after" if key == "te_lr_after" else "--" + key
    with pytest.raises(ValueError, match=key.replace("_", "[-_]")):
        settings(parser, flag)
    for record in ({key: False}, {"train": {key: False}}):
        path = config_file(tmp_path, record)
        with pytest.raises(ValueError, match=key):
            settings(parser, "--config_file", path, "--rank_log_mode", "per_module")


def test_retired_negative_alias(parser):
    with pytest.raises(ValueError, match="avg_promote_pick|avg_shadow_log_jsonl"):
        settings(parser, "--no-avg_shadow_log_jsonl")


@pytest.mark.parametrize("kwargs,key", [
    ({"dq_delta_bits": 1}, "dq_delta_bits"), ({"dq_delta_bits_sched": "0.0:8,0.5:1"}, "0.5:1"),
    ({"dq_delta_bits_sched": "1:nan"}, "1:nan"), ({"dq_delta_bits": True}, "dq_delta_bits"),
    ({"dq_delta_mode": "det"}, "dq_delta_mode"), ({"dq_delta_granularity": "tensor"}, "dq_delta_granularity"),
    ({"dq_delta_stat": "absmax"}, "dq_delta_stat"), ({"dq_delta_log_mode": "per_module"}, "dq_delta_log_mode"),
    ({"dq_delta_log_detail": "full"}, "dq_delta_log_detail"), ({"avg_cp_mode": "shadow"}, "avg_cp_mode"),
    ({"avg_mode": "metric"}, "avg_mode"), ({"rank_log_mode": "summary"}, "rank_log_mode"),
    ({"fp16_safe_norms_mode": "native_accum"}, "fp16_safe_norms_mode"), ({"rank_log": "true"}, "rank_log"),
    ({"dq_delta_bits": 8, "dq_delta_range_mul_attn2": 3.75, "dq_delta_auto_range_mul": True}, "range_mul_attn2"),
    ({"dq_delta_begin": float("nan")}, "dq_delta_begin"), ({"avg_window": 0}, "avg_window")])
def test_invalid_toml_never_loads_model(parser, tmp_path, kwargs, key):
    path = config_file(tmp_path, {"train": kwargs})
    with pytest.raises(ValueError, match=key):
        settings(parser, "--config_file", path)


@pytest.mark.parametrize("source", ["cli", "toml"])
@pytest.mark.parametrize("warmup", [None, 0, -1, float("nan")])
def test_warmup_relative_dq_requires_positive_warmup(parser, tmp_path, source, warmup):
    if source == "cli":
        args = ["--dq_delta_bits", "8", "--dq_delta_begin_after_lr_warmup"]
        if warmup is not None:
            args.extend(["--lr_warmup_steps", str(warmup)])
    else:
        options = {"dq_delta_bits": 8, "dq_delta_begin_after_lr_warmup": True}
        if warmup is not None:
            options["lr_warmup_steps"] = warmup
        args = ["--config_file", config_file(tmp_path, {"train": options})]
    with pytest.raises(ValueError, match="dq_delta_begin_after_lr_warmup.*lr_warmup_steps > 0"):
        settings(parser, *args)


def test_scheduler_and_scope(parser):
    current = settings(parser, "--dq_delta_bits_sched", "0.7:6,0.5:4,", "--dq_delta_scope", "te",
                       "--dq_delta_auto_range_mul", "--dq_delta_begin", "0.7", "--dq_delta_begin_after_lr_warmup",
                       "--lr_warmup_steps", "2")
    assert current.bits_schedule == ((0.5, 4), (0.7, 6)) and current.values["dq_delta_bits"] is None
    assert current.values["dq_delta_auto_preset"] == "default"
    assert current.values["dq_delta_log_scope"] == current.values["dq_delta_auto_scope"] == "te"


def test_te_lrs(parser, tmp_path):
    assert settings(parser, "--text_encoder_lr", "0.0003", "0.0002").text_encoder_lrs is None
    assert settings(parser, "--te_mlp_fc_only", "--text_encoder_lr", "0.0003", "0.0002").text_encoder_lrs == (0.0003, 0.0002)
    assert settings(parser, "--te_mlp_fc_only", "--text_encoder_lr", "--learning_rate", "0.00035").text_encoder_lrs == (0.00035,) * 2
    assert settings(parser, "--text_encoder_lr1", "0.0003", "--text_encoder_lr", "0").text_encoder_lrs == (0.0003, 0)
    with pytest.raises(ValueError, match="text_encoder_lr2"):
        settings(parser, "--text_encoder_lr", "0.0003", "0.0002", "--text_encoder_lr2", "0.0001")
    with pytest.raises(ValueError, match="at most 2"):
        settings(parser, "--te_mlp_fc_only", "--text_encoder_lr", "0.1", "0.2", "0.3")


def test_inactive_defaults_and_observations(parser):
    first = settings(parser, "--avg_cp", "--use_8bit_adam", "--grad_norm_mode", "stable")
    assert first.values["avg_cp_mode"] == "live" and first.values["avg_reset_stats"] is True
    current = settings(parser, "--rank_log_mode", "per_module", "--fp16_safe_norms_mode", "off")
    assert not current.changes_training and not current.observation_features
    observed = settings(parser, "--rank_log", "--group_loss_log", "--resume", "existing-state")
    assert observed.observation_features == {"rank_log", "group_loss_log"}
    assert observed.values["rank_log_mode"] == "per_module" and not observed.changes_training


@pytest.mark.parametrize("option,value", [("resume", "state"), ("initial_epoch", "2"), ("initial_step", "3"),
                                          ("gradient_accumulation_steps", "2")])
def test_custom_start_guard(parser, option, value):
    with pytest.raises(ValueError, match=option):
        settings(parser, "--te_mlp_fc_only", "--" + option, value)
    assert not settings(parser, "--" + option, value).changes_training
    assert settings(parser, "--te_mlp_fc_only", "--initial_step", "0", "--initial_epoch", "3").changes_training


def test_foreign_network_keeps_its_toml(parser, tmp_path):
    path = config_file(tmp_path, {"network_module": "thirdparty.network", "extra": {"rank_log_every": 13, "plugin_local_key": 6}})
    args = parse_training_args(parser, ["--config_file", path])
    assert args.rank_log_every == 13 and args.plugin_local_key == 6
    assert config.resolve_training_config(args) is None
    with pytest.raises(ValueError, match="networks.lora"):
        parse_training_args(parser, ["--config_file", path, "--dq_delta_bits", "8"])


def test_unwired_features_block_standard_entry(parser):
    args = parse_training_args(parser, ["--network_module", "networks.lora", "--rank_log"])
    with mock.patch.object(config, "WIRED_FEATURES", frozenset()), mock.patch("train_network.NetworkTrainer.train") as upstream:
        with pytest.raises(ValueError, match="rank_log"):
            SdxlNetworkTrainer().train(args)
        upstream.assert_not_called()


@pytest.mark.parametrize("source", ["cli", "toml"])
def test_deepspeed_all_off_allowed_custom_update_rejected(parser, tmp_path, source):
    def resolve(enabled):
        values = {"network_module": "networks.lora", "deepspeed": True}
        if enabled:
            values["grad_norm_mode"] = "gamble"
        argv = ["--network_module", "networks.lora", "--deepspeed"]
        if enabled:
            argv += ["--grad_norm_mode", "gamble"]
        if source == "toml":
            argv = ["--config_file", config_file(tmp_path, values)]
        return config.resolve_training_config(parse_training_args(parser, argv))
    assert not resolve(False).changes_training
    with pytest.raises(ValueError, match="deepspeed"):
        resolve(True)


@pytest.mark.parametrize("source", ["cli", "toml", "mixed"])
def test_foreign_module_rejects_explicit_custom_settings(parser, tmp_path, source):
    values = {"network_module": "networks.oft", "dq_delta_bits": 8}
    if source == "cli":
        argv = ["--network_module", "networks.oft", "--dq_delta_bits", "8"]
    else:
        if source == "mixed":
            del values["network_module"]
        argv = ["--config_file", config_file(tmp_path, values)]
        if source == "mixed":
            argv.extend(["--network_module", "networks.oft"])
    with pytest.raises(ValueError, match="dq_delta_bits"):
        parse_training_args(parser, argv)

@pytest.mark.parametrize("source", ["cli", "toml"])
def test_adam_bound_cli_and_metadata(parser, tmp_path, source):
    args = dict(optimizer_type="AdamW8bitFast", adam_update_bound="te", adam_update_bound_log=True,
                opportunity_log=True, downscale_freq_shift=True)
    if source == "toml":
        argv = ["--config_file", config_file(tmp_path, args)]
    else:
        argv = ["--optimizer_type", "AdamW8bitFast", "--adam_update_bound", "te",
                "--adam_update_bound_log", "--opportunity_log", "--downscale_freq_shift"]
    resolved = settings(parser, *argv)
    assert resolved.training_features == {"optimizer_fast", "adam_update_bound", "downscale_freq_shift"}
    assert resolved.observation_features == {"adam_update_bound_log", "opportunity_log"}
    trainer = SdxlNetworkTrainer()
    trainer.maruo_config = resolved
    metadata = {}
    trainer.update_metadata(metadata, None)
    assert metadata["ss_adam_update_bound"] == "te"


def test_adam_bound_restrictions(parser):
    fast = ["--optimizer_type", "AdamW8bitFast"]
    assert settings(parser).values["adam_update_bound"] == "off"
    observation = settings(parser, *fast, "--adam_update_bound_log")
    assert observation.observation_features == {"adam_update_bound_log"}
    assert "adam_update_bound" not in observation.training_features
    for opt in ("AdamWBnb", "AdamW8bit", "AdamW"):
        with pytest.raises(ValueError, match="AdamW8bitFast"):
            settings(parser, "--optimizer_type", opt, "--adam_update_bound", "te")
    for invalid in (["--network_train_unet_only"], ["--full_fp16"], ["--resume", "checkpoint"]):
        with pytest.raises(ValueError):
            settings(parser, *fast, "--adam_update_bound_log", *invalid)
