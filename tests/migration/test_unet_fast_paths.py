"""Public flags, failure boundaries and opt-in diagnostics, without a model or a GPU."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from library import maruo_training_config as config
from library import unet_cuda_graph as graphs
from library import unet_fast_paths as paths
from sdxl_train_network import SdxlNetworkTrainer, parse_training_args, setup_parser


GRAPH = ("--unet_cuda_graph", "--sdpa", "--mixed_precision", "fp16")
PACK = ("--adam_unet_pack", "--optimizer_type", "AdamW8bitFast")


@pytest.fixture(scope="module")
def parser():
    return setup_parser()


def parse(parser, *args):
    return parse_training_args(parser, ["--network_module", "networks.lora", "--network_dim", "4", *args])


def settings(parser, *args):
    return config.resolve_training_config(parse(parser, *args))


def test_off_keeps_original_settings_and_does_not_probe_cuda(parser, monkeypatch):
    from library.sdxl_lora_training import SdxlLoraTraining

    monkeypatch.setattr(paths, "_check_environment", Mock(side_effect=AssertionError))
    current = settings(parser)
    disabled = settings(parser, "--no-unet_cuda_graph", "--no-adam_unet_pack")
    assert current.values == disabled.values and not disabled.training_features
    for key in ("unet_cuda_graph", "unet_cuda_graph_max_buckets", "adam_unet_pack"):
        assert key not in current.values and key not in current.requested
    session = SdxlLoraTraining(parse(parser), current)
    assert session.fast_paths is session.unet_graph is None


def test_independent_switches_and_toml(parser, tmp_path):
    assert settings(parser, *GRAPH).training_features == {"unet_cuda_graph"}
    assert settings(parser, *PACK).training_features == {"optimizer_fast", "adam_unet_pack"}
    both = settings(parser, *GRAPH, *PACK, "--unet_cuda_graph_max_buckets", "3")
    assert both.training_features == {"optimizer_fast", "adam_unet_pack", "unet_cuda_graph"}
    config.require_wired_features(both)
    assert both.values["unet_cuda_graph_max_buckets"] == 3
    path = tmp_path / "train.toml"
    path.write_text('[training]\nunet_cuda_graph=true\nadam_unet_pack=true\n', encoding="utf-8")
    assert settings(parser, "--config_file", str(path), *PACK, "--no-unet_cuda_graph").training_features == {
        "optimizer_fast", "adam_unet_pack"
    }


def test_adam_allows_auto_dq_checkpointing_and_fp32_kv(parser):
    cfg = settings(parser, *PACK, "--gradient_checkpointing", "--dq_delta_bits", "8", "--dq_delta_auto_range_mul",
                   "--adam_te_preset", "balanced_te2", "--adam_unet_state_fp32", "kv_up")
    assert {"dq_auto", "adam_unet_state_fp32", "adam_unet_pack"} <= cfg.training_features
    assert config.adam_balance_scopes(cfg.values) == ("te2",)


def test_checkpoint_without_rank4_fusion_keeps_legacy_options(parser):
    flags = ("--mixed_precision", "fp16", "--gradient_checkpointing", "--dq_delta_use_triton", "--dq_delta_bits", "8")
    # Without opt-in, existing jobs still go through their original validation.
    assert "adam_unet_pack" not in settings(parser, *flags).training_features
    assert "adam_unet_pack" in settings(parser, *PACK, *flags, "--no-dq_delta_triton_rank4").training_features


@pytest.mark.parametrize("flags,reason", [
    ((*PACK, "--mixed_precision", "fp16", "--gradient_checkpointing", "--dq_delta_use_triton",
      "--dq_delta_bits", "8"), "no-dq_delta_triton_rank4"),
    ((*PACK, "--mixed_precision", "fp16", "--gradient_checkpointing", "--dq_delta_use_triton",
      "--dq_delta_bits_sched", "0:4,0.5:8"), "no-dq_delta_triton_rank4"),
    ((*GRAPH, "--gradient_checkpointing"), "gradient_checkpointing"),
    ((*GRAPH, "--torch_compile"), "torch_compile"),
    ((*GRAPH, "--fp8_base_unet"), "fp8_base_unet"),
    ((*GRAPH, "--sample_every_n_epochs", "1"), "sample_every_n_epochs"),
    ((*GRAPH, "--network_dim", "8"), "network_dim"),
    ((*GRAPH, "--train_batch_size", "2"), "train_batch_size"),
    ((*GRAPH, "--network_args", "module_dropout=0.1"), "module_dropout"),
    ((*GRAPH, "--dq_delta_bits", "8"), "dq_delta_use_triton"),
    ((*GRAPH, "--dq_delta_bits", "8", "--dq_delta_auto_range_mul"), "auto_range_mul"),
    ((*GRAPH, "--dq_delta_bits_sched", "0:8,0.5:4"), "bits_sched"),
    ((*GRAPH, "--unet_cuda_graph_max_buckets", "0"), "max_buckets"),
    ((*GRAPH, "--unet_cuda_graph_max_buckets", "17"), "max_buckets"),
    (("--unet_cuda_graph_max_buckets", "1"), "max_buckets"),
    (("--unet_cuda_graph", "--mixed_precision", "fp16"), "sdpa"),
    (("--unet_cuda_graph", "--sdpa"), "mixed_precision"),
    (("--adam_unet_pack", "--optimizer_type", "AdamWBnb"), "AdamW8bitFast"),
    ((*PACK, "--optimizer_args", "is_paged=True"), "is_paged"),
    ((*PACK, "--optimizer_args", "betas=(0.9,0.99,0.999)"), "betas"),
    ((*PACK, "--network_train_text_encoder_only"), "network_train_text_encoder_only"),
    ((*PACK, "--network_args", "loraplus_lr_ratio=2"), "loraplus_lr_ratio"),
    ((*PACK, "--gradient_accumulation_steps", "2"), "gradient_accumulation_steps"),
    ((*PACK, "--full_fp16"), "full_fp16"),
    ((*PACK, "--unet_lr", "0"), "unet_lr"),
    ((*GRAPH, "--max_data_loader_n_workers", "0", "--persistent_data_loader_workers"), "max_data_loader_n_workers"),
])
def test_reject_before_model_loading(parser, monkeypatch, flags, reason):
    monkeypatch.setattr("train_network.NetworkTrainer.train", Mock(side_effect=AssertionError))
    monkeypatch.setattr(paths, "_check_environment", Mock(side_effect=AssertionError))
    with pytest.raises(ValueError, match=reason):
        SdxlNetworkTrainer().train(parse(parser, *flags))


def test_build_gate_only_checks_dependencies_of_selected_paths(parser, monkeypatch):
    from library import triton_quant

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: paths.CAPABILITY)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "test")
    monkeypatch.setattr(torch.cuda.memory, "get_allocator_backend", lambda: "native", raising=False)
    monkeypatch.setattr(torch.backends, "cuda", NS(matmul=NS(allow_fp16_accumulation=False)))
    monkeypatch.setattr(torch, "__version__", "other")
    with pytest.raises(ValueError, match="PyTorch"):
        paths.UnetFastPaths(settings(parser, *GRAPH).values)
    monkeypatch.setattr(torch, "__version__", paths.TORCH_VERSION)
    monkeypatch.setattr(triton_quant, "triton", NS(__version__="other"))
    assert "triton" not in paths.UnetFastPaths(settings(parser, *GRAPH).values).build
    with pytest.raises(ValueError, match="Triton"):
        paths.UnetFastPaths(settings(parser, *GRAPH, "--dq_delta_bits", "8", "--dq_delta_use_triton").values)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (0, 0))
    with pytest.raises(ValueError, match="capability"):
        paths.UnetFastPaths(settings(parser, *PACK).values)


def test_opt_in_log_separates_skips_from_individual_updates(parser, monkeypatch, tmp_path):
    import json

    monkeypatch.setattr(paths, "_check_environment", lambda args: {})
    controller = paths.UnetFastPaths(settings(parser, *PACK).values)
    controller.pack = NS(summary=lambda: dict(packed=7, individual=1))
    controller.steps = 10
    controller.guardian_skips = 1
    run = NS(directory=tmp_path, set_artifact=Mock())
    controller.publish(run, "running")
    controller.publish(run, "completed")
    result = json.loads((tmp_path / "unet_fast_paths.json").read_text(encoding="utf-8"))
    assert result["status"] == "completed" and result["unet_cuda_graph"] is None
    assert result["adam_unet_pack"] == dict(packed=7, individual=1, no_update=2)
    assert run.set_artifact.call_count == 2


def test_mixed_bucket_counts_include_repeats_and_orientation():
    def item(sizes, counts):
        return NS(bucket_manager=NS(resos=sizes, buckets=[range(n) for n in counts]))

    group = NS(datasets=[item([(640, 768), (768, 640), (512, 960)], [2, 3, 0]),
                         NS(dreambooth_dataset_delegate=item([(640, 768), (704, 1024)], [5, 1]))])
    assert graphs._bucket_counts(group).most_common() == [((640, 768), 7), ((768, 640), 3), ((704, 1024), 1)]


def test_tight_vram_prefers_frequent_shapes_even_if_largest_is_rare():
    from collections import Counter

    counts = Counter({(704, 1024): 2, (512, 960): 25, (576, 832): 21, (704, 704): 9})
    minimum = graphs._required_mib(704 * 1024, 0)
    assert not graphs._memory_plan(counts, 16, minimum - 1)
    assert graphs._memory_plan(counts, 16, minimum + 110) == {(512, 960), (576, 832)}
    assert graphs._memory_plan(counts, 2, minimum + 500) == {(512, 960), (576, 832)}
    assert graphs._memory_plan(counts, 16, minimum + 500) == set(counts)


def test_recording_leaves_restore_weights_and_fusion_on_failure(monkeypatch):
    from contextlib import nullcontext

    monkeypatch.setattr(torch.cuda, "stream", lambda s: nullcontext())
    layer = torch.nn.Linear(4, 64, bias=False)
    orig = layer.weight
    rank4 = object()
    module = NS(delta_quantizer=NS(rank4_forward=rank4))
    with pytest.raises(RuntimeError, match="test"):
        with graphs._recording_weights([layer], [orig], [module], None) as leaves:
            assert layer.weight is not orig and layer.weight is leaves[0] and layer.weight.data_ptr() == orig.data_ptr()
            assert module.delta_quantizer.rank4_forward is None
            raise RuntimeError("test")
    assert layer.weight is orig and module.delta_quantizer.rank4_forward is rank4


def test_low_memory_falls_back_but_failed_capture_is_fatal(monkeypatch):
    graph = graphs.UnetCudaGraph.__new__(graphs.UnetCudaGraph)
    graph.counts = graph.selected = {(640, 768)}
    graph.memory_candidates = graph.selected
    graph.memory_checks = {}
    graph.blocked, graph.buckets, graph.records = {}, {}, []
    graph.max_area, graph.high_area = 640 * 768, 0
    graph.previous = graph.dq = None
    graph._check_static = graph._verify_pool = Mock()
    graph._ordinary_reason = Mock(return_value=None)
    graph._eager = Mock(return_value="eager")
    args = [torch.zeros(1, 4, 96, 80)]
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (128 * 2**20, 16 * 2**30))
    bucket = Mock()
    monkeypatch.setattr(graphs, "_Bucket", lambda: bucket)
    assert graph(*args) == "eager"
    assert graph.blocked[(640, 768)] == "free_memory"
    bucket.record.assert_not_called()
    graph.blocked.clear()
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (10 * 2**30, 16 * 2**30))
    bucket.recording_started = False
    bucket.record.side_effect = torch.cuda.OutOfMemoryError("warmup")
    assert graph(*args) == "eager"
    assert graph.blocked[(640, 768)] == "prepare_oom"
    bucket.close.assert_called_once()
    graph.blocked.clear()
    bucket.close.reset_mock()
    bucket.recording_started = True
    bucket.record.side_effect = torch.cuda.OutOfMemoryError("record failed")
    with pytest.raises(RuntimeError, match="record failed"):
        graph(*args)
    bucket.close.assert_called_once()
    assert not graph.buckets and graph.failure == {"stage": "capture", "resolution": "640x768"}
    assert graph._eager.call_count == 2


def test_capture_aborts_even_if_a_triton_warning_was_already_issued(monkeypatch):
    from library import triton_quant

    monkeypatch.setattr(triton_quant, "_warned_messages", {"seen"})
    triton_quant._warn_once("seen", "ordinary")
    with pytest.raises(RuntimeError, match="Aborting recording"):
        with triton_quant.recording_quantization():
            triton_quant._warn_once("seen", "recording")
    triton_quant._warn_once("seen", "ordinary")


def test_retained_pool_allocation_and_interleaving_are_fatal(monkeypatch):
    graph = graphs.UnetCudaGraph.__new__(graphs.UnetCudaGraph)
    graph.live_blocks = {(1, 100)}
    graph._blocks = lambda: {(1, 100), (2, 100)}
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    with pytest.raises(RuntimeError, match="Retained eager"):
        graph._verify_pool()
    graph.previous = NS(pending=True)
    with pytest.raises(RuntimeError, match="requires backward"):
        graph()
