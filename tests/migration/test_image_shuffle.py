"""Image order must only depend on the training data, image seed and epoch."""
import argparse
from collections import Counter
from multiprocessing import Value
import random

from PIL import Image
import pytest
import torch

from library import config_util
from library.dataset import ImageShuffle, ImageShuffleSampler, collator_class


class _Tokens:
    def tokenize(self, caption):
        return [torch.tensor([[1, 2]])]


def _blueprint(root, batch_size=1):
    sanitizer = config_util.ConfigSanitizer(True, True, True, True, support_subset_group=True)
    settings = {
        "general": {"resolution": 64, "batch_size": batch_size},
        "datasets": [{"subsets": [{"image_dir": str(root), "class_tokens": "sample", "num_repeats": 3}]}],
    }
    return config_util.BlueprintGenerator(sanitizer).generate(settings, argparse.Namespace()).dataset_group


@pytest.fixture
def images(tmp_path):
    for name in ("c", "z", "a", "y", "b", "m"):
        Image.new("RGB", (64, 64)).save(tmp_path / f"{name}.png")
    return tmp_path


def test_independent_sampler_preserves_global_rng_and_repeats():
    shuffle = ImageShuffle(0, Value("i", 1))
    sampler = ImageShuffleSampler(101, shuffle)
    py_state, cpu_state = random.getstate(), torch.get_rng_state()
    first = list(sampler)
    assert sorted(first) == list(range(101))
    assert first == list(sampler)
    shuffle.epoch.value = 2
    assert list(sampler) != first
    assert list(sampler) != list(ImageShuffleSampler(101, ImageShuffle(1, Value("i", 1))))
    assert random.getstate() == py_state and torch.equal(torch.get_rng_state(), cpu_state)


def test_versioned_order_is_stable_across_epochs():
    # This exact permutation is part of the reproducibility contract for saved seeds.
    shuffle = ImageShuffle(39, Value("i", 1))
    sampler = ImageShuffleSampler(11, shuffle)
    assert list(sampler) == [0, 9, 7, 2, 10, 6, 8, 3, 1, 4, 5]
    shuffle.epoch.value = 2
    assert list(sampler) == [2, 3, 6, 5, 7, 1, 4, 0, 9, 8, 10]


def _present(images, seed, training_seed, extra_draws):
    shuffle = ImageShuffle(seed, Value("i", 0))
    group, _ = config_util.generate_dataset_group_by_blueprint(_blueprint(images), image_shuffle=shuffle)
    dataset, = group.datasets
    assert dataset.seed == seed and len(group) == 18
    dataset.tokenize_strategy = _Tokens()
    dataset.record_opportunity = True
    loader = torch.utils.data.DataLoader(
        group, sampler=ImageShuffleSampler(len(group), shuffle), batch_size=1,
        generator=torch.Generator().manual_seed(training_seed),
        collate_fn=collator_class(shuffle.epoch, Value("i", 0), group),
    )
    epochs = []
    for epoch in (1, 2, 3):
        shuffle.epoch.value = epoch
        if extra_draws:
            random.random()
            torch.rand(11)
            iter(loader)
        batches = list(loader)
        assert [b["opportunity_position"][1] for b in batches] == [epoch] * len(group)
        keys = [b["image_keys"][0] for b in batches]
        assert Counter(keys) == Counter({k: 3 for k in dataset.image_data})
        epochs.append(keys)
    return epochs


def test_first_sample_uses_new_epoch_and_logging_does_not_change_order(images):
    py_state = random.getstate()
    try:
        with torch.random.fork_rng(devices=[]):
            order = _present(images, 39, 39, False)
            assert order[0] != order[1] != order[2]
            assert order == _present(images, 39, 7, True)
            assert order != _present(images, 40, 39, False)
    finally:
        random.setstate(py_state)


def test_legacy_dataset_still_shuffles_buckets(images, monkeypatch):
    calls = []
    monkeypatch.setattr(random, "randint", lambda *args: 117)
    monkeypatch.setattr(random, "shuffle", lambda indices: calls.append(len(indices)))
    state = random.getstate()
    try:
        group, _ = config_util.generate_dataset_group_by_blueprint(_blueprint(images))
        assert group.datasets[0].seed == 117
        assert calls == [18, 18]
        group.set_current_epoch(1)
        assert calls == [18, 18, 18, 18]
    finally:
        random.setstate(state)


def test_fixed_buckets_require_one_image_per_index(images):
    with pytest.raises(ValueError, match="batch_size=1"):
        config_util.generate_dataset_group_by_blueprint(
            _blueprint(images, batch_size=2), image_shuffle=ImageShuffle(39, Value("i", 0))
        )
