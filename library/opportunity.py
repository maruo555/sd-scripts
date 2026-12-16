"""Read-only observations at the training batch and Accelerate optimizer boundaries."""

import hashlib
import json
from numbers import Integral

from library.lora_rank_stats import component_group_indices, component_rates


def image_id(key):
    # Stable for a dataset key across runs, including identical basenames in different directories.
    return "I" + hashlib.sha256(str(key).encode("utf-8")).hexdigest()[:16]


class OpportunityObserver:
    """One row per completed attempt. Never infer an update from global_step or from a loss."""

    def __init__(self, dataset_group, network, optimizer):
        self.optimizer = optimizer
        self.group_indices = component_group_indices(network, optimizer)
        self.datasets = [getattr(d, "dreambooth_dataset_delegate", d) for d in dataset_group.datasets]
        self.images = []
        manifest = hashlib.sha256()
        for index, dataset in enumerate(self.datasets):
            if dataset.batch_size != 1:
                raise ValueError(f"--opportunity_log requires batch size 1, dataset {index} uses {dataset.batch_size}")
            entries = {}
            for number, key in enumerate(sorted(dataset.image_data, key=str), 1):
                info = dataset.image_data[key]
                size = getattr(info, "bucket_reso", None)
                entries[key] = dict(image_id=image_id(key), image_index=number, num_repeats=info.num_repeats,
                                    bucket_reso=f"{size[0]}x{size[1]}" if size is not None else None)
                subset = getattr(dataset, "image_to_subset", {}).get(key)
                registration = [index, dataset.get_subset_index(subset) if subset is not None else None,
                                entries[key], getattr(info, "is_reg", None), getattr(info, "caption", None)]
                manifest.update(json.dumps(registration, sort_keys=True, ensure_ascii=False).encode("utf-8"))
            self.images.append(entries)
        self.manifest_sha256 = manifest.hexdigest()
        self.calls = 0
        self.unknown = 0
        self.pending = None

    @property
    def settings(self):
        return dict(dataset_seeds=[d.seed for d in self.datasets], image_id_method="sha256-utf8-image-key-16",
                    registration_sha256=self.manifest_sha256,
                    component_groups=self.group_indices, flush_rows=100)

    def begin(self, batch):
        if self.pending is not None:
            raise RuntimeError("--opportunity_log requires one sync step per training batch")
        keys, indices = batch.get("image_keys"), batch.get("subset_indices")
        if not keys or len(keys) != 1 or not indices or len(indices) != 1:
            raise ValueError("--opportunity_log requires one image key and one subset per training batch")
        dataset, subset = indices[0]
        if not (isinstance(dataset, Integral) and 0 <= dataset < len(self.images) and isinstance(subset, Integral)):
            raise ValueError("--opportunity_log needs dataset and subset indices")
        item = self.images[dataset].get(keys[0])
        if item is None:
            raise ValueError("--opportunity_log encountered an unregistered training image")
        sample, worker_epoch = batch.get("opportunity_position", (None, None))
        self.pending = dict(item, dataset_index=int(dataset), subset_index=int(subset),
                            sample_index=sample, worker_epoch=worker_epoch)

    def before_step(self, timestep, batch_index):
        if self.pending is None or timestep is None or timestep.numel() != 1:
            raise ValueError("--opportunity_log requires a single training timestep")
        # Scheduler.step may change the param groups even before the next observation.
        rates = [float(group["lr"]) for group in self.optimizer.param_groups]
        applied = int(timestep.item())
        # Keep the on-disk schema compatible with logs that distinguish multiple sampling stages.
        self.pending.update(batch_index=batch_index, timestep=applied, lr_nonzero=any(rates),
                            sampled_timestep=applied, biased_timestep=applied,
                            **component_rates(self.group_indices, rates))

    def finish(self, epoch, step, guardian_skipped):
        # The overflow flag belongs to the last optimizer attempt. Guardian can bypass it entirely.
        overflow = getattr(self.optimizer, "step_was_skipped", None)
        if guardian_skipped:
            outcome = "guardian_skip"
        elif overflow is True:
            outcome = "amp_skip"
        elif overflow is False:
            outcome = "optimizer_step"
            self.calls += 1
        else:
            outcome = "unknown"
            self.unknown += 1
        row, self.pending = self.pending, None
        return dict(row, epoch=epoch, attempt_step=step, outcome=outcome,
                    optimizer_calls_after=None if self.unknown else self.calls)
