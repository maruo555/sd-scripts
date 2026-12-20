"""Opt-in SDXL LoRA observations and corrections for the legacy trainer."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


OPPORTUNITY_COLUMNS = (
    "epoch,batch_index,attempt_step,dataset_index,subset_index,sample_index,worker_epoch,image_index,"
    "image_id,num_repeats,bucket_reso,timestep,outcome,optimizer_calls_after,lr_nonzero,"
    "unet_lr_min,unet_lr_max,te1_lr_min,te1_lr_max,te2_lr_min,te2_lr_max,sampled_timestep,biased_timestep"
).split(",")
BOUND_COLUMNS = (
    "epoch,attempt_step,optimizer_calls_after,scope,mode,tensor_step,numel,limit,over_count,"
    "repeated_count,max_streak,max_same_direction,reached_8,reached_32,reached_128,"
    "prior_m_only_codes,max_ratio,correction_l2,original_l2,bounded_l2"
).split(",")
ADJUSTMENT_COLUMNS = (
    "epoch,attempt_step,optimizer_calls_after,scope,positive_numel,applied_same_direction,"
    "applied_l2,support_changed,support_continued,support_delta_l2,share_numel,share_min_step,"
    "share_eligible,share_limit,share_before,share_after,gradient_factor"
).split(",")
_OFF = dict(adam_update_bound="off", adam_variance_support="off", adam_te1_share_limit=None,
            adam_te2_share_limit=None, adam_update_bound_log=False, opportunity_log=False)
_STANDARD = dict(adam_update_bound="te", adam_variance_support="te", adam_te1_share_limit=.98,
                 adam_te2_share_limit=.93, adam_update_bound_log=True, opportunity_log=True)


def add_arguments(parser):
    group = parser.add_argument_group("SDXL LoRA training observations and corrections")
    group.add_argument("--adam_te_preset", choices=("off", "standard"), default="off",
                       help="TE update protection, share limits and both logs. Explicit options take precedence.")
    group.add_argument("--adam_unet_state_fp32", choices=("off", "kv_up"), default="off",
                       help="Keep FP32 AdamW8bitFast moments for U-Net cross-attention K/V LoRA up weights")
    # Resolve omitted values only after the TOML namespace and CLI have been combined.
    group.add_argument("--opportunity_log", action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS,
                       help="Record image, timestep and optimizer outcome per attempt")
    group.add_argument("--adam_update_bound", choices=("off", "te"), default=argparse.SUPPRESS,
                       help="Cap out-of-range AdamW8bitFast updates to text-encoder LoRA weights only")
    group.add_argument("--adam_variance_support", choices=("off", "te1", "te2", "te"), default=argparse.SUPPRESS,
                       help="Continue protection with a separate FP32 second moment (requires --adam_update_bound te)")
    for encoder in ("te1", "te2"):
        group.add_argument(f"--adam_{encoder}_share_limit", type=float, default=argparse.SUPPRESS,
                           help=f"{encoder.upper()} gradient share cap after 16 updates (fraction strictly between 0 and 1)")
    group.add_argument("--adam_update_bound_log", action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS,
                       help="Record pre-cap TE updates, variance support and gradient shares")
    group.add_argument("--report_after_training", action="store_true",
                       help="Report the saved weights, settings and available logs from this run only")


def _resolve(args):
    preset = getattr(args, "adam_te_preset", "off")
    if preset not in ("off", "standard"):
        raise ValueError("--adam_te_preset requires off or standard")
    defaults = _STANDARD if preset == "standard" else _OFF
    for key, value in defaults.items():
        if not hasattr(args, key):
            setattr(args, key, value)
    if getattr(args, "adam_unet_state_fp32", "off") not in ("off", "kv_up"):
        raise ValueError("--adam_unet_state_fp32 requires off or kv_up")
    if type(getattr(args, "report_after_training", False)) is not bool:
        raise ValueError("--report_after_training requires a boolean")
    if args.adam_variance_support not in ("off", "te1", "te2", "te"):
        raise ValueError("--adam_variance_support requires off, te1, te2 or te")
    if args.adam_variance_support != "off" and args.adam_update_bound != "te":
        raise ValueError("--adam_variance_support requires --adam_update_bound te")
    for key in ("adam_te1_share_limit", "adam_te2_share_limit"):
        value = getattr(args, key)
        if value is None:
            continue
        if type(value) not in (int, float) or not 0 < value < 1:
            raise ValueError(f"--{key} must be strictly between 0 and 1")
        if args.adam_update_bound != "te":
            raise ValueError(f"--{key} requires --adam_update_bound te")


def enabled(args):
    # argparse choices do not validate values supplied via a TOML namespace.
    if not any(hasattr(args, k) for k in (*_OFF, "adam_te_preset", "adam_unet_state_fp32", "report_after_training")):
        return False
    _resolve(args)
    for key in ("adam_update_bound_log", "opportunity_log"):
        if type(getattr(args, key, False)) is not bool:
            raise ValueError(f"--{key} requires a boolean")
    mode = getattr(args, "adam_update_bound", "off")
    if mode not in ("off", "te"):
        raise ValueError("--adam_update_bound requires off or te")
    return (mode == "te" or args.adam_update_bound_log or args.opportunity_log
            or getattr(args, "adam_unet_state_fp32", "off") == "kv_up")


def validate(args, group):
    _resolve(args)
    if args.network_module != "networks.lora" or getattr(args, "deepspeed", False):
        raise ValueError("SDXL step controls require networks.lora without DeepSpeed")
    if args.gradient_accumulation_steps != 1:
        raise ValueError("SDXL step controls require --gradient_accumulation_steps 1")
    if args.opportunity_log:
        if not getattr(group, "datasets", None) or any(d.batch_size != 1 for d in group.datasets):
            raise ValueError("--opportunity_log requires dataset batch size 1")
    if getattr(args, "adam_unet_state_fp32", "off") == "kv_up":
        if (args.optimizer_type or "").lower() != "adamw8bitfast" or getattr(args, "network_train_text_encoder_only", False):
            raise ValueError("--adam_unet_state_fp32 requires AdamW8bitFast and trainable U-Net LoRA")
        if args.resume:
            raise ValueError("--adam_unet_state_fp32 requires a fresh run without --resume")
    if args.adam_update_bound == "te" or args.adam_update_bound_log:
        if (args.optimizer_type or "").lower() != "adamw8bitfast":
            raise ValueError("TE update observations and bounds require AdamW8bitFast")
        cached_te = getattr(args, "cache_text_encoder_outputs", False) or getattr(args, "cache_text_encoder_outputs_to_disk", False)
        if args.network_train_unet_only or args.full_fp16 or args.full_bf16 or cached_te:
            raise ValueError("TE update observations and bounds require trainable fp32 text-encoder LoRA parameters")
        if args.resume or getattr(args, "initial_step", None) or getattr(args, "initial_epoch", None) not in (None, 1):
            raise ValueError("Adam update bound and its log require a fresh run with fixed betas")


def update_metadata(args, metadata):
    for key in ("adam_te_preset", "adam_update_bound", "adam_variance_support", "adam_te1_share_limit",
                "adam_te2_share_limit", "adam_unet_state_fp32"):
        value = getattr(args, key, None)
        if value not in ("off", None):
            metadata[f"ss_{key}"] = str(value)


def check_report_paths(output_dir, name):
    root = Path(output_dir) / "diagnostic_report"
    for ext in ("html", "json"):
        path = root / f"{name}_diagnostic.{ext}"
        if path.exists():
            raise FileExistsError(f"{path.name} already exists. Choose a new --output_name.")


class _Table:
    """Write a new run's header once and persist bounded batches of rows."""

    def __init__(self, path, columns):
        self.path, self.columns, self.rows = path, columns, []
        path.parent.mkdir(parents=True, exist_ok=True)
        # Avoid silently truncating a previous run when output names collide.
        with path.open("x", newline="", encoding="utf-8") as out:
            csv.DictWriter(out, fieldnames=columns).writeheader()

    def append(self, row):
        self.rows.append(row)
        if len(self.rows) >= 100:
            self.flush()

    def flush(self):
        if self.rows:
            with self.path.open("a", newline="", encoding="utf-8") as out:
                csv.DictWriter(out, fieldnames=self.columns).writerows(self.rows)
            self.rows.clear()


def _component_groups(network, optimizer):
    modules = {"unet": network.unet_loras}
    modules.update({f"te{i}": layers for i, layers in enumerate(network._text_encoder_loras_by_encoder, 1)})
    owners = {id(p): name for name, layers in modules.items() for layer in layers for p in layer.parameters()}
    groups = {"unet": [], "te1": [], "te2": []}
    for i, group in enumerate(optimizer.param_groups):
        for name in {owners.get(id(p)) for p in group["params"]}:
            if name in groups:
                groups[name].append(i)
    return groups


class StepControls:
    def __init__(self, args, accelerator, network, optimizer, dataset_group, output_name):
        _resolve(args)
        if accelerator.num_processes != 1 or accelerator.gradient_accumulation_steps != 1:
            raise ValueError("SDXL step controls require one training process and no gradient accumulation")
        if getattr(getattr(accelerator, "state", None), "deepspeed_plugin", None) is not None:
            raise ValueError("SDXL step controls do not support DeepSpeed")
        # Check all paths before opening any header in a shared output directory.
        root = Path(args.output_dir)
        opportunity_path = root / f"opportunity+{output_name}.csv"
        bound_path = root / f"adam_bound+{output_name}.csv"
        adjustment_path = root / f"adam_adjustment+{output_name}.csv"
        for requested, path in ((args.opportunity_log, opportunity_path), (args.adam_update_bound_log, bound_path),
                                (args.adam_update_bound_log, adjustment_path)):
            if requested and path.exists():
                raise FileExistsError(f"{path.name} already exists. Choose a new --output_name.")
        self.optimizer = optimizer
        self.settings = {}
        self.bound = self.bound_log = self.adjustment_log = self.opportunity = None
        self.calls = 0
        network = accelerator.unwrap_model(network)
        raw = getattr(optimizer, "optimizer", optimizer)
        if getattr(args, "adam_unet_state_fp32", "off") == "kv_up":
            from library.adam_unet_state import configure_kv_up

            self.settings["unet_kv_up"] = configure_kv_up(network, raw)
        if args.adam_update_bound != "off" or args.adam_update_bound_log:
            from library.adam_update_bound import AdamUpdateBound
            from library.adamw8bit_fast import AdamW8bitFast

            if type(raw) is not AdamW8bitFast:
                raise ValueError("Adam update bound requires AdamW8bitFast")
            self.bound = AdamUpdateBound.from_network(
                network, raw, apply=args.adam_update_bound == "te", log=args.adam_update_bound_log,
                support_te1=args.adam_variance_support in ("te1", "te"),
                support_te2=args.adam_variance_support in ("te2", "te"),
                share_limit=args.adam_te1_share_limit, share_limit_te2=args.adam_te2_share_limit,
            )
            raw.adam_update_bound = self.bound
            self.settings["adam_update_bound"] = args.adam_update_bound
            self.settings["adam_update_bound_log"] = args.adam_update_bound_log
            self.settings["adam_variance_support"] = args.adam_variance_support
            self.settings["adam_te1_share_limit"] = args.adam_te1_share_limit
            self.settings["adam_te2_share_limit"] = args.adam_te2_share_limit
            self.settings["te_tensors"] = self.bound.coverage
        if args.opportunity_log:
            self._register_images(dataset_group)
            self.groups = _component_groups(network, optimizer)
            self.settings["component_groups"] = self.groups
            self.opportunity = _Table(opportunity_path, OPPORTUNITY_COLUMNS)
        if args.adam_update_bound_log:
            self.bound_log = _Table(bound_path, BOUND_COLUMNS)
            self.adjustment_log = _Table(adjustment_path, ADJUSTMENT_COLUMNS)

    def _register_images(self, group):
        # The old loader exposes a global subset number, not the (dataset, subset) pair.
        self.subsets, self.images = {}, {}
        seeds = []
        manifest = hashlib.sha256()
        for di, dataset in enumerate(group.datasets):
            dataset = getattr(dataset, "dreambooth_dataset_delegate", dataset)
            for si, subset in enumerate(dataset.subsets):
                if subset.subset_index < 0 or subset.subset_index in self.subsets:
                    raise ValueError("Expected distinct registered subset numbers")
                self.subsets[subset.subset_index] = (di, si)
            dataset.record_opportunity = True
            seeds.append(dataset.seed)
            for number, key in enumerate(sorted(dataset.image_data, key=str), 1):
                info = dataset.image_data[key]
                size = getattr(info, "bucket_reso", None)
                entry = dict(image_id="I" + hashlib.sha256(str(key).encode("utf-8")).hexdigest()[:16],
                             image_index=number, num_repeats=info.num_repeats,
                             bucket_reso=f"{size[0]}x{size[1]}" if size is not None else None)
                self.images[di, key] = entry
                subset = dataset.image_to_subset[key]
                registration = [di, self.subsets[subset.subset_index][1], entry,
                                getattr(info, "is_reg", None), getattr(info, "caption", None)]
                manifest.update(json.dumps(registration, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        self.settings.update(dataset_seeds=seeds, registration_sha256=manifest.hexdigest(),
                             image_id_method="sha256-utf8-image-key-16")

    def observe(self, batch, timestep, batch_index):
        """Read the consumed sample and the rates before the scheduler changes them."""
        if self.opportunity is None:
            return
        keys, indices = batch.get("image_keys"), batch.get("subset_indices")
        if not keys or len(keys) != 1 or not indices or len(indices) != 1 or indices[0] not in self.subsets:
            raise ValueError("Expected a single registered image and subset")
        di, si = self.subsets[indices[0]]
        index, epoch = batch["opportunity_position"]
        item = self.images.get((di, keys[0]))
        if item is None:
            raise ValueError("--opportunity_log encountered an unregistered training image")
        self.row = dict(item, dataset_index=di, subset_index=si, sample_index=index, worker_epoch=epoch)
        applied = int(timestep)
        rates = [float(group["lr"]) for group in self.optimizer.param_groups]
        self.row.update(batch_index=batch_index, timestep=applied, sampled_timestep=applied, biased_timestep=applied,
                        lr_nonzero=str(any(rates)).lower())
        for name, indices in self.groups.items():
            values = [rates[i] for i in indices]
            self.row[name + "_lr_min"] = min(values, default=None)
            self.row[name + "_lr_max"] = max(values, default=None)

    def finish(self, epoch, step, guardian_skipped, amp_skipped):
        if self.bound_log is not None:
            for row in self.bound.take_rows(epoch, step):
                self.bound_log.append(row)
            for row in self.bound.take_adjustment_rows(epoch, step):
                self.adjustment_log.append(row)
        if self.opportunity is None:
            return
        # The AMP skip flag may still reflect the previous step if Guardian bypassed step().
        if guardian_skipped:
            outcome = "guardian_skip"
        elif amp_skipped:
            outcome = "amp_skip"
        else:
            outcome = "optimizer_step"
            self.calls += 1
        self.row.update(epoch=epoch, attempt_step=step, outcome=outcome, optimizer_calls_after=self.calls)
        self.opportunity.append(self.row)

    def close(self):
        self.flush()
        if self.bound is not None:
            self.bound.finish()

    def report_paths(self):
        """Only tables opened by this run belong in its automatic report."""
        return {name: table.path for name, table in (
            ("opportunity", self.opportunity),
            ("adam_bound", self.bound_log),
            ("adam_adjustment", self.adjustment_log),
        ) if table is not None}

    def flush(self):
        for table in (self.bound_log, self.adjustment_log, self.opportunity):
            if table is not None:
                table.flush()
