"""Single-device SDXL U-Net replay. See docs/maruo-unet-fast-paths.md before changing this.

Only one training forward/backward pair can use the pool at a time. TE, noise,
loss, GradScaler, Guardian, optimizer and epoch averaging all remain eager.
"""
from collections import Counter, defaultdict
from contextlib import contextmanager, ExitStack, nullcontext
import gc
import time

import torch


def _resolution(width, height):
    return f"{width}x{height}"


def _bucket_counts(dataset):
    # Count repeat-expanded buckets across *all* datasets, including a mixture
    # of bucketed and fixed-resolution sets. Never change the sampler or resize.
    counts = Counter()
    for item in dataset.datasets:
        manager = getattr(item, "dreambooth_dataset_delegate", item).bucket_manager
        for res, bucket in zip(manager.resos, manager.buckets):
            if bucket:
                counts[tuple(res)] += len(bucket)
    return counts


def _memory_plan(counts, limit, free_mib):
    # A private pool is shared by all sizes. Budget one full workspace for
    # the largest input (even if it runs eagerly), then persistent per-graph
    # buffers. Reserve slots for the busiest shapes, regardless of draw order.
    largest = max(w * h for w, h in counts)
    spare = free_mib - _required_mib(largest, 0)
    capacity = min(limit, max(0, 1 + spare // 100))
    return {size for size, _ in counts.most_common(capacity)}


def _required_mib(max_area, high_area):
    # Measured FP16 workspace and headroom, not an OOM recovery mechanism.
    return 1500 + 3950 * max(0, max_area - high_area) // (640 * 768)


def _layout(tensors):
    return tuple((t.shape, t.stride(), t.dtype, t.device, t.requires_grad) for t in tensors)


def _layer_state(m):
    return (m.training, m.multiplier, m.scale, m.dropout, m.rank_dropout, m.delta_quantizer)


def _capture_backward(graph, stream, pool, output, targets, grad_output):
    with torch.cuda.graph(graph, stream=stream, pool=pool):
        return torch.autograd.grad(output, targets, grad_output)


@contextmanager
def _recording_weights(layers, params, modules, stream):
    # A previous loss may still own AccumulateGrad nodes on the main stream.
    # Record with separate leaves at the SAME addresses. Real Parameters and
    # the optimizer retain their identities, even when recording fails.
    with torch.cuda.stream(stream):
        leaves = tuple(torch.nn.Parameter(p.detach()) for p in params)
    rank4 = []
    try:
        for layer, leaf in zip(layers, leaves):
            layer.weight = leaf
        # Match the unfused DQ path during warmup and capture. The ordinary
        # rank-4 path deliberately declines calls on a capturing CUDA stream.
        for m in modules:
            fn = getattr(m.delta_quantizer, "rank4_forward", None)
            if fn is not None:
                rank4.append((m.delta_quantizer, fn))
                m.delta_quantizer.rank4_forward = None
        yield leaves
    finally:
        for layer, param in zip(layers, params):
            layer.weight = param
        for quantizer, fn in rank4:
            quantizer.rank4_forward = fn


class _Replay(torch.autograd.Function):
    @staticmethod
    def forward(ctx, bucket, *live):
        ctx.bucket = bucket
        for dst, src in zip(bucket.inputs, live):
            dst.copy_(src)
        bucket.forward.replay()
        bucket.pending = True
        return bucket.output.detach()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        bucket = ctx.bucket
        if not bucket.pending:
            raise RuntimeError("U-Net CUDA Graph backward called more than once")
        bucket.grad_output.copy_(grad)
        bucket.backward.replay()
        bucket.pending = False
        return (None, *[g.detach() if g is not None else None for g in bucket.grads])


class _Bucket:
    def __init__(self):
        self.forward = torch.cuda.CUDAGraph()
        self.backward = torch.cuda.CUDAGraph()
        self.pending = False
        self.recording_started = False

    def record(self, owner, sample):
        self.layout = _layout(sample)
        self.inputs = tuple(t.detach().clone().requires_grad_(t.requires_grad) for t in sample)
        stream, pool = owner.stream, owner.pool.id

        def call():
            with torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
                return owner.unet(*self.inputs)

        cpu, cuda = torch.get_rng_state(), torch.cuda.get_rng_state()
        try:
            with _recording_weights(owner.layers, owner.params, owner.modules, stream) as leaves:
                targets = [v for v in (*self.inputs, *leaves) if v.requires_grad]
                # Each shape has already run eagerly. Warm the capture stream once.
                # Repeating this for every shape would require a second workspace.
                if not owner.buckets:
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        for _ in range(2):
                            y = call()
                            torch.autograd.grad(y, targets, torch.ones_like(y))
                            del y
                    torch.cuda.synchronize()
                    torch.cuda.set_rng_state(cuda)
                # Accelerate enters nested autocast. Never record a cached FP16
                # projection of a trainable weight as a constant.
                torch.clear_autocast_cache()
                self.recording_started = True
                with torch.cuda.graph(self.forward, stream=stream, pool=pool):
                    output = call()
                torch.clear_autocast_cache()
                self.grad_output = torch.ones_like(output)
                grads = iter(_capture_backward(self.backward, stream, pool, output, targets, self.grad_output))
                self.output = output.detach()
                self.grads = tuple(next(grads) if v.requires_grad else None for v in (*self.inputs, *leaves))
        finally:
            torch.clear_autocast_cache()
            cpu_changed = not torch.equal(cpu, torch.get_rng_state())
            if cpu_changed:
                torch.set_rng_state(cpu)
            torch.cuda.set_rng_state(cuda)
        if cpu_changed:
            raise RuntimeError("CPU RNG changed while recording U-Net CUDA Graph")

    def close(self):
        try:
            self.backward.reset()
        finally:
            self.forward.reset()


class UnetCudaGraph:
    def __init__(self, unet, modules, dq, dataset, limit):
        self.unet, self.modules, self.dq = unet, tuple(modules), dq
        self.layers = tuple(layer for m in modules for layer in (m.lora_down, m.lora_up))
        self.params = tuple(layer.weight for layer in self.layers)
        if (not self.params or len(set(map(id, self.params))) != len(self.params)
                or any(type(layer) is not torch.nn.Linear or layer.bias is not None for layer in self.layers)
                or any(m.lora_dim != 4 or m.module_dropout is not None for m in modules)
                or any(not p.is_leaf or not p.is_cuda or not p.requires_grad or p.dtype != torch.float32 or p._backward_hooks
                       for p in self.params)):
            raise ValueError("--unet_cuda_graph requires unmodified trainable rank-4 U-Net LoRA projections")
        self.pointers = tuple(p.data_ptr() for p in self.params)
        self.layer_state = tuple(_layer_state(m) for m in modules)
        self.mul = dq.common_mul if dq is not None else None
        self.counts = _bucket_counts(dataset)
        self.limit = limit
        self.selected = {key for key, _ in self.counts.most_common(limit)}
        self.max_area = max(w * h for w, h in self.counts)
        self.memory_candidates = None
        self.memory_checks = {}
        self.high_area = 0
        self.stream = torch.cuda.Stream()
        self.pool = torch.cuda.MemPool()
        self.buckets = {}
        self.warmed = set()
        self.blocked = {}
        self.replays = Counter()
        self.eager_counts = Counter()
        self.eager_shapes = defaultdict(Counter)
        self.records = []
        self.live_blocks = self.previous = self.last = self.failure = None
        self.pool_checks = 0

    def _blocks(self):
        return {(b["address"], b["size"]) for seg in self.pool.snapshot()
                for b in seg["blocks"] if b["state"] != "inactive"}

    def _verify_pool(self):
        if self.live_blocks is not None:
            torch.cuda.synchronize()
            if self._blocks() - self.live_blocks:
                raise RuntimeError("Retained eager tensors in U-Net CUDA Graph pool. Unsafe to replay.")
            self.live_blocks = None
            self.pool_checks += 1

    def _eager(self, args, shape, reason):
        self.last = reason
        self.eager_counts[reason] += 1
        self.eager_shapes[_resolution(*shape)][reason] += 1
        if not self.buckets:
            return self.unet(*args)
        # Share forward workspace with the idle graphs, not a second full
        # U-Net workspace. Fence both ways and verify before the next replay.
        if self.live_blocks is None:
            self.live_blocks = self._blocks()
        current = torch.cuda.current_stream()
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream), torch.cuda.use_mem_pool(self.pool):
            out = self.unet(*args)
        current.wait_stream(self.stream)
        self.high_area = max(self.high_area, shape[0] * shape[1])
        return out

    def _ordinary_reason(self, args, shape):
        dq = self.dq
        if not torch.is_grad_enabled() or (dq is not None and dq.attempt is None):
            return "evaluation"
        if dq is not None:
            if dq.active_bits is None:
                return "before_dq"
            if dq.observers:
                return "dq_statistics"
            if dq.active_bits != 8 or dq.common_mul != self.mul:
                raise RuntimeError("DQ policy changed during U-Net CUDA Graph training")
        if shape not in self.counts or any(n % 32 for n in shape) or args[0].shape[:2] != (1, 4):
            return "unsupported_shape"
        if shape not in self.selected:
            return "bucket_limit"
        if shape in self.blocked:
            return self.blocked[shape]
        if (not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") != torch.float16
                or args[2].shape[1] != 77 or not all(t.is_cuda for t in args)):
            return "input_layout"
        if shape not in self.warmed:
            self.warmed.add(shape)
            return "first_use"
        if shape in self.buckets and self.buckets[shape].layout != _layout(args):
            return "input_layout"
        return None

    def _check_static(self):
        # A stale pointer does not produce a Python exception on replay.
        for layer, p, ptr in zip(self.layers, self.params, self.pointers):
            if layer.weight is not p or p.data_ptr() != ptr or not p.requires_grad:
                raise RuntimeError("U-Net LoRA storage or trainability changed during CUDA Graph training")
        if any(_layer_state(m) != state for m, state in zip(self.modules, self.layer_state)):
            raise RuntimeError("U-Net LoRA training mode, dropout, scaling or quantizer changed during CUDA Graph training")

    def _record(self, args, shape):
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        free = torch.cuda.mem_get_info()[0] // 2**20
        name = _resolution(*shape)
        required = _required_mib(self.max_area, self.high_area)
        self.memory_checks[name] = dict(free_mib=free, required_mib=required)
        if self.memory_candidates is None:
            self.memory_candidates = _memory_plan(self.counts, self.limit, free)
            for other in self.selected - self.memory_candidates:
                self.blocked[other] = "memory_budget"
            if self.blocked:
                print(f"U-Net CUDA Graph: {len(self.memory_candidates)}/{len(self.selected)} candidate sizes "
                      f"within initial memory budget ({free} MiB free)")
            if shape in self.blocked:
                return False
        if free < required:
            self.blocked[shape] = "free_memory"
            print(f"U-Net CUDA Graph: {name} eager (free {free} MiB, need {required} MiB before capture)")
            return False
        start = time.perf_counter()
        bucket = None
        guard = nullcontext()
        if self.dq is not None:
            from library.triton_quant import recording_quantization

            guard = recording_quantization()
        try:
            bucket = _Bucket()
            with guard:
                bucket.record(self, args)
        except BaseException as exc:
            # Only preparation OOM is recoverable. Weight bindings and RNG have
            # been restored. After capture starts, even OOM is terminal.
            started = bucket is not None and bucket.recording_started
            if bucket is not None:
                bucket.close()
            if started or not isinstance(exc, torch.cuda.OutOfMemoryError):
                self.failure = dict(stage="capture" if started else "prepare", resolution=name)
                raise
            bucket = None
        if bucket is None:
            # Leave the exception scope before freeing temporary allocations held
            # by the traceback. Any asynchronous CUDA error here still propagates.
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()
            self.blocked[shape] = "prepare_oom"
            print(f"U-Net CUDA Graph: {name} eager (out of memory before recording)")
            return False
        self.buckets[shape] = bucket
        self.high_area = max(self.high_area, shape[0] * shape[1])
        after = torch.cuda.mem_get_info()[0] // 2**20
        self.records.append(dict(resolution=name, seconds=round(time.perf_counter() - start, 3),
                                 free_before_mib=free, free_after_mib=after))
        print(f"U-Net CUDA Graph: captured {name} ({len(self.buckets)}/{len(self.selected)}), free {after} MiB")
        return True

    def __call__(self, *args):
        if self.previous is not None and self.previous.pending:
            raise RuntimeError("U-Net CUDA Graph requires backward before the next U-Net call")
        shape = (args[0].shape[-1] * 8, args[0].shape[-2] * 8)
        reason = self._ordinary_reason(args, shape)
        if reason:
            return self._eager(args, shape, reason)
        self._verify_pool()
        self._check_static()
        new = shape not in self.buckets
        if new and not self._record(args, shape):
            return self._eager(args, shape, self.blocked[shape])
        self.previous = self.buckets[shape]
        out = _Replay.apply(self.previous, *args, *self.params)
        self.last = "capture" if new else "replay"
        self.replays[_resolution(*shape)] += 1
        return out

    def summary(self):
        evaluations = self.eager_counts["evaluation"]
        return dict(replays=sum(self.replays.values()), replays_by_resolution=dict(self.replays),
                    registered=self.records, max_buckets=self.limit, pool_checks=self.pool_checks,
                    eager_training=sum(self.eager_counts.values()) - evaluations, evaluations=evaluations,
                    eager_by_reason=dict(self.eager_counts), eager_by_resolution=dict(self.eager_shapes),
                    memory_checks=self.memory_checks, excluded={_resolution(*s): cause for s, cause in sorted(self.blocked.items())},
                    failure=self.failure)

    def close(self):
        if self.pool is None:
            return
        with ExitStack() as cleanup:
            for bucket in self.buckets.values():
                cleanup.callback(bucket.close)
            torch.cuda.synchronize()
        self.buckets.clear()
        self.previous = None
        # Explicit shutdown order also matters on failure (a traceback can
        # retain a graph until interpreter shutdown, past its pool lifetime).
        self.pool = None
