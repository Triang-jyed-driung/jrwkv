# SPDX-License-Identifier: Apache-2.0
"""Native RWKV execution, fixed state slots and full decode CUDA graphs."""

import hashlib
import logging
import secrets
from collections import defaultdict
from pathlib import Path

import rapid_sampling
import torch

from jrwkv.cache import BlockPool
from jrwkv.model import RwkvStateLayer, load_model, load_weights
from jrwkv.request import PrefillLimit
from jrwkv.sampling_params import SAMPLING_FIELDS

logger = logging.getLogger(__name__)


class CUDAGraphWrapper:
    def __init__(self, runner, capacity):
        self.capacity = capacity
        self.scratch_start = runner.scratch_start
        self.input_ids = torch.zeros(
            (capacity, 1), dtype=torch.int64, device=runner.device
        )
        self.slots = torch.arange(capacity, dtype=torch.int64, device=runner.device)
        self.rng_slots = self.slots.clone()
        self.max_num_seqs = runner.sampling_states.shape[0]
        self.active = torch.full(
            (1,), capacity, dtype=torch.int32, device=runner.device
        )
        self.host_ids = torch.empty_like(self.input_ids, device="cpu", pin_memory=True)
        self.host_slots = torch.empty(capacity, dtype=torch.int64, pin_memory=True)
        self.host_rng_slots = torch.empty_like(self.host_slots, pin_memory=True)
        self.host_output = torch.empty(capacity, dtype=torch.int32, pin_memory=True)
        self.event = torch.cuda.Event()
        stream = torch.cuda.Stream(device=runner.device)
        stream.wait_stream(torch.cuda.current_stream())

        def forward():
            runner.model(self.input_ids, self.slots, runner.state)
            return runner.sample(self.slots, self.active, self.rng_slots)

        with torch.cuda.stream(stream):
            for _ in range(2):
                forward()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = forward()
        torch.cuda.current_stream().wait_stream(stream)

    def replay(self, requests):
        size = len(requests)
        self.host_ids.zero_()
        # Every padded row gets a distinct scratch slot, never a live/cache slot.
        self.host_slots.copy_(
            torch.arange(self.scratch_start, self.scratch_start + self.capacity)
        )
        self.host_ids[:size, 0] = torch.tensor(
            [r.output_token_ids[-1] for r in requests]
        )
        self.host_slots[:size] = torch.tensor([r.slot for r in requests])
        live = [r.slot for r in requests]
        unused = [slot for slot in range(self.max_num_seqs) if slot not in live]
        self.host_rng_slots.copy_(torch.tensor((live + unused)[: self.capacity]))
        self.input_ids.copy_(self.host_ids, non_blocking=True)
        self.slots.copy_(self.host_slots, non_blocking=True)
        self.rng_slots.copy_(self.host_rng_slots, non_blocking=True)
        self.graph.replay()
        self.host_output.copy_(self.output, non_blocking=True)
        self.event.record()
        self.event.synchronize()
        return self.host_output[:size].tolist()


class GPUModelRunner:
    @torch.inference_mode()
    def __init__(
        self,
        model,
        *,
        max_num_seqs=64,
        graph_sizes=None,
        prefill_limit=None,
        state_dtype="float32",
        device="cuda:0",
        pipeline_microbatch_size=None,
        consistency="strict",
        enforce_eager=False,
        prefix_cache_slots=8,
        prefix_cache_dir="/tmp/.jrwkv",
        adapter=None,
        vocab_size=None,
        tokenizer=None,
    ):
        if not torch.cuda.is_available():
            raise RuntimeError("A working CUDA or ROCm GPU is required")
        if state_dtype != "float32":
            raise ValueError("rwkv_native requires float32 recurrent state")
        if type(prefix_cache_slots) is not int or prefix_cache_slots < 0:
            raise ValueError("prefix_cache_slots must be a nonnegative integer")
        if graph_sizes is not None:
            graph_sizes = sorted(set(graph_sizes))
            if not graph_sizes or graph_sizes[0] < 1 or graph_sizes[-1] != max_num_seqs:
                raise ValueError("Graph sizes must end at max_num_seqs")
        devices = str(device).split(",")
        pipeline = len(devices) > 1
        if pipeline_microbatch_size is not None and (
            not pipeline
            or type(pipeline_microbatch_size) is not int
            or pipeline_microbatch_size < 1
        ):
            raise ValueError(
                "pipeline_microbatch_size requires two devices and a positive integer"
            )
        pipeline_graphs = not enforce_eager
        self.device = torch.device(devices[-1])
        if pipeline:
            enforce_eager = True
            logger.info(
                "Layer pipeline on %s; per-stage CUDA graphs: %s",
                devices,
                pipeline_graphs,
            )
        torch.cuda.set_device(self.device)
        self.model = load_model(
            model,
            devices if pipeline else self.device,
            adapter,
            consistency=consistency,
        )
        if pipeline:
            self.model.native.use_graphs = pipeline_graphs
            self.model.native.microbatch_size = pipeline_microbatch_size
        logger.info(
            "RWKV execution consistency: %s", self.model.native.config.consistency
        )
        self.vocab_size = vocab_size or self.model.config.vocab_size
        if not 0 < self.vocab_size <= self.model.config.vocab_size:
            raise ValueError("Tokenizer vocabulary exceeds model output size")
        self.scratch_start = max_num_seqs
        capacity = self.scratch_start + (0 if enforce_eager else max_num_seqs)
        self.state = RwkvStateLayer(self.model.native, capacity)
        self.cache_root = Path(prefix_cache_dir)
        self.prefix_cache = BlockPool(
            self.cache_directory(model), prefix_cache_slots, tokenizer
        )
        self.penalties = self.state.last_penalty
        self.sampling_states = rapid_sampling.create_rng(0, max_num_seqs).view(
            max_num_seqs, -1
        )
        self.parameters = torch.tensor(
            [1, -1, 1, 0, 0, 1], device=self.device, dtype=torch.float32
        ).repeat(capacity, 1)
        self.prefill_limit = (
            prefill_limit if prefill_limit is not None else PrefillLimit()
        )
        self.graphs = {}
        if not enforce_eager:
            buckets = [
                i
                for i in (1, 2, 4, 8, 16, 32, 64, 128, 256, 320, 512)
                if i < max_num_seqs
            ] + [max_num_seqs]
            for size in graph_sizes or buckets:
                self.graphs[size] = CUDAGraphWrapper(self, size)
                logger.info("Captured decode graph for %d requests", size)
        self.state.reset_state_slots(list(range(capacity)))
        torch.cuda.synchronize(self.device)

    def sample(self, slots, active, rng_slots=None):
        rng_slots = slots if rng_slots is None else rng_slots
        penalties = self.penalties.index_select(0, slots)
        rng = self.sampling_states.index_select(0, rng_slots)
        logits = self.state.last_logits.index_select(0, slots)
        logits[:, self.vocab_size :] = -torch.inf
        sampled = rapid_sampling.sample_rows(
            logits,
            penalties,
            rng,
            self.parameters.index_select(0, slots),
            active,
        )
        self.penalties.index_copy_(0, slots, penalties)
        self.sampling_states.index_copy_(0, rng_slots, rng)
        return sampled

    def close(self):
        if hasattr(self.model.native, "close"):
            self.model.native.close()

    @torch.inference_mode()
    def add_requests(self, requests):
        if not requests:
            return
        self.state.reset_state_slots([request.slot for request in requests])
        for request in requests:
            slot, params = request.slot, request.sampling_params
            self.sampling_states[slot].copy_(
                rapid_sampling.create_rng(
                    params.seed if params.seed is not None else secrets.randbits(63), 1
                )
            )
            self.parameters[slot] = torch.tensor(
                [getattr(params, name) for name in SAMPLING_FIELDS], device=self.device
            )
            match = self.prefix_cache.match(request.prompt_token_ids)
            if match is not None:
                prefix, source = match
                tokens = self.prefix_cache.resume_tokens(
                    request.prompt_token_ids, prefix
                )
                if (
                    request.max_prompt_tokens is not None
                    and len(tokens) > request.max_prompt_tokens
                ):
                    continue
                if self.prefix_cache.restore(source, slot, self.state):
                    request.prompt_token_ids = tokens
                    request.num_computed_tokens = len(prefix)

    def forward_chunks(self, tokens, slots):
        offset = 0
        while offset < tokens.shape[1]:
            count = min(tokens.shape[1] - offset, self.prefill_limit.value)
            try:
                self.model(
                    tokens[:, offset : offset + count].contiguous(), slots, self.state
                )
            except torch.cuda.OutOfMemoryError:
                if count == 1:
                    raise
                self.prefill_limit.value = 1 << ((count - 1).bit_length() - 1)
            else:
                offset += count
                continue
            # Release the failed call's traceback and tensors before retrying.
            torch.cuda.empty_cache()
            logger.warning(
                "Prefill OOM: reducing chunk limit to %d", self.prefill_limit.value
            )

    @torch.inference_mode()
    def execute_model(self, batch):
        requests = batch.requests
        if not requests:
            return []
        if self.graphs and all(request.output_token_ids for request in requests):
            capacity = next(size for size in self.graphs if size >= len(requests))
            return self.graphs[capacity].replay(requests)
        # Equal-length groups avoid padding prefill and native mask compaction.
        groups = defaultdict(list)
        for i, count in enumerate(batch.counts):
            if count:
                groups[count].append(i)
        for count, indices in groups.items():
            slots = torch.tensor(
                [requests[i].slot for i in indices], device=self.device
            )
            tokens = torch.tensor(
                [requests[i].input_tokens(count) for i in indices], device=self.device
            )
            self.forward_chunks(tokens, slots)
        if self.prefix_cache.capacity:
            for request, count in zip(requests, batch.counts):
                if request.is_prefill:
                    end = request.num_computed_tokens + count
                    self.prefix_cache.store(
                        request.prompt_token_ids[:end], request.slot, self.state
                    )
        indices = batch.sample_indices
        if not indices:
            return []
        slots = torch.tensor([requests[i].slot for i in indices], device=self.device)
        sampled = self.sample(
            slots,
            torch.tensor([len(indices)], dtype=torch.int32, device=self.device),
        )
        return sampled.tolist()

    @torch.inference_mode()
    def reload_weights(self, path):
        load_weights(self.model, path)
        self.prefix_cache = BlockPool(
            self.cache_directory(path),
            self.prefix_cache.capacity,
            self.prefix_cache.tokenizer,
        )
        self.state.reset_state_slots(list(range(self.state.capacity)))
        torch.cuda.synchronize(self.device)

    def cache_directory(self, path):
        path = Path(path).resolve()
        if path.is_dir():
            path = next(path.glob("*.pth"))
        stat = path.stat()
        signature = (
            str(path),
            stat.st_size,
            stat.st_mtime_ns,
            self.model.native.config.consistency,
            "state-v1",
        )
        if torch.version.hip:
            arch = torch.cuda.get_device_properties(self.device).gcnArchName
            signature += ("hip", arch)
        if hasattr(self.model.native, "devices"):
            signature += ("pipeline-state-v1", self.model.native.cut)
        return self.cache_root / hashlib.sha1(repr(signature).encode()).hexdigest()
