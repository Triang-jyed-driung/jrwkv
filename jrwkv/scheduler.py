# SPDX-License-Identifier: Apache-2.0
"""FIFO admission and prefill-first chunked execution over fixed recurrent slots."""

from collections import deque

from jrwkv.request import PrefillLimit, SchedulerOutput


class Scheduler:
    def __init__(
        self,
        max_num_seqs=64,
        max_num_batched_tokens=4096,
        prefill_chunk_size=4096,
        max_queue_size=1024,
    ):
        if (
            min(
                max_num_seqs, max_num_batched_tokens, prefill_chunk_size, max_queue_size
            )
            < 1
        ):
            raise ValueError("Scheduler capacities must be positive")
        if max_num_batched_tokens < max_num_seqs:
            raise ValueError("Token budget must cover one decode token per slot")
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.prefill_limit = PrefillLimit(min(prefill_chunk_size, 4096))
        self.max_queue_size = max_queue_size
        self.waiting = deque()
        self.running = {}
        self.free = deque(range(max_num_seqs))
        self.requests = {}
        self.prefill_cursor = 0

    def add_request(self, request):
        if request.request_id in self.requests:
            raise ValueError("Duplicate request ID")
        if len(self.requests) >= self.max_queue_size:
            raise OverflowError("Request queue is full")
        if not request.prompt_token_ids:
            raise ValueError("Prompt must contain at least one token")
        self.requests[request.request_id] = request
        self.waiting.append(request)

    def admit(self):
        admitted = []
        while self.free and self.waiting:
            request = self.waiting.popleft()
            if request.cancelled:
                self.requests.pop(request.request_id, None)
                continue
            request.slot = self.free.popleft()
            self.running[request.request_id] = request
            admitted.append(request)
        return admitted

    def finish(self, request_id):
        request = self.requests.pop(request_id, None)
        if request is None:
            return
        request.cancelled = True
        if self.running.pop(request_id, None) is not None:
            self.free.append(request.slot)
        else:
            self.waiting.remove(request)

    def schedule(self, prefill=True):
        requests = [r for r in self.running.values() if r.is_prefill == prefill]
        if not prefill:
            return SchedulerOutput(
                tuple(requests), tuple(int(bool(r.output_token_ids)) for r in requests)
            )
        if requests:
            offset = self.prefill_cursor % len(requests)
            requests = requests[offset:] + requests[:offset]
            self.prefill_cursor += 1
        budget = self.max_num_batched_tokens - sum(
            bool(r.output_token_ids) for r in self.running.values() if not r.is_prefill
        )
        selected, counts = [], []
        for request in requests:
            if not budget:
                break
            count = min(
                len(request.prompt_token_ids) - request.num_computed_tokens,
                self.prefill_limit.value,
                budget,
            )
            selected.append(request)
            counts.append(count)
            budget -= count
        return SchedulerOutput(tuple(selected), tuple(counts))

    def update(self, batch, sampled, eos_token_ids):
        results = []
        expected = batch.sample_indices
        if len(sampled) != len(expected):
            raise RuntimeError("Sample count differs from scheduled requests")
        sampled = dict(zip(expected, sampled))
        for i, (request, count) in enumerate(zip(batch.requests, batch.counts)):
            request.num_computed_tokens += count
            if i not in sampled:
                continue
            token = sampled[i]
            if type(token) is not int or token < 0:
                raise RuntimeError("Model returned an invalid sampled token")
            request.output_token_ids.append(token)
            params = request.sampling_params
            stop = token in (params.stop_token_ids or ()) or (
                not params.ignore_eos and token in eos_token_ids
            )
            reason = (
                "stop"
                if stop or request.repetition_detected()
                else "length"
                if len(request.output_token_ids) >= params.max_tokens
                else None
            )
            results.append((request, token, reason, stop))
            if reason:
                self.finish(request.request_id)
        return results
