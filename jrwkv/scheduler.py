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
                request.release_prefill()
                continue
            request.slot = self.free.popleft()
            group = request.shared_prefill
            if group is not None and group.prompt_token_ids is not None:
                request.prompt_token_ids = group.prompt_token_ids
                request.num_computed_tokens = len(group.prompt_token_ids)
            self.running[request.request_id] = request
            admitted.append(request)
        return admitted

    def finish(self, request_id):
        request = self.requests.pop(request_id, None)
        if request is None:
            return
        request.cancelled = True
        request.release_prefill()
        if self.running.pop(request_id, None) is not None:
            self.free.append(request.slot)
        else:
            self.waiting.remove(request)

    def schedule(self, prefill=True):
        if not prefill:
            if all(r.output_token_ids for r in self.running.values()):
                return SchedulerOutput(
                    tuple(self.running.values()), (1,) * len(self.running)
                )
            requests = [
                r
                for r in self.running.values()
                if not r.is_prefill and r.shared_prefill is None
            ]
            return SchedulerOutput(
                tuple(requests), tuple(int(bool(r.output_token_ids)) for r in requests)
            )
        # Rotate prompts, keeping the same source slot across prefill chunks.
        groups = {}
        budget = self.max_num_batched_tokens
        for request in self.running.values():
            if request.output_token_ids:
                budget -= 1
            elif request.is_prefill or request.shared_prefill is not None:
                key = request.shared_prefill or request.request_id
                groups.setdefault(key, []).append(request)
        if not groups:
            return SchedulerOutput((), ())
        prompts = list(groups.values())
        offset = self.prefill_cursor % len(prompts)
        prompts = prompts[offset:] + prompts[:offset]
        self.prefill_cursor += 1
        selected, counts, copies = [], [], []
        for choices in prompts:
            request = choices[0]
            remaining = len(request.prompt_token_ids) - request.num_computed_tokens
            if remaining and not budget:
                continue
            count = min(remaining, self.prefill_limit.value, budget)
            selected.append(request)
            counts.append(count)
            budget -= count
            if count == remaining and request.shared_prefill is not None:
                copies.append(tuple(choices))
                selected.extend(choices[1:])
                counts.extend([0] * (len(choices) - 1))
        return SchedulerOutput(tuple(selected), tuple(counts), tuple(copies))

    def update(self, batch, sampled, eos_token_ids):
        results = []
        expected = batch.sample_indices
        if len(sampled) != len(expected):
            raise RuntimeError("Sample count differs from scheduled requests")
        for choices in batch.prefill_groups:
            source = choices[0]
            source.shared_prefill.prompt_token_ids = source.prompt_token_ids
            for choice in choices[1:]:
                choice.prompt_token_ids = source.prompt_token_ids
                choice.num_computed_tokens = len(source.prompt_token_ids)
        # Decode rows all produce one sample in order. Only partial prefill
        # needs an index mapping.
        partial = len(expected) != len(batch.requests)
        if partial:
            sampled = dict(zip(expected, sampled))
        for i, (request, count) in enumerate(zip(batch.requests, batch.counts)):
            request.num_computed_tokens += count
            if partial and i not in sampled:
                continue
            token = sampled[i]
            if type(token) is not int or token < 0:
                raise RuntimeError("Model returned an invalid sampled token")
            if request.shared_prefill is not None:
                request.release_prefill()
            request.output_token_ids.append(token)
            params = request.sampling_params
            stop = token in (params.stop_token_ids or ()) or (
                not params.ignore_eos and token in eos_token_ids
            )
            reason = (
                "stop"
                if stop or (params.stop_on_repetition and request.repetition_detected())
                else "length"
                if len(request.output_token_ids) >= params.max_tokens
                else None
            )
            results.append((request, token, reason, stop))
            if reason:
                self.finish(request.request_id)
        return results
