# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass, field
from typing import Any

from jrwkv.sampling_params import SamplingParams


@dataclass(eq=False)
class SharedPrefill:
    """One prompt shared by choices until each has sampled its first token."""

    remaining: int
    cache_checked: bool = False
    prompt_token_ids: list[int] | None = None
    snapshot: Any = None


@dataclass
class Request:
    request_id: str
    prompt_token_ids: list[int]
    sampling_params: SamplingParams
    output: Any = None
    slot: int = -1
    num_computed_tokens: int = 0
    output_token_ids: list[int] = field(default_factory=list)
    cancelled: bool = False
    ngram_counts: dict[tuple[int, ...], int] | None = None
    max_prompt_tokens: int | None = None
    shared_prefill: SharedPrefill | None = None
    prompt_tokens: int = field(init=False)

    def __post_init__(self):
        self.prompt_tokens = len(self.prompt_token_ids)

    def release_prefill(self):
        group = self.shared_prefill
        if group is not None:
            group.remaining -= 1
            if not group.remaining:
                group.snapshot = None
            self.shared_prefill = None

    def repetition_detected(self):
        if (
            not self.sampling_params.stop_on_repetition
            or len(self.output_token_ids) < 20
        ):
            return False
        if self.ngram_counts is None:
            self.ngram_counts = {}
        gram = tuple(self.output_token_ids[-20:])
        count = self.ngram_counts.get(gram, 0) + 1
        self.ngram_counts[gram] = count
        return count >= 3

    @property
    def is_prefill(self):
        return self.num_computed_tokens < len(self.prompt_token_ids)

    def input_tokens(self, count):
        if count == 0:
            return []
        if self.is_prefill:
            start = self.num_computed_tokens
            return self.prompt_token_ids[start : start + count]
        return self.output_token_ids[-1:]


@dataclass(frozen=True)
class SchedulerOutput:
    requests: tuple[Request, ...]
    counts: tuple[int, ...]
    # Each group starts with its source, followed by zero-token copies.
    prefill_groups: tuple[tuple[Request, ...], ...] = ()

    @property
    def sample_indices(self):
        return [
            i
            for i, (request, count) in enumerate(zip(self.requests, self.counts))
            if (count == 0 and request.shared_prefill is not None)
            or request.num_computed_tokens + count >= len(request.prompt_token_ids)
        ]


@dataclass
class PrefillLimit:
    value: int = 4096
