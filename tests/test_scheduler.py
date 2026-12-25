# SPDX-License-Identifier: Apache-2.0
import pytest

from jrwkv.cache import BlockPool
from jrwkv.request import Request, SharedPrefill
from jrwkv.sampling_params import SamplingParams
from jrwkv.scheduler import Scheduler


def request(name, tokens, **kwargs):
    return Request(name, tokens, SamplingParams(**kwargs))


def test_partial_prefill_runs_first_and_decode_keeps_its_budget():
    scheduler = Scheduler(2, 3, 2)
    short = request("short", [1], max_tokens=3)
    long = request("long", [1] * 5)
    scheduler.add_request(short)
    scheduler.add_request(long)
    scheduler.admit()
    batch = scheduler.schedule()
    assert batch.counts == (1, 2)
    assert batch.sample_indices == [0]
    scheduler.update(batch, [7], {0})
    decode = scheduler.schedule(False)
    assert decode.requests == (short,) and decode.counts == (1,)
    scheduler.update(decode, [8], {0})
    batch = scheduler.schedule()
    assert batch.requests == (long,) and batch.counts == (2,)
    scheduler.update(batch, [], {0})
    results = scheduler.update(scheduler.schedule(False), [9], {0})
    assert results[0][2] == "length"
    scheduler.update(scheduler.schedule(), [0], {0})
    assert not scheduler.schedule(False).requests
    assert len(scheduler.free) == 2


def test_cancelled_waiters_are_removed_and_running_slots_reused_once():
    scheduler = Scheduler(1, 2, 2)
    first, waiting = request("first", [1]), request("waiting", [2])
    scheduler.add_request(first)
    scheduler.add_request(waiting)
    scheduler.admit()
    scheduler.finish("waiting")
    scheduler.finish("first")
    scheduler.finish("first")
    assert not scheduler.requests and not scheduler.waiting
    assert list(scheduler.free) == [0]
    replacement = request("replacement", [3])
    scheduler.add_request(replacement)
    assert scheduler.admit() == [replacement]
    assert replacement.slot == first.slot


def test_explicit_stop_token_still_stops_when_eos_is_ignored():
    scheduler = Scheduler(1, 2, 2)
    item = request("one", [1], ignore_eos=True, stop_token_ids=(4,))
    scheduler.add_request(item)
    scheduler.admit()
    assert scheduler.update(scheduler.schedule(), [0], {0})[0][2] is None
    assert scheduler.update(scheduler.schedule(False), [4], {0})[0][2:] == (
        "stop",
        True,
    )


def test_prefill_rotation_prevents_starvation():
    scheduler = Scheduler(3, 3, 3)
    for i in range(3):
        scheduler.add_request(request(str(i), [1] * 100))
    scheduler.admit()
    seen = set()
    for _ in range(3):
        batch = scheduler.schedule()
        seen.add(batch.requests[0].request_id)
        scheduler.update(batch, [], set())
    assert seen == {"0", "1", "2"}


def test_queue_capacity_counts_running_requests():
    scheduler = Scheduler(1, 2, 2, max_queue_size=1)
    scheduler.add_request(request("one", [1]))
    scheduler.admit()
    with pytest.raises(OverflowError):
        scheduler.add_request(request("two", [1]))


def test_prefix_cache_copies_state_and_evicts_least_recently_used(
    tmp_path, cache_state
):
    state = cache_state
    pool = BlockPool(tmp_path, 2)
    pool.store([1], 0, state)
    first = state.storage[0].clone()
    state.storage[0].fill_(20)
    pool.store([2], 0, state)
    prefix, path = pool.match([1, 3])
    assert prefix == (1,)
    pool.restore(path, 3, state)
    assert state.storage[3].equal(first)
    pool.store([3], 0, state)
    assert pool.match([2, 4]) is None
    assert pool.match([1])[0] == (1,)


def test_complete_prefix_samples_without_consuming_another_token():
    scheduler = Scheduler(1, 1, 1)
    item = request("cached", [1, 2])
    scheduler.add_request(item)
    scheduler.admit()
    item.num_computed_tokens = 2
    batch = scheduler.schedule(False)
    assert batch.counts == (0,) and batch.sample_indices == [0]
    assert item.input_tokens(0) == []
    scheduler.update(batch, [9], {0})
    assert item.num_computed_tokens == 2
    assert scheduler.schedule(False).counts == (1,)
    assert item.input_tokens(1) == [9]


def test_identical_prompts_share_only_within_their_own_request():
    scheduler = Scheduler(4, 4, 3)
    groups = [SharedPrefill(2), SharedPrefill(2)]
    for i in range(4):
        item = request(str(i), [1, 2, 3])
        item.shared_prefill = groups[i // 2]
        scheduler.add_request(item)
    first, second, third, fourth = scheduler.admit()
    batch = scheduler.schedule()
    assert batch.requests == (first, second, third)
    assert batch.counts == (3, 0, 1)
    assert batch.sample_indices == [0, 1]
    scheduler.update(batch, [7, 8], set())
    assert scheduler.schedule(False).requests == (first, second)
    batch = scheduler.schedule()
    assert batch.requests == (third, fourth)
    assert batch.counts == (2, 0)
    scheduler.update(batch, [9, 10], set())
    assert [r.num_computed_tokens for r in scheduler.running.values()] == [3] * 4


def test_cancelled_choices_release_pending_snapshot():
    scheduler = Scheduler(1)
    group = SharedPrefill(3)
    for i in range(3):
        item = request(str(i), [1])
        item.shared_prefill = group
        scheduler.add_request(item)
    scheduler.admit()
    group.snapshot = object()
    scheduler.update(scheduler.schedule(), [0], {0})
    scheduler.finish("1")
    assert group.remaining == 1 and group.snapshot is not None
    scheduler.finish("2")
    assert group.remaining == 0 and group.snapshot is None
    assert not scheduler.requests and list(scheduler.free) == [0]


@pytest.mark.parametrize(
    "enabled,tokens,expected_reason",
    [
        (True, [7] * 22, "stop"),
        (True, [7] * 21, "length"),
        (False, [7] * 24, "length"),
        (
            True,
            list(range(1, 21)) + [77] + list(range(1, 21)) + [88] + list(range(1, 21)),
            "stop",
        ),
        (True, list(range(1, 81)), "length"),
    ],
)
def test_repetition_stop_counts_generated_overlapping_20grams(
    enabled, tokens, expected_reason
):
    scheduler = Scheduler(1)
    item = request(
        "repeat",
        [7] * 100,
        stop_on_repetition=enabled,
        max_tokens=len(tokens),
        ignore_eos=True,
    )
    scheduler.add_request(item)
    scheduler.admit()
    for index, token in enumerate(tokens):
        result = scheduler.update(scheduler.schedule(prefill=index == 0), [token], {0})[
            0
        ]
        assert result[2] == (expected_reason if index == len(tokens) - 1 else None)
        assert not result[3]  # The repetition-triggering token is normal output.
    assert len(item.output_token_ids) == len(tokens)
    if not enabled:
        assert item.ngram_counts is None


def test_repetition_tracking_is_independent_between_answers():
    scheduler = Scheduler(2)
    items = [
        request(str(i), [7] * 100, max_tokens=30, stop_on_repetition=True)
        for i in range(2)
    ]
    for item in items:
        scheduler.add_request(item)
    scheduler.admit()
    for index in range(22):
        results = scheduler.update(scheduler.schedule(prefill=index == 0), [7, 7], {0})
        assert [r[2] for r in results] == (
            ["stop", "stop"] if index == 21 else [None, None]
        )
    assert items[0].ngram_counts is not items[1].ngram_counts
