# SPDX-License-Identifier: Apache-2.0
import os

import pytest
import torch

from jrwkv.model import (
    load_model,
    load_weights,
    read_checkpoint,
    validate_weights,
)
from jrwkv.request import PrefillLimit


def tiny_weights():
    torch.manual_seed(17)
    width = 64
    weights = {
        "emb.weight": torch.randn(128, width) * 0.1,
        "head.weight": torch.randn(128, width) * 0.1,
    }
    for name in ["ln_out", "blocks.0.ln0"] + [
        f"blocks.{i}.ln{j}" for i in range(2) for j in (1, 2)
    ]:
        weights[name + ".weight"] = torch.ones(width)
        weights[name + ".bias"] = torch.zeros(width)
    for i in range(2):
        p = f"blocks.{i}.att."
        for name in "rwkvag":
            weights[p + "x_" + name] = torch.rand(1, 1, width)
        for name in "wavg":
            weights[p + name + "1"] = torch.randn(width, 8) * 0.1
            weights[p + name + "2"] = torch.randn(8, width) * 0.1
            if name != "g":
                weights[p + name + "0"] = torch.randn(1, 1, width) * 0.1
        for name in ("receptance", "key", "value", "output"):
            weights[p + name + ".weight"] = torch.randn(width, width) * 0.1
        for name in ("k_k", "k_a"):
            weights[p + name] = torch.ones(1, 1, width)
        weights[p + "r_k"] = torch.randn(1, 64) * 0.1
        weights[p + "ln_x.weight"] = torch.ones(width)
        weights[p + "ln_x.bias"] = torch.zeros(width)
        p = f"blocks.{i}.ffn."
        weights[p + "x_k"] = torch.rand(1, 1, width)
        weights[p + "key.weight"] = torch.randn(4 * width, width) * 0.1
        weights[p + "value.weight"] = torch.randn(width, 4 * width) * 0.1
    return weights


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "model.pth"
    torch.save(tiny_weights(), path)
    return path


def test_official_checkpoint_without_config(checkpoint):
    weights = read_checkpoint(checkpoint)
    config = validate_weights(weights)
    assert (config.vocab_size, config.hidden_size, config.num_hidden_layers) == (
        128,
        64,
        2,
    )
    assert read_checkpoint(checkpoint.parent).keys() == weights.keys()


@pytest.mark.parametrize("kind", ["missing", "extra", "shape", "quantized"])
def test_invalid_checkpoint_rejected_before_allocation(checkpoint, kind):
    weights = tiny_weights()
    if kind == "missing":
        del weights["blocks.1.att.w1"]
    elif kind == "extra":
        weights["blocks.0.unsupported"] = torch.ones(1)
    elif kind == "shape":
        weights["head.weight"] = torch.ones(2, 3)
    else:
        weights["head.weight"] = weights["head.weight"].to(torch.int8)
    torch.save(weights, checkpoint)
    with pytest.raises(ValueError):
        load_model(checkpoint, "cpu")


@pytest.mark.parametrize("consistency", [None, "strict", "none"])
def test_execution_consistency_is_forwarded_to_native(
    checkpoint, monkeypatch, consistency
):
    calls = []

    def native(weights, **options):
        calls.append(options)
        return torch.nn.Identity()

    monkeypatch.setattr("jrwkv.model.FastRWKV7", native)
    options = {} if consistency is None else {"consistency": consistency}
    load_model(checkpoint, "cpu", **options)
    assert calls == [
        {"device": "cpu", "precision": "bf16", "consistency": consistency or "strict"}
    ]


@pytest.mark.gpu
@torch.inference_mode()
def test_native_graph_slots_prefix_reload_and_seed(checkpoint, tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    from jrwkv import SamplingParams
    from jrwkv.request import Request, SchedulerOutput
    from jrwkv.runner import GPUModelRunner

    def run(runner):
        requests = [
            Request(
                str(i),
                list(range(i + 2)),
                SamplingParams(
                    temperature=0 if i == 0 else 0.8,
                    top_k=16,
                    top_p=0.9,
                    presence_penalty=0.5,
                    frequency_penalty=0.2,
                    penalty_decay=0.9,
                    seed=17 + i,
                ),
                slot=slot,
            )
            for i, slot in enumerate([2, 0, 1])
        ]
        runner.add_requests(requests)
        counts = tuple(
            len(r.prompt_token_ids) - r.num_computed_tokens for r in requests
        )
        sampled = runner.execute_model(SchedulerOutput(tuple(requests), counts))
        for r, token in zip(requests, sampled):
            r.num_computed_tokens = len(r.prompt_token_ids)
            r.output_token_ids.append(token)
        for _ in range(3):
            sampled = runner.execute_model(
                SchedulerOutput(tuple(requests), (1,) * len(requests))
            )
            for r, token in zip(requests, sampled):
                r.output_token_ids.append(token)
        return [r.output_token_ids for r in requests]

    eager = GPUModelRunner(
        checkpoint,
        max_num_seqs=4,
        enforce_eager=True,
        prefix_cache_slots=0,
        vocab_size=100,
    )
    expected = run(eager)
    assert all(0 <= token < 100 for row in expected for token in row)
    graph = GPUModelRunner(
        checkpoint,
        max_num_seqs=4,
        prefix_cache_slots=4,
        vocab_size=100,
        prefix_cache_dir=tmp_path / "cache",
    )
    assert run(graph) == expected
    assert run(graph) == expected  # Prefix reuse, RNG reset and noncontiguous slots.
    assert run(graph) == expected
    assert graph.sampling_states.shape[0] == 4
    assert graph.state.last_logits.shape == (8, 128)
    assert graph.penalties is graph.state.last_penalty
    assert graph.state.storage.is_contiguous()
    offset = 0
    for tensor in graph.state.tensors():
        assert (
            tensor.untyped_storage().data_ptr()
            == graph.state.storage.untyped_storage().data_ptr()
        )
        assert tensor[0].is_contiguous() and tensor.storage_offset() == offset
        offset += tensor[0].numel()
    assert offset == graph.state.storage.shape[1]
    prefix, source = graph.prefix_cache.match([0, 1])
    assert prefix == (0, 1)
    graph.prefix_cache.restore(source, 3, graph.state)
    cached = [value[3].clone() for value in graph.state.tensors()]
    assert torch.count_nonzero(graph.state.last_penalty[3]) == 0
    cache_bytes = source.read_bytes()
    item = Request("exact", [0, 1], SamplingParams(temperature=0, seed=21), slot=3)
    graph.add_requests([item])
    assert item.num_computed_tokens == 2
    for value, saved in zip(graph.state.tensors(), cached):
        torch.testing.assert_close(value[3], saved, atol=0, rtol=0)
    from unittest.mock import patch

    with patch.object(
        graph.model, "forward", side_effect=AssertionError("cache recomputed")
    ):
        sampled = graph.execute_model(SchedulerOutput((item,), (0,)))
    assert sampled == [expected[0][0]]
    torch.testing.assert_close(graph.state.last_logits[3], cached[-2], atol=0, rtol=0)
    item.output_token_ids.extend(sampled)
    graph.parameters[3, 0] = 0.8
    rng = graph.sampling_states.clone()
    untouched = [value[0].clone() for value in graph.state.tensors()]
    graph.graphs[2].replay([item])
    assert not torch.equal(graph.sampling_states[3], rng[3])
    assert not torch.equal(graph.sampling_states[0], rng[0])  # Padding may consume RNG.
    torch.testing.assert_close(graph.sampling_states[1:3], rng[1:3], atol=0, rtol=0)
    for value, saved in zip(graph.state.tensors(), untouched):
        torch.testing.assert_close(value[0], saved, atol=0, rtol=0)
    assert source.read_bytes() == cache_bytes
    pointers = [p.data_ptr() for p in graph.model.parameters()]
    graph.reload_weights(checkpoint)
    assert [p.data_ptr() for p in graph.model.parameters()] == pointers
    assert graph.prefix_cache.entries  # Same checkpoint can reuse disk snapshots.
    assert all(torch.count_nonzero(value) == 0 for value in graph.state.tensors())
    assert run(graph) == expected
    before = graph.model.native.weight("head.weight").clone()
    weights = tiny_weights()
    weights["head.weight"] = torch.zeros(128, 32)
    torch.save(weights, checkpoint)
    with pytest.raises(ValueError):
        load_weights(graph.model, checkpoint)
    torch.testing.assert_close(graph.model.native.weight("head.weight"), before)


@pytest.mark.gpu
@pytest.mark.parametrize("device", ["cuda:0", "cuda:0,cuda:1"])
@torch.inference_mode()
def test_gpu_shared_prefill_matches_separate_seeded_choices(
    checkpoint, device, monkeypatch
):
    if torch.cuda.device_count() < len(device.split(",")):
        pytest.skip(f"Requires {device}")
    from jrwkv import SamplingParams
    from jrwkv.request import Request, SharedPrefill
    from jrwkv.runner import GPUModelRunner
    from jrwkv.scheduler import Scheduler

    if "," in device:
        # Exercise fallback even on machines with healthy peer-to-peer transfers.
        monkeypatch.setattr(
            "rwkv_native.pipeline._check_device_copy", lambda src, dst: src.index == 0
        )
    runner = GPUModelRunner(
        checkpoint, max_num_seqs=3, graph_sizes=[3], prefix_cache_slots=0, device=device
    )
    prompt = [1, 2, 3, 4, 5]

    def run(group):
        scheduler = Scheduler(3, max_num_batched_tokens=6, prefill_chunk_size=2)
        choices = [
            Request(
                str(i),
                prompt,
                SamplingParams(
                    seed=17 + i, max_tokens=4, ignore_eos=True, presence_penalty=0.5
                ),
                shared_prefill=group,
            )
            for i in range(5)
        ]
        for request in choices:
            scheduler.add_request(request)
        forwarded = []

        def record_prompt(_, args):
            if prefill:
                forwarded.extend(args[0].flatten().tolist())

        with runner.model.register_forward_pre_hook(record_prompt):
            while scheduler.requests:
                runner.add_requests(scheduler.admit())
                for prefill in (True, False):
                    batch = scheduler.schedule(prefill)
                    scheduler.update(batch, runner.execute_model(batch), set())
        return [request.output_token_ids for request in choices], forwarded

    try:
        if "," in device:
            assert runner.model.native.transfers.via_host
        expected, separate = run(None)
        assert len(separate) == len(prompt) * 5
        actual, forwarded = run(SharedPrefill(5))
        assert actual == expected
        assert forwarded == prompt
    finally:
        runner.close()


@pytest.mark.gpu
@torch.inference_mode()
def test_real_checkpoint_native_logits_and_graph():
    path = os.environ.get("JRWKV_TEST_MODEL")
    if not path or not torch.cuda.is_available():
        pytest.skip("Requires CUDA and JRWKV_TEST_MODEL pointing to an official pth")
    from jrwkv.runner import GPUModelRunner

    runner = GPUModelRunner(path, max_num_seqs=2, prefix_cache_slots=1)
    tokens = torch.tensor([[12, 23, 34], [56, 67, 78]], device=runner.device)
    slots = torch.tensor([1, 0], device=runner.device)
    expected, state = runner.model.native(tokens, last_only=True)
    hidden = runner.model(tokens, slots, runner.state)
    torch.testing.assert_close(
        runner.model.compute_logits(hidden), expected[:, 0], atol=0, rtol=0
    )
    for target, value in zip(
        runner.state.tensors(), (*state.attention, *state.channel, *state.wkv)
    ):
        torch.testing.assert_close(target[slots], value, atol=0, rtol=0)
    # Replay consumes live metadata and preserves the inactive request slot.
    from jrwkv import SamplingParams
    from jrwkv.request import Request

    request = Request(
        "real",
        [12, 23, 34],
        SamplingParams(temperature=0),
        slot=1,
        num_computed_tokens=3,
        output_token_ids=[45],
    )
    runner.parameters[1, 0] = 0
    saved = [x.clone() for x in runner.state.tensors()]
    next_tokens = torch.tensor([[45]], device=runner.device)
    expected, _ = runner.model.native(
        next_tokens, runner.state.select(slots[:1]), last_only=True
    )
    output = runner.graphs[2].replay([request])
    assert output == expected[:, 0].argmax(-1).tolist()
    for value, before in zip(runner.state.tensors(), saved):
        torch.testing.assert_close(value[0], before[0], atol=0, rtol=0)


def test_prefill_oom_retries_unprocessed_tokens_and_remembers_limit(monkeypatch):
    from types import SimpleNamespace

    from jrwkv.runner import GPUModelRunner

    calls, processed, clears = [], [], []

    def model(tokens, slots, state):
        calls.append(tokens.shape[1])
        if tokens.shape[1] > 4:
            raise torch.cuda.OutOfMemoryError("injected prefill allocation failure")
        processed.extend(tokens[0].tolist())

    from jrwkv import SamplingParams
    from jrwkv.request import Request
    from jrwkv.scheduler import Scheduler

    scheduler = Scheduler()
    scheduler.add_request(Request("long", list(range(20)), SamplingParams()))
    scheduler.admit()
    runner = SimpleNamespace(
        model=model, state=None, prefill_limit=scheduler.prefill_limit
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: clears.append(True))
    tokens = torch.arange(10).reshape(1, 10)
    GPUModelRunner.forward_chunks(runner, tokens, None)
    assert calls == [10, 8, 4, 4, 2]
    assert processed == list(range(10))
    assert runner.prefill_limit.value == 4 and len(clears) == 2
    assert scheduler.schedule().counts == (4,)
    calls.clear()
    GPUModelRunner.forward_chunks(runner, tokens, None)
    assert calls == [4, 4, 2]


def test_prefill_single_token_oom_is_propagated():
    from types import SimpleNamespace

    from jrwkv.runner import GPUModelRunner

    def model(*args):
        raise torch.cuda.OutOfMemoryError("no memory for one token")

    runner = SimpleNamespace(model=model, state=None, prefill_limit=PrefillLimit())
    with pytest.raises(torch.cuda.OutOfMemoryError):
        GPUModelRunner.forward_chunks(runner, torch.ones(1, 1), None)


def test_projection_failure_does_not_commit_recurrent_state(checkpoint, monkeypatch):
    from types import SimpleNamespace

    from jrwkv.model import RwkvForCausalLM

    commits = []
    model = SimpleNamespace(
        native=SimpleNamespace(
            forward_features=lambda *args: (torch.zeros(1, 2, 64), None)
        ),
    )

    def project(hidden):
        raise torch.cuda.OutOfMemoryError("projection allocation failure")

    model.compute_logits = project
    state = SimpleNamespace(
        select=lambda slots: None, update=lambda *args: commits.append(True)
    )
    with pytest.raises(torch.cuda.OutOfMemoryError):
        RwkvForCausalLM.forward(model, None, None, state)
    assert not commits
