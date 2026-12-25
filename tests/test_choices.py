# SPDX-License-Identifier: Apache-2.0
import asyncio
import json
import queue
from types import SimpleNamespace

import pytest
from aiohttp.test_utils import make_mocked_request

from jrwkv import AsyncLLM, SamplingParams
from jrwkv.server import create_app, generate_choices


@pytest.mark.parametrize("chat", [False, True])
@pytest.mark.parametrize("streaming", [False, True])
def test_four_choices_queue_stream_and_count_usage(
    tokenizer, runner_factory, chat, streaming
):
    prefilled = []

    class Runner(runner_factory):
        def execute_model(self, batch):
            super().execute_model(batch)
            for request, count in zip(batch.requests, batch.counts):
                if request.is_prefill:
                    prefilled.extend(request.input_tokens(count))
            return [
                98 + batch.requests[i].sampling_params.seed - 42
                for i in batch.sample_indices
            ]

    async def run():
        engine = AsyncLLM(
            "unused",
            tokenizer=tokenizer,
            runner_factory=Runner,
            max_num_seqs=2,
            max_queue_size=8,
            prefill_chunk_size=1,
            prefix_cache_slots=0,
        )
        await engine.start()
        app = create_app(engine)
        app.freeze()
        output = bytearray()

        async def write(data):
            output.extend(data)

        async def headers(*args):
            pass

        async def eof(data=b""):
            output.extend(data)

        writer = SimpleNamespace(
            write=write,
            write_headers=headers,
            write_eof=eof,
            enable_chunking=lambda: None,
            send_headers=lambda: None,
            output_size=0,
        )
        body = {
            "model": "rwkv7",
            "n": 4,
            "seed": 42,
            "max_tokens": 3,
            "stream": streaming,
        }
        if streaming:
            body["stream_options"] = {"include_usage": True}
        body.update(
            {"messages": [{"role": "user", "content": "hi"}]}
            if chat
            else {"prompt": "hi"}
        )
        request = make_mocked_request(
            "POST",
            "/v1/chat/completions" if chat else "/v1/completions",
            app=app,
            writer=writer,
        )
        request._read_bytes = json.dumps(body).encode()
        try:
            response = await app._handle(request)
            assert response.status == 200
            expected = [letter * 3 for letter in "abcd"]
            if streaming:
                assert output.endswith(b"data: [DONE]\n\n")
                events = [
                    json.loads(line[6:])
                    for line in output.decode().splitlines()
                    if line.startswith("data: {")
                ]
                texts, ended = [""] * 4, set()
                for event in events:
                    for choice in event["choices"]:
                        index = choice["index"]
                        texts[index] += (
                            choice["delta"].get("content", "")
                            if chat
                            else choice["text"]
                        )
                        if choice["finish_reason"]:
                            assert index not in ended
                            ended.add(index)
                assert texts == expected and ended == set(range(4))
                assert events[-1]["choices"] == []
                usage = events[-1]["usage"]
            else:
                value = json.loads(response.text)
                assert [c["index"] for c in value["choices"]] == list(range(4))
                assert [
                    c["message"]["content"] if chat else c["text"]
                    for c in value["choices"]
                ] == expected
                assert all(c["finish_reason"] == "length" for c in value["choices"])
                usage = value["usage"]
            prompt = (
                tokenizer.apply_chat_template(body["messages"])
                if chat
                else tokenizer.encode("hi")
            )
            assert prefilled == prompt
            assert usage == {
                "prompt_tokens": len(prompt),
                "completion_tokens": 12,
                "total_tokens": len(prompt) + 12,
            }
            assert not engine.requests and engine.completed == 4
            for n in (0, -1, True, "4", 1.5, 9):
                bad = make_mocked_request("POST", "/v1/completions", app=app)
                bad._read_bytes = json.dumps(
                    {"model": "rwkv7", "prompt": "hi", "n": n}
                ).encode()
                assert (await app._handle(bad)).status == 400
            assert not engine.requests
        finally:
            await engine.close()

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["close", "cancel", "failure"])
def test_choice_fanout_cleans_up_every_generator(mode):
    async def run():
        active, seeds = set(), []
        ready, release = asyncio.Event(), asyncio.Event()

        async def generate(prompt, params, identifier):
            active.add(identifier)
            seeds.append(params.seed)
            if len(active) == 4:
                ready.set()
            try:
                await release.wait()
                if mode == "failure" and identifier.endswith("-2"):
                    raise RuntimeError("choice failed")
                yield SimpleNamespace(finish_reason=None)
                await asyncio.Event().wait()
            finally:
                active.remove(identifier)

        stream = generate_choices(
            SimpleNamespace(generate=generate),
            [1],
            SamplingParams(seed=2**63 - 2),
            "request",
            4,
        )
        task = asyncio.create_task(anext(stream))
        await asyncio.wait_for(ready.wait(), 2)
        assert seeds == [2**63 - 2, 2**63 - 1, 0, 1]
        if mode == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            release.set()
            if mode == "failure":
                with pytest.raises(RuntimeError, match="choice failed"):
                    await task
            else:
                await task
        await stream.aclose()
        assert not active

    asyncio.run(run())


def test_two_multi_choice_requests_fill_six_slots_as_each_answer_finishes(tokenizer):
    observed, steps = queue.Queue(), queue.Queue()

    class Runner:
        def __init__(self, *args, **kwargs):
            pass

        def add_requests(self, requests):
            pass

        def execute_model(self, batch):
            identities = [
                (r.prompt_token_ids[0], r.sampling_params.seed % 100)
                for r in batch.requests
            ]
            observed.put(set(identities))
            finish = steps.get(timeout=10)
            return [
                0 if finish == "all" or identities[i] == finish else 99
                for i in batch.sample_indices
            ]

    async def run():
        engine = AsyncLLM(
            "unused",
            tokenizer=tokenizer,
            runner_factory=Runner,
            max_num_seqs=6,
            max_queue_size=16,
        )
        await engine.start()
        app = create_app(engine)
        app.freeze()
        tasks = []

        def submit(group, count):
            request = make_mocked_request("POST", "/v1/completions", app=app)
            request._read_bytes = json.dumps(
                {
                    "model": "rwkv7",
                    "prompt": [group],
                    "n": count,
                    "seed": group * 100,
                    "max_tokens": 1000,
                }
            ).encode()
            tasks.append(asyncio.create_task(app._handle(request)))

        async def snapshot():
            active = await asyncio.to_thread(observed.get, True, 10)
            assert len(active) <= 6
            return active

        try:
            submit(1, 5)
            first = {(1, i) for i in range(5)}
            for _ in range(20):
                if await snapshot() == first:
                    break
                steps.put(None)
            else:
                pytest.fail("The first n=5 request did not run concurrently")
            submit(2, 4)

            async def wait_for_admission():
                while len(engine.requests) != 9:
                    await asyncio.sleep(0.001)

            await asyncio.wait_for(wait_for_admission(), 5)
            steps.put(None)
            # Finish any decode phase already selected before admission.
            active = await snapshot()
            if active == first:
                steps.put(None)
                active = await snapshot()
            assert active == {(2, 0)}
            steps.put(None)
            assert await snapshot() == first | {(2, 0)}
            steps.put((1, 2))
            assert await snapshot() == {(2, 1)}
            steps.put(None)
            assert await snapshot() == (first - {(1, 2)}) | {(2, 0), (2, 1)}
            steps.put((2, 0))
            assert await snapshot() == {(2, 2)}
            steps.put(None)
            assert await snapshot() == (first - {(1, 2)}) | {(2, 1), (2, 2)}
            steps.put((1, 0))
            assert await snapshot() == {(2, 3)}
            steps.put("all")
            assert await snapshot() == (first - {(1, 0), (1, 2)}) | {(2, 1), (2, 2)}
            steps.put("all")
            responses = await asyncio.wait_for(asyncio.gather(*tasks), 5)
            assert all(r.status == 200 for r in responses)
            for response, count in zip(responses, (5, 4)):
                choices = json.loads(response.text)["choices"]
                assert [c["index"] for c in choices] == list(range(count))
                assert all(c["finish_reason"] == "stop" for c in choices)
            assert engine.completed == 9 and not engine.requests
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            steps.put("all")
            await engine.close()

    asyncio.run(run())


@pytest.mark.parametrize("chat", [False, True])
def test_http_repetition_stop_applies_to_each_queued_choice(
    tokenizer, runner_factory, chat
):
    async def run():
        engine = AsyncLLM(
            "unused", tokenizer=tokenizer, runner_factory=runner_factory, max_num_seqs=2
        )
        await engine.start()
        try:
            app = create_app(engine)
            app.freeze()
            path = "/v1/chat/completions" if chat else "/v1/completions"
            request = make_mocked_request("POST", path, app=app)
            body = dict(model="rwkv7", n=3, max_tokens=40, stop_on_repetition=True)
            body.update(
                {"messages": [{"role": "user", "content": "hi"}]}
                if chat
                else {"prompt": [1]}
            )
            request._read_bytes = json.dumps(body).encode()
            response = await app._handle(request)
            assert response.status == 200
            data = json.loads(response.text)
            assert data["usage"]["completion_tokens"] == 66
            for choice in data["choices"]:
                text = choice["message"]["content"] if chat else choice["text"]
                assert text == "b" * 22 and choice["finish_reason"] == "stop"
        finally:
            await engine.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "slots,cached",
    [(4, None), (2, None), (1, None), (2, b" t"), (2, b" the suffix")],
)
def test_shared_prefill_state_logits_and_sampling(
    slots, cached, tmp_path, tokenizer, monkeypatch
):
    import torch

    from jrwkv.cache import BlockPool
    from jrwkv.model import RwkvStateLayer
    from jrwkv.request import Request, SharedPrefill
    from jrwkv.runner import GPUModelRunner, rapid_sampling
    from jrwkv.scheduler import Scheduler

    scheduler = Scheduler(slots, max_num_batched_tokens=4, prefill_chunk_size=1)
    group = SharedPrefill(4)
    prompt = tokenizer.encode(" the suffix")
    choices = [
        Request(
            str(i),
            prompt,
            SamplingParams(seed=42 + i, max_tokens=2),
            shared_prefill=group,
        )
        for i in range(4)
    ]
    for request in choices:
        scheduler.add_request(request)

    # Exercise the real slot layout, runner and sampler dispatch on CPU.
    prototype = SimpleNamespace(
        attention=[torch.empty(1, 1)],
        channel=[torch.empty(1, 1)],
        wkv=[torch.empty(1, 1, 1, 1)],
    )
    native = SimpleNamespace(
        initial_state=lambda _: prototype, weight=lambda _: torch.empty(128, 1)
    )
    state = RwkvStateLayer(native, slots)
    pool = BlockPool(tmp_path / "cache", int(cached is not None), tokenizer)
    prefix = [byte + 1 for byte in cached or b""]
    if prefix:
        state.storage[0, :-128].fill_(sum(prefix))
        pool.store(prefix, 0, state)
    resumed = pool.resume_tokens(prompt, prefix) if prefix else prompt
    prefilled, packed = [], []
    pack_slot = state.pack_slot

    def pack(slot):
        packed.append(slot)
        return pack_slot(slot)

    def model(tokens, indices, state):
        for row, slot in zip(tokens.tolist(), indices.tolist()):
            if state.last_penalty[slot, 0] == 0:
                prefilled.extend(row)
            else:
                assert row == [state.last_penalty[slot, 0].item()]
            state.storage[slot, :-128] += sum(row)

    def sample_rows(logits, penalties, rng, parameters, active):
        tokens = rng[:, 0] + 56
        expected = sum(resumed) + penalties[:, 0]
        assert torch.equal(logits[:, 0], expected)
        assert torch.equal(penalties[:, 0] != 0, rng[:, 1] != 0)
        penalties[:, 0] = tokens
        rng[:, 1] += 1
        # The source stops immediately, freeing its slot for another choice.
        return torch.where(tokens == 98, 0, tokens)

    monkeypatch.setattr(state, "pack_slot", pack)
    monkeypatch.setattr(
        rapid_sampling, "create_rng", lambda seed, n: torch.tensor([seed, 0])
    )
    monkeypatch.setattr(rapid_sampling, "sample_rows", sample_rows)
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.device, runner.graphs, runner.vocab_size = "cpu", {}, 128
    runner.model, runner.state, runner.prefix_cache = model, state, pool
    runner.prefill_limit = scheduler.prefill_limit
    runner.penalties = state.last_penalty
    runner.parameters = torch.empty(slots, 6)
    runner.sampling_states = torch.empty(slots, 2, dtype=torch.int64)
    while scheduler.requests:
        runner.add_requests(scheduler.admit())
        for prefill in (True, False):
            batch = scheduler.schedule(prefill)
            sampled = runner.execute_model(batch)
            if prefill and not sampled:
                # Padded graph rows may advance any currently unused RNG.
                runner.sampling_states.fill_(-1)
            for i in batch.sample_indices:
                request = batch.requests[i]
                if not request.output_token_ids:
                    assert (state.storage[request.slot, :-128] == sum(resumed)).all()
            scheduler.update(batch, sampled, {0})
    assert prefilled == resumed[len(prefix) :]
    assert [r.output_token_ids for r in choices] == [
        [0],
        [99, 99],
        [100, 100],
        [101, 101],
    ]
    assert all(
        r.prompt_token_ids == resumed and r.prompt_tokens == len(prompt)
        for r in choices
    )
    assert group.remaining == 0 and group.snapshot is None
    if not cached:
        assert len(packed) == int(slots < len(choices))
        assert not pool.directory.exists()


@pytest.mark.parametrize("final_only", [False, True])
@pytest.mark.parametrize("stops", [(), ("xy",)])
def test_batch_192_output_delivery(tokenizer, runner_factory, final_only, stops):
    # UTF-8 spans three steps. A string stop spans two more, otherwise EOS
    # finishes the choice without adding its token to the decoded text.
    tokens = [b + 1 for b in "你xy".encode()] + [0]
    deliveries = []

    class Runner(runner_factory):
        def execute_model(self, batch):
            return [tokens[len(r.output_token_ids)] for r in batch.requests]

    class Engine(AsyncLLM):
        def _deliver_batch(self, outputs):
            deliveries.append(len(outputs))
            super()._deliver_batch(outputs)

    async def run():
        engine = Engine(
            "unused", tokenizer=tokenizer, runner_factory=Runner, max_num_seqs=192
        )
        await engine.start()
        try:
            outputs = [[] for _ in range(192)]
            async for index, result in generate_choices(
                engine,
                [1],
                SamplingParams(max_tokens=10, stop=stops),
                "batch",
                192,
                final_only=final_only,
            ):
                outputs[index].append(result)
            count = 5 if stops else 6
            steps = 1 if final_only else count
            assert deliveries == [192] * steps
            for items in outputs:
                assert len(items) == steps
                assert "".join(r.text for r in items) == ("你" if stops else "你xy")
                assert items[-1].finish_reason == "stop"
                assert items[-1].completion_tokens == count
            assert engine.completed == 192
            assert engine.generated_tokens == 192 * count
            assert not engine.requests
        finally:
            await engine.close()

    asyncio.run(run())


def test_cancel_before_first_final_output_frees_every_choice(tokenizer, runner_factory):
    import threading

    started, release = threading.Event(), threading.Event()

    class Runner(runner_factory):
        def execute_model(self, batch):
            started.set()
            assert release.wait(5)
            return super().execute_model(batch)

    async def run():
        engine = AsyncLLM(
            "unused", tokenizer=tokenizer, runner_factory=Runner, max_num_seqs=2
        )
        await engine.start()
        try:
            stream = generate_choices(
                engine, [1], SamplingParams(), "pending", 5, final_only=True
            )
            first = asyncio.create_task(anext(stream))
            assert await asyncio.to_thread(started.wait, 5)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            assert not engine.requests
            release.set()
            results = [
                item
                async for item in engine.generate([2], SamplingParams(max_tokens=1))
            ]
            assert results[-1].finish_reason == "length"
            assert not engine.scheduler.requests
            assert sorted(engine.scheduler.free) == [0, 1]
        finally:
            release.set()
            await engine.close()

    asyncio.run(run())
