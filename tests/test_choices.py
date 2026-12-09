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
    class Runner(runner_factory):
        def execute_model(self, batch):
            super().execute_model(batch)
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
