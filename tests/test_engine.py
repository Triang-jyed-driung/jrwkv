# SPDX-License-Identifier: Apache-2.0
import asyncio

import pytest

from jrwkv.engine import AsyncLLM
from jrwkv.sampling_params import SamplingParams


def test_explicit_graph_sizes_set_maximum_concurrency(tokenizer, runner_factory):
    engine = AsyncLLM(
        "unused",
        tokenizer=tokenizer,
        runner_factory=runner_factory,
        max_num_seqs=[4, 1, 2, 2],
    )
    assert engine.scheduler.max_num_seqs == 4
    assert engine.runner_options["max_num_seqs"] == 4
    assert engine.runner_options["graph_sizes"] == [1, 2, 4]


def test_continuous_requests_reuse_slots_without_mixing_outputs(
    tokenizer, runner_factory
):
    async def run():
        engine = AsyncLLM(
            "unused",
            tokenizer=tokenizer,
            runner_factory=runner_factory,
            max_num_seqs=2,
            max_num_batched_tokens=4,
            prefill_chunk_size=2,
        )
        await engine.start()
        try:

            async def collect(prompt):
                return [
                    part
                    async for part in engine.generate(
                        prompt, SamplingParams(max_tokens=3)
                    )
                ]

            outputs = await asyncio.wait_for(
                asyncio.gather(*(collect([1] * length) for length in [1, 7, 2, 3, 1])),
                5,
            )
            assert all(
                "".join(part.text for part in parts) == "bbb" for parts in outputs
            )
            assert [parts[-1].prompt_tokens for parts in outputs] == [1, 7, 2, 3, 1]
            assert all(parts[-1].completion_tokens == 3 for parts in outputs)
            assert engine.completed == 5
            assert not engine.requests
        finally:
            await engine.close()
        assert not engine.worker_thread.is_alive()

    asyncio.run(run())


def test_cancelled_stream_does_not_block_later_requests(tokenizer, runner_factory):
    async def run():
        engine = AsyncLLM(
            "unused", tokenizer=tokenizer, runner_factory=runner_factory, max_num_seqs=1
        )
        await engine.start()
        try:
            stream = engine.generate([1], SamplingParams(max_tokens=1000))
            await anext(stream)
            await stream.aclose()
            results = [
                part
                async for part in engine.generate([3], SamplingParams(max_tokens=2))
            ]
            assert results[-1].finish_reason == "length"
            assert results[-1].completion_tokens == 2
        finally:
            await engine.close()

    asyncio.run(run())


@pytest.mark.parametrize("stop", ["b", "bb"])
def test_decode_stop_string_finishes_before_token_limit(
    tokenizer, runner_factory, stop
):
    runner = runner_factory("unused")

    async def run():
        engine = AsyncLLM(
            "unused", tokenizer=tokenizer, runner_factory=lambda *a, **kw: runner
        )
        await engine.start()
        try:
            results = [
                part
                async for part in engine.generate(
                    [1], SamplingParams(max_tokens=100, stop=(stop,))
                )
            ]
            assert "".join(item.text for item in results) == ""
            assert results[-1].finish_reason == "stop"
            assert results[-1].completion_tokens == len(stop)
            assert len(runner.steps) == len(stop)
            assert not engine.scheduler.running
        finally:
            await engine.close()

    asyncio.run(run())


def test_worker_startup_failure_closes_threads(tokenizer):
    def fail(*args, **kwargs):
        raise RuntimeError("startup failure")

    async def run():
        engine = AsyncLLM("unused", tokenizer=tokenizer, runner_factory=fail)
        with pytest.raises(RuntimeError, match="startup failure"):
            await asyncio.wait_for(engine.start(), 3)
        assert not engine.worker_thread.is_alive()

    asyncio.run(run())


def test_worker_failure_reaches_every_inflight_stream(tokenizer, runner_factory):
    class FailingRunner(runner_factory):
        def execute_model(self, batch):
            raise RuntimeError("execution failed")

    async def run():
        engine = AsyncLLM("unused", tokenizer=tokenizer, runner_factory=FailingRunner)
        await engine.start()
        try:
            with pytest.raises(RuntimeError, match="execution failed"):
                await asyncio.wait_for(anext(engine.generate([1])), 3)
        finally:
            await engine.close()

    asyncio.run(run())


def test_weight_reload_drains_requests_and_runs_before_next_generation(
    tokenizer, runner_factory
):
    order = []

    class ReloadingRunner(runner_factory):
        def reload_weights(self, path):
            order.append(path)

        def execute_model(self, batch):
            order.append("execute")
            return super().execute_model(batch)

    async def run():
        engine = AsyncLLM("unused", tokenizer=tokenizer, runner_factory=ReloadingRunner)
        await engine.start()
        try:
            await engine.reload_weights("next-checkpoint")
            results = [
                part
                async for part in engine.generate([1], SamplingParams(max_tokens=1))
            ]
            assert results[-1].finish_reason == "length"
            assert order == ["next-checkpoint", "execute"]
        finally:
            await engine.close()

    asyncio.run(run())


def test_failed_reload_marks_engine_unavailable(tokenizer, runner_factory):
    class FailingRunner(runner_factory):
        def reload_weights(self, path):
            raise ValueError("Invalid checkpoint")

    async def run():
        engine = AsyncLLM("unused", tokenizer=tokenizer, runner_factory=FailingRunner)
        await engine.start()
        try:
            with pytest.raises(ValueError, match="Invalid checkpoint"):
                await engine.reload_weights("bad-checkpoint")
            with pytest.raises(RuntimeError, match="not ready"):
                await anext(engine.generate([1]))
        finally:
            await engine.close()

    asyncio.run(run())
