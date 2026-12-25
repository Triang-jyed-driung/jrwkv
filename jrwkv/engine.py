# SPDX-License-Identifier: Apache-2.0
"""One worker owns CUDA execution, incremental decoding and stop decisions."""

import asyncio
import logging
import queue
import threading
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from os import PathLike

from jrwkv.io import IncrementalDetokenizer, RequestOutput, RwkvTokenizer
from jrwkv.request import Request, SharedPrefill
from jrwkv.scheduler import Scheduler

logger = logging.getLogger(__name__)


@dataclass
class OutputProcessor:
    queue: asyncio.Queue
    decoder: IncrementalDetokenizer
    parts: list[str] | None = None
    ready: asyncio.Queue | None = None
    index: int = 0
    closed: bool = False


class AsyncLLM:
    def __init__(
        self,
        model,
        *,
        max_num_seqs=64,
        max_num_batched_tokens=4096,
        prefill_chunk_size=4096,
        max_model_len=16384,
        max_queue_size=1024,
        tokenizer=None,
        runner_factory=None,
        **runner_options,
    ):
        if type(max_model_len) is not int or max_model_len < 2:
            raise ValueError("max_model_len must be an integer >= 2")
        if isinstance(max_num_seqs, (list, tuple)):
            if not max_num_seqs or any(
                type(n) is not int or n < 1 for n in max_num_seqs
            ):
                raise ValueError("Graph sizes must be positive integers")
            runner_options["graph_sizes"] = sorted(set(max_num_seqs))
            max_num_seqs = max(max_num_seqs)
        self.model = model
        self.tokenizer = (
            RwkvTokenizer(tokenizer or model)
            if tokenizer is None or isinstance(tokenizer, (str, PathLike))
            else tokenizer
        )
        self.scheduler = Scheduler(
            max_num_seqs, max_num_batched_tokens, prefill_chunk_size, max_queue_size
        )
        self.max_model_len = max_model_len
        self.runner_options = dict(max_num_seqs=max_num_seqs, **runner_options)
        self.runner_factory = runner_factory
        self.commands = queue.Queue()
        self.requests = {}
        self.error = None
        self.closed = False
        self.started = False
        self.completed = 0
        self.generated_tokens = 0
        self.updating = False

    async def start(self):
        if self.started or self.closed:
            raise RuntimeError("Engine has already been started or closed")
        self.started = True
        self.loop = asyncio.get_running_loop()
        self.ready = self.loop.create_future()
        self.idle = asyncio.Event()
        self.idle.set()
        self.update_lock = asyncio.Lock()
        self.worker_thread = threading.Thread(
            target=self._worker, name="jrwkv-gpu", daemon=True
        )
        self.worker_thread.start()
        try:
            await self.ready
        except BaseException:
            await self.close()
            raise
        return self

    def _ready(self, error=None):
        if not self.ready.done():
            if error:
                self.ready.set_exception(error)
            else:
                self.ready.set_result(None)

    def _deliver(self, request, value):
        state = request.output
        if state.closed:
            return
        if state.queue.full():
            while not state.queue.empty():
                state.queue.get_nowait()
            value = RuntimeError("Client is consuming output too slowly")
            self.commands.put(("cancel", request))
        state.queue.put_nowait(value)
        if state.ready is not None:
            state.ready.put_nowait(state.index)
        if isinstance(value, BaseException) or value.finish_reason:
            state.closed = True
            if not isinstance(value, BaseException):
                self.completed += 1
                self.generated_tokens += value.completion_tokens

    def _deliver_batch(self, outputs):
        for request, value in outputs:
            self._deliver(request, value)

    def _fail(self, error):
        self.error = error
        self._ready(error)
        for request in list(self.requests.values()):
            self._deliver(request, error)

    def _worker(self):
        runner = None
        try:
            factory = self.runner_factory
            if factory is None:
                from jrwkv.runner import GPUModelRunner

                factory = GPUModelRunner
            runner = factory(
                self.model,
                vocab_size=self.tokenizer.vocab_size,
                tokenizer=self.tokenizer,
                prefill_limit=self.scheduler.prefill_limit,
                **self.runner_options,
            )
            self.loop.call_soon_threadsafe(self._ready)
            while True:
                commands = []
                if not self.scheduler.requests:
                    commands.append(self.commands.get())
                while True:
                    try:
                        commands.append(self.commands.get_nowait())
                    except queue.Empty:
                        break
                for action, value in commands:
                    if action == "close":
                        return
                    if action == "cancel":
                        if self.scheduler.requests.get(value.request_id) is value:
                            self.scheduler.finish(value.request_id)
                    elif action == "reload":
                        path, future = value
                        try:
                            runner.reload_weights(path)
                        except Exception as error:
                            self.error = error
                            self.loop.call_soon_threadsafe(future.set_exception, error)
                            raise
                        self.loop.call_soon_threadsafe(future.set_result, None)
                    else:
                        for request in value:
                            try:
                                self.scheduler.add_request(request)
                            except (ValueError, OverflowError) as error:
                                self.loop.call_soon_threadsafe(
                                    self._deliver, request, error
                                )
                runner.add_requests(self.scheduler.admit())
                for prefill in (True, False):
                    part = self.scheduler.schedule(prefill)
                    if not part.requests:
                        continue
                    sampled = runner.execute_model(part)
                    outputs = []
                    for result in self.scheduler.update(
                        part, sampled, self.tokenizer.eos_token_ids
                    ):
                        self._process_output(result, outputs)
                    if outputs:
                        self.loop.call_soon_threadsafe(self._deliver_batch, outputs)
        except Exception as error:
            self.error = error
            logger.exception("Model worker failed")
            self.loop.call_soon_threadsafe(self._fail, error)
        finally:
            for request_id in list(self.scheduler.requests):
                self.scheduler.finish(request_id)
            if runner is not None and hasattr(runner, "close"):
                runner.close()

    def _process_output(self, item, outputs):
        request, token, reason, skip = item
        state = request.output
        decoder = state.decoder
        if decoder.finished or state.closed:
            self.scheduler.finish(request.request_id)
            return
        try:
            if state.parts is not None and decoder.matcher is None:
                # Token stops are already resolved. Decode once at completion.
                if not reason:
                    return
                ids = request.output_token_ids
                text = self.tokenizer.decode_bytes(ids[:-1] if skip else ids).decode(
                    "utf-8", errors="replace"
                )
            else:
                text, reason = decoder.update(token, reason, skip)
                if reason:
                    self.scheduler.finish(request.request_id)
                if state.parts is not None:
                    if text:
                        state.parts.append(text)
                    if not reason:
                        return
                    text = "".join(state.parts)
                    state.parts.clear()
            value = RequestOutput(
                request.request_id,
                text,
                token,
                request.prompt_tokens,
                len(request.output_token_ids),
                reason,
            )
        except Exception as error:
            self.scheduler.finish(request.request_id)
            decoder.finished = True
            value = error
        outputs.append((request, value))

    async def generate(self, prompt, sampling_params=None, request_id=None):
        choices = [(request_id or uuid.uuid4().hex, sampling_params)]
        async with self.stream_choices(prompt, choices) as streams:
            async for result in streams[0]:
                yield result

    @asynccontextmanager
    async def stream_choices(self, prompt, choices, *, final_only=False, ready=None):
        """Submit all choices together so the worker sees the full group at once."""
        if not self.started or self.closed or not self.ready.done() or self.error:
            raise RuntimeError("Engine is not ready") from self.error
        if self.updating:
            raise RuntimeError("Model weights are being updated")
        if not choices:
            raise ValueError("At least one choice is required")
        tokens = (
            await asyncio.to_thread(self.tokenizer.encode, prompt)
            if isinstance(prompt, str)
            else list(prompt)
        )
        if any(
            type(token) is not int or not 0 <= token < self.tokenizer.vocab_size
            for token in tokens
        ):
            raise ValueError("Prompt contains an invalid token ID")
        if len(self.requests) + len(choices) > self.scheduler.max_queue_size:
            raise OverflowError("Request queue is full")
        group = SharedPrefill(len(choices)) if len(choices) > 1 else None
        requests = {}
        for index, (request_id, sampling_params) in enumerate(choices):
            if request_id in self.requests or request_id in requests:
                raise ValueError("Duplicate request ID")
            params = self.tokenizer.sampling_params(sampling_params or {})
            if not tokens or len(tokens) + params.max_tokens > self.max_model_len:
                raise ValueError(
                    "Prompt is empty or prompt + max_tokens exceeds max_model_len"
                )
            if any(t >= self.tokenizer.vocab_size for t in params.stop_token_ids):
                raise ValueError("stop_token_ids contains an invalid token ID")
            requests[request_id] = Request(
                request_id,
                tokens,
                params,
                OutputProcessor(
                    asyncio.Queue(maxsize=256),
                    IncrementalDetokenizer(self.tokenizer, params.stop),
                    parts=[] if final_only else None,
                    ready=ready,
                    index=index,
                ),
                max_prompt_tokens=self.max_model_len - params.max_tokens,
                shared_prefill=group,
            )
        if self.updating or self.closed or self.error:
            raise RuntimeError("Engine is not accepting requests")
        self.requests.update(requests)
        self.idle.clear()
        self.commands.put(("add", tuple(requests.values())))
        try:
            yield [self._outputs(request) for request in requests.values()]
        finally:
            for request in requests.values():
                self._cancel(request)

    async def _outputs(self, request):
        try:
            while True:
                result = await request.output.queue.get()
                if isinstance(result, BaseException):
                    raise result
                yield result
                if result.finish_reason:
                    break
        finally:
            self._cancel(request)

    def _cancel(self, request):
        if self.requests.get(request.request_id) is request:
            if not request.output.closed:
                request.output.closed = True
                self.commands.put(("cancel", request))
            del self.requests[request.request_id]
            if not self.requests:
                self.idle.set()

    async def reload_weights(self, path):
        """Drain requests and replace weights in place, preserving captured graphs.

        A failed update makes the engine unavailable; restart from a valid model.
        """
        if not self.started or self.closed or self.error:
            raise RuntimeError("Engine is not ready")
        async with self.update_lock:
            self.updating = True
            try:
                await self.idle.wait()
                if self.closed or self.error:
                    raise RuntimeError("Engine is not ready")
                future = self.loop.create_future()
                self.commands.put(("reload", (path, future)))
                try:
                    await asyncio.shield(future)
                except asyncio.CancelledError:
                    # A submitted GPU mutation must finish before admission resumes.
                    await future
                    raise
            finally:
                self.updating = False

    async def close(self):
        if self.closed:
            return
        self.closed = True
        for request in list(self.requests.values()):
            self._deliver(request, RuntimeError("Engine is shutting down"))
        if self.started:
            self.commands.put(("close", None))
            await asyncio.to_thread(self.worker_thread.join)
