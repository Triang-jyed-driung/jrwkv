# SPDX-License-Identifier: Apache-2.0
"""Small OpenAI text completion surface served by aiohttp."""

import asyncio
import hmac
import json
import logging
import time
import uuid
from contextlib import aclosing
from dataclasses import fields as dataclass_fields
from dataclasses import replace

from aiohttp import web

from jrwkv.io import Parser
from jrwkv.sampling_params import SamplingParams

logger = logging.getLogger(__name__)


def supported_fields(values, fields, context):
    if not isinstance(values, dict):
        raise ValueError(f"{context} must be a JSON object")
    unknown = set(values) - fields
    if unknown:
        logger.warning("Ignoring unsupported %s fields: %s", context, sorted(unknown))
    return {key: value for key, value in values.items() if key in fields}


def error_response(message, status=400, *, code=None):
    return web.json_response(
        {
            "error": {
                "message": message,
                "type": "invalid_request_error" if status < 500 else "server_error",
                "param": None,
                "code": code,
            }
        },
        status=status,
    )


async def generate_choices(
    engine, prompt, params, identifier, count, *, final_only=False
):
    choices = [
        (
            f"{identifier}-{i}",
            replace(params, seed=(params.seed + i) % 2**63)
            if params.seed is not None
            else params,
        )
        for i in range(count)
    ]
    if hasattr(engine, "stream_choices"):
        # The event loop already knows which choice has data. Avoid scheduling
        # a task and waiting for it to finish for every generated token.
        ready = asyncio.Queue() if count > 1 else None
        async with engine.stream_choices(
            prompt, choices, final_only=final_only, ready=ready
        ) as streams:
            remaining = count
            while remaining:
                index = await ready.get() if ready is not None else 0
                result = await anext(streams[index])
                yield index, result
                if result.finish_reason:
                    remaining -= 1
                    await streams[index].aclose()
        return

    # Compatibility for engines exposing only generate().
    generators = [engine.generate(prompt, p, name) for name, p in choices]
    async with aclosing(merge_streams(generators)) as merged:
        async for item in merged:
            yield item


async def merge_streams(generators):
    pending = {asyncio.create_task(anext(g)): i for i, g in enumerate(generators)}
    try:
        while pending:
            done, _ = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            ready = [(pending.pop(task), task.result()) for task in done]
            for index, result in ready:
                yield index, result
                if result.finish_reason:
                    await generators[index].aclose()
                else:
                    pending[asyncio.create_task(anext(generators[index]))] = index
    finally:
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        await asyncio.gather(*(g.aclose() for g in generators))


def create_app(engine, served_model_name="rwkv7", api_key=None):
    @web.middleware
    async def errors(request, handler):
        if api_key and request.path != "/health":
            auth = request.headers.get("Authorization", "")
            if not hmac.compare_digest(auth, "Bearer " + api_key):
                return error_response("Invalid API key", 401, code="invalid_api_key")
        try:
            if request.query:
                logger.warning("Ignoring query parameters: %s", sorted(request.query))
            return await handler(request)
        except (ValueError, TypeError, KeyError) as error:
            return error_response(str(error))
        except OverflowError as error:
            return error_response(str(error), 429, code="rate_limit_exceeded")
        except RuntimeError:
            return error_response("Inference engine unavailable", 503)

    app = web.Application(middlewares=[errors], client_max_size=1024 * 1024)

    async def health(request):
        return web.json_response(
            {
                "status": "ok"
                if not engine.error and not engine.closed
                else "unavailable"
            },
            status=200 if not engine.error and not engine.closed else 503,
        )

    async def models(request):
        return web.json_response(
            {
                "object": "list",
                "data": [
                    {
                        "id": served_model_name,
                        "object": "model",
                        "created": 0,
                        "owned_by": "jrwkv",
                    }
                ],
            }
        )

    async def metrics(request):
        text = (
            f"jrwkv_requests_active {len(engine.requests)}\n"
            f"jrwkv_requests_completed_total {engine.completed}\n"
            f"jrwkv_output_tokens_total {engine.generated_tokens}\n"
        )
        return web.Response(text=text, content_type="text/plain")

    async def tokenize(request):
        body = supported_fields(await request.json(), {"prompt"}, "tokenize")
        if not isinstance(body.get("prompt"), str):
            raise ValueError("prompt must be a string")
        tokens = await asyncio.to_thread(engine.tokenizer.encode, body["prompt"])
        return web.json_response(
            {
                "tokens": tokens,
                "count": len(tokens),
                "max_model_len": engine.max_model_len,
            }
        )

    async def completion(request):
        body = await request.json()
        chat = request.path == "/v1/chat/completions"
        sampling_fields = {f.name for f in dataclass_fields(SamplingParams)}
        fields = sampling_fields | {"model", "n", "stream", "stream_options", "user"}
        fields |= (
            {
                "messages",
                "max_completion_tokens",
                "tools",
                "tool_choice",
                "chat_template_kwargs",
            }
            if chat
            else {"prompt"}
        )
        body = supported_fields(body, fields, "request")
        if "model" not in body:
            raise ValueError("model is required")
        if body.get("model") != served_model_name:
            return error_response("Unknown model", 404, code="model_not_found")
        count = 1 if body.get("n") is None else body["n"]
        if type(count) is not int or not 1 <= count <= engine.scheduler.max_queue_size:
            raise ValueError(
                f"n must be an integer in [1, {engine.scheduler.max_queue_size}]"
            )
        if len(engine.requests) + count > engine.scheduler.max_queue_size:
            raise OverflowError("Not enough request capacity for n choices")
        streaming = False if body.get("stream") is None else body["stream"]
        if type(streaming) is not bool:
            raise ValueError("stream must be boolean")
        options = supported_fields(
            {} if body.get("stream_options") is None else body["stream_options"],
            {"include_usage"},
            "stream_options",
        )
        if type(options.get("include_usage", False)) is not bool:
            raise ValueError("include_usage must be boolean")
        if options and not streaming:
            logger.warning("Ignoring stream_options because stream is disabled")
            options = {}
        tools = body.get("tools")
        fake = False
        if chat:
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                raise ValueError("messages must be a nonempty array")
            messages = [
                supported_fields(
                    message,
                    {
                        "role",
                        "content",
                        "reasoning",
                        "name",
                        "tool_calls",
                        "tool_call_id",
                    },
                    "message",
                )
                for message in messages
            ]
            for message in messages:
                if message.get("role") not in (
                    "system",
                    "developer",
                    "user",
                    "assistant",
                    "tool",
                ):
                    raise ValueError("Invalid message role")
                content = message.get("content")
                if isinstance(content, list):
                    if any(
                        not isinstance(part, dict)
                        or part.get("type") != "text"
                        or not isinstance(part.get("text"), str)
                        for part in content
                    ):
                        raise ValueError("Only text message content is supported")
                    message["content"] = "".join(part["text"] for part in content)
                if message.get("content") is not None and not isinstance(
                    message["content"], str
                ):
                    raise ValueError("Only text message content is supported")
                if message.get("reasoning") is not None and not isinstance(
                    message["reasoning"], str
                ):
                    raise ValueError("reasoning must be a string or null")
            if tools is not None:
                if not isinstance(tools, list) or any(
                    not isinstance(t, dict)
                    or t.get("type") != "function"
                    or not isinstance(t.get("function"), dict)
                    or not isinstance(t["function"].get("name"), str)
                    for t in tools
                ):
                    raise ValueError("tools must contain function definitions")
                tools = [
                    supported_fields(t, {"type", "function"}, "tool") for t in tools
                ]
                for tool in tools:
                    tool["function"] = supported_fields(
                        tool["function"],
                        {"name", "description", "parameters"},
                        "tool function",
                    )
            choice = body.get("tool_choice")
            if choice not in (None, "auto", "none"):
                logger.warning("Ignoring unsupported tool_choice; using auto")
            if choice == "none":
                tools = None
            kwargs = supported_fields(
                {}
                if body.get("chat_template_kwargs") is None
                else body["chat_template_kwargs"],
                {"fake_cot_mode", "thinking_mode"},
                "chat_template_kwargs",
            )
            if type(kwargs.get("fake_cot_mode", False)) is not bool:
                raise ValueError("fake_cot_mode must be boolean")
            fake = kwargs.get("fake_cot_mode", False)
            prompt, output_rules = await asyncio.to_thread(
                engine.tokenizer.prepare_chat,
                messages,
                tools=tools,
                fake_cot_mode=fake,
                thinking_mode=kwargs.get("thinking_mode", "fake"),
            )
        else:
            prompt = body.get("prompt")
            if not isinstance(prompt, (str, list)) or (
                isinstance(prompt, list)
                and any(type(token) is not int for token in prompt)
            ):
                raise ValueError("prompt must be a string or one array of token IDs")
        params = {key: value for key, value in body.items() if key in sampling_fields}
        if chat and body.get("max_completion_tokens") is not None:
            if body.get("max_tokens") is not None:
                logger.warning("Ignoring max_tokens in favor of max_completion_tokens")
            params["max_tokens"] = body["max_completion_tokens"]
        if params.get("max_tokens") is None:
            params["max_tokens"] = 128 if chat else 16
        params = engine.tokenizer.sampling_params(
            params, tools=tools, fake_cot_mode=fake
        )
        if isinstance(prompt, str):
            prompt = await asyncio.to_thread(engine.tokenizer.encode, prompt)
        identifier = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex
        created = int(time.time())
        generator = generate_choices(
            engine, prompt, params, identifier, count, final_only=not streaming
        )
        parsers = [Parser(output_rules) for _ in range(count)] if chat else []
        base = {
            "id": identifier,
            "object": "chat.completion.chunk"
            if chat and streaming
            else "chat.completion"
            if chat
            else "text_completion",
            "created": created,
            "model": served_model_name,
        }
        response = None

        async def send(value):
            await response.write(
                ("data: " + json.dumps(value, ensure_ascii=False) + "\n\n").encode()
            )

        try:
            first = await anext(generator)
            if streaming:
                response = web.StreamResponse(
                    headers={
                        "Content-Type": "text/event-stream",
                        "Cache-Control": "no-cache",
                        "X-Accel-Buffering": "no",
                    }
                )
                await response.prepare(request)
                if chat:
                    await send(
                        {
                            **base,
                            "choices": [
                                {
                                    "index": i,
                                    "delta": {"role": "assistant", "content": ""},
                                    "finish_reason": None,
                                }
                                for i in range(count)
                            ],
                            "usage": None,
                        }
                    )
            choices = [
                {
                    "index": i,
                    "finish_reason": None,
                    **(
                        {"message": {"role": "assistant", "content": ""}}
                        if chat
                        else {"text": "", "logprobs": None}
                    ),
                }
                for i in range(count)
            ]
            totals = [0] * count
            index, result = first
            while True:
                delta = (
                    parsers[index].parse_delta(result.text, bool(result.finish_reason))
                    if chat
                    else None
                )
                reason = (
                    "tool_calls"
                    if delta and "tool_calls" in delta
                    else result.finish_reason
                )
                totals[index] = result.completion_tokens
                choices[index]["finish_reason"] = reason
                if streaming:
                    if chat:
                        if "tool_calls" in delta:
                            delta["tool_calls"] = [
                                {"index": i, **call}
                                for i, call in enumerate(delta["tool_calls"])
                            ]
                        choice = {
                            "index": index,
                            "delta": delta,
                            "finish_reason": reason,
                        }
                    else:
                        choice = {
                            "index": index,
                            "text": result.text,
                            "logprobs": None,
                            "finish_reason": reason,
                        }
                    await send({**base, "choices": [choice], "usage": None})
                elif chat:
                    message = choices[index]["message"]
                    for key, value in delta.items():
                        if key == "tool_calls":
                            message[key] = value
                        else:
                            message[key] = message.get(key, "") + value
                else:
                    choices[index]["text"] += result.text
                try:
                    index, result = await anext(generator)
                except StopAsyncIteration:
                    break
            completion_tokens = sum(totals)
            usage = {
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": result.prompt_tokens + completion_tokens,
            }
            if streaming:
                if options.get("include_usage"):
                    await send({**base, "choices": [], "usage": usage})
                await response.write(b"data: [DONE]\n\n")
                await response.write_eof()
                return response
            return web.json_response({**base, "choices": choices, "usage": usage})
        except (ConnectionError, asyncio.CancelledError):
            raise
        except Exception:
            logging.getLogger(__name__).exception("Completion failed")
            if response is None:
                raise
            await send(
                {
                    "error": {
                        "message": "Generation failed",
                        "type": "server_error",
                        "code": None,
                    }
                }
            )
            await response.write(b"data: [DONE]\n\n")
            return response
        finally:
            await generator.aclose()

    app.router.add_get("/health", health)
    app.router.add_get("/v1/models", models)
    app.router.add_get("/metrics", metrics)
    app.router.add_post("/tokenize", tokenize)
    app.router.add_post("/v1/completions", completion)
    app.router.add_post("/v1/chat/completions", completion)
    return app
