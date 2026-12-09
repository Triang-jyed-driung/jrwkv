# SPDX-License-Identifier: Apache-2.0
"""Small OpenAI text completion surface served by aiohttp."""

import asyncio
import hmac
import json
import logging
import re
import time
import uuid
from dataclasses import replace

from aiohttp import web

from jrwkv.sampling_params import SAMPLING_FIELDS

logger = logging.getLogger(__name__)


def supported_fields(values, fields, context):
    if not isinstance(values, dict):
        raise ValueError(f"{context} must be a JSON object")
    unknown = set(values) - fields
    if unknown:
        logger.warning("Ignoring unsupported %s fields: %s", context, sorted(unknown))
    return {key: value for key, value in values.items() if key in fields}


class Parser:
    def __init__(self, *, thinking=False, tools=False, prompt=""):
        self.mode = "reasoning" if thinking or prompt.endswith("<think>") else "content"
        self.tools = tools
        self.pending = next(
            (tag for tag in ("<think", "</think") if prompt.endswith(tag)), ""
        )
        self.markers = ("<think>", "</think>", "<tool_call>", "**Tool Call:**")

    def parse_delta(self, text, finished=False):
        self.pending += text
        result = {"content": "", "reasoning": ""}
        while self.mode != "tool":
            matches = [
                (index, marker)
                for marker in self.markers
                if (index := self.pending.find(marker)) >= 0
            ]
            if not matches:
                hold = (
                    0
                    if finished
                    else max(
                        (
                            length
                            for marker in self.markers
                            for length in range(
                                1, min(len(marker), len(self.pending) + 1)
                            )
                            if self.pending.endswith(marker[:length])
                        ),
                        default=0,
                    )
                )
                length = max(0, len(self.pending) - hold)
                result[self.mode] += self.pending[:length]
                self.pending = self.pending[length:]
                break
            index, marker = min(matches)
            result[self.mode] += self.pending[:index]
            self.pending = self.pending[index + len(marker) :]
            if marker == "<think>":
                self.mode = "reasoning"
            elif marker == "</think>":
                self.mode = "content"
            elif self.tools:
                self.mode = "tool"
                self.pending = marker + self.pending
            else:
                result[self.mode] += marker
        if finished and self.mode == "tool":
            calls = []
            payloads = re.findall(
                r"<tool_call>(.*?)</tool_call>|```(?:json)?\s*(.*?)```",
                self.pending,
                re.DOTALL,
            )
            try:
                for pair in payloads:
                    value = json.loads(next(part for part in pair if part))
                    values = value if isinstance(value, list) else [value]
                    for value in values:
                        if not isinstance(value.get("name"), str) or not isinstance(
                            value.get("arguments", {}), (dict, str)
                        ):
                            raise ValueError("Invalid tool call")
                        arguments = value.get("arguments", {})
                        calls.append(
                            {
                                "id": "call_" + uuid.uuid4().hex,
                                "type": "function",
                                "function": {
                                    "name": value["name"],
                                    "arguments": arguments
                                    if isinstance(arguments, str)
                                    else json.dumps(arguments, ensure_ascii=False),
                                },
                            }
                        )
            except (ValueError, AttributeError, TypeError, StopIteration):
                calls = []
            if calls:
                result["tool_calls"] = calls
            else:
                result["content"] += self.pending
            self.pending = ""
        return {key: value for key, value in result.items() if value}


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


async def generate_choices(engine, prompt, params, identifier, count):
    generators = [
        engine.generate(
            prompt,
            replace(params, seed=(params.seed + i) % 2**63)
            if params.seed is not None
            else params,
            f"{identifier}-{i}",
        )
        for i in range(count)
    ]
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
        fields = set(SAMPLING_FIELDS) | {
            "model",
            "n",
            "max_tokens",
            "seed",
            "stop",
            "stop_token_ids",
            "ignore_eos",
            "stop_on_repetition",
            "stream",
            "stream_options",
            "user",
        }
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
                    {"role", "content", "name", "tool_calls", "tool_call_id"},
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
                {"fake_cot_mode"},
                "chat_template_kwargs",
            )
            if type(kwargs.get("fake_cot_mode", False)) is not bool:
                raise ValueError("fake_cot_mode must be boolean")
            fake = kwargs.get("fake_cot_mode", False)
            prompt = await asyncio.to_thread(
                engine.tokenizer.apply_chat_template,
                messages,
                tools=tools,
                fake_cot_mode=fake,
            )
        else:
            prompt = body.get("prompt")
            if not isinstance(prompt, (str, list)) or (
                isinstance(prompt, list)
                and any(type(token) is not int for token in prompt)
            ):
                raise ValueError("prompt must be a string or one array of token IDs")
        params = {
            key: value
            for key, value in body.items()
            if key
            in set(SAMPLING_FIELDS)
            | {
                "max_tokens",
                "seed",
                "stop",
                "stop_token_ids",
                "ignore_eos",
                "stop_on_repetition",
            }
        }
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
        generator = generate_choices(engine, prompt, params, identifier, count)
        prompt_text = engine.tokenizer.decode(prompt) if chat else ""
        parsers = [Parser(prompt=prompt_text, tools=bool(tools)) for _ in range(count)]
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
                usage = {
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": sum(totals),
                    "total_tokens": result.prompt_tokens + sum(totals),
                }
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
