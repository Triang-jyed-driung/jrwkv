# SPDX-License-Identifier: Apache-2.0
import asyncio
import json
from types import SimpleNamespace

from aiohttp.test_utils import make_mocked_request

from jrwkv.engine import AsyncLLM
from jrwkv.server import create_app


def test_http_stream_usage_errors_and_explicit_stop(tokenizer, runner_factory, caplog):
    async def run():
        engine = AsyncLLM("unused", tokenizer=tokenizer, runner_factory=runner_factory)
        await engine.start()
        app = create_app(engine, api_key="secret")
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

        async def post(path, headers=None, json=None):
            import json as codec

            output.clear()
            request = make_mocked_request(
                "POST", path, headers=headers or {}, app=app, writer=writer
            )
            request._read_bytes = codec.dumps(json).encode()
            return await app._handle(request)

        try:
            response = await app._handle(
                make_mocked_request("GET", "/v1/models", app=app)
            )
            assert response.status == 401
            headers = {"Authorization": "Bearer secret"}
            response = await post(
                "/v1/completions",
                headers=headers,
                json={
                    "model": "rwkv7",
                    "prompt": "a",
                    "stop_token_ids": [99],
                    "max_tokens": 10,
                    "stream": True,
                    "stream_options": {"include_usage": True, "extra_stream": 1},
                },
            )
            assert response.status == 200
            text = output.decode()
            assert text.endswith("data: [DONE]\n\n")
            chunks = [
                json.loads(line[6:])
                for line in text.splitlines()
                if line.startswith("data: {")
            ]
            assert chunks[0]["choices"][0]["finish_reason"] == "stop"
            assert chunks[0]["choices"][0]["text"] == ""
            assert chunks[-1]["choices"] == []
            assert chunks[-1]["usage"] == {
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "total_tokens": 2,
            }
            assert "extra_stream" in caplog.text
            caplog.clear()
            response = await post(
                "/v1/completions",
                headers=headers,
                json={
                    "model": "rwkv7",
                    "prompt": "a",
                    "unsupported": True,
                    "n": 2,
                    "best_of": 3,
                    "echo": True,
                    "logprobs": 5,
                },
            )
            assert response.status == 200
            assert len(json.loads(response.text)["choices"]) == 2
            assert json.loads(response.text)["usage"]["completion_tokens"] == 32
            assert "unsupported" in caplog.text and "Ignoring" in caplog.text
            for path, prompt in (
                ("/v1/completions", {"prompt": "a"}),
                (
                    "/v1/chat/completions",
                    {"messages": [{"role": "user", "content": "a"}]},
                ),
            ):
                caplog.clear()
                response = await post(
                    path,
                    headers=headers,
                    json={"model": "rwkv7", "min_p": 0.1, **prompt},
                )
                assert response.status == 200
                assert "min_p" in caplog.text
            response = await post(
                "/v1/chat/completions",
                headers=headers,
                json={
                    "model": "rwkv7",
                    "messages": [{"role": "user", "content": "a", "extra_message": 1}],
                    "chat_template_kwargs": {"extra_template": 1},
                    "stream_options": {"include_usage": True},
                    "max_tokens": 10,
                    "max_completion_tokens": 2,
                },
            )
            assert response.status == 200
            body = json.loads(response.text)
            assert body["choices"][0]["message"]["content"] == "bb"
            assert body["choices"][0]["finish_reason"] == "length"
            for field in (
                "extra_message",
                "extra_template",
                "stream_options",
                "max_tokens",
            ):
                assert field in caplog.text
            response = await post(
                "/tokenize", headers=headers, json={"prompt": "a", "extra_tokenize": 1}
            )
            assert response.status == 200 and json.loads(response.text)["tokens"] == [
                98
            ]
            assert "extra_tokenize" in caplog.text
            response = await app._handle(
                make_mocked_request("GET", "/health?extra_query=1", app=app)
            )
            assert response.status == 200 and "extra_query" in caplog.text
            tokenizer.defaults["tools"] = tokenizer.defaults["default"]
            response = await post(
                "/v1/chat/completions",
                headers=headers,
                json={
                    "model": "rwkv7",
                    "messages": [{"role": "user", "content": "a"}],
                    "tools": [
                        {
                            "type": "function",
                            "extra_tool": 1,
                            "function": {"name": "lookup", "strict": True},
                        }
                    ],
                    "tool_choice": "required",
                    "max_tokens": 1,
                },
            )
            assert response.status == 200
            for field in ("extra_tool", "strict", "tool_choice"):
                assert field in caplog.text
            for path, payload in (
                ("/v1/completions", {"prompt": "a"}),
                ("/v1/completions", {"model": "rwkv7"}),
                (
                    "/v1/completions",
                    {"model": "rwkv7", "prompt": "a", "temperature": -1},
                ),
                ("/v1/completions", {"model": "rwkv7", "prompt": "a", "stream": "yes"}),
                ("/v1/chat/completions", {"model": "rwkv7"}),
                ("/tokenize", {}),
            ):
                response = await post(path, headers=headers, json=payload)
                assert response.status == 400
        finally:
            await engine.close()

    asyncio.run(run())


def test_chat_accepts_text_blocks_and_rejects_nontext(tokenizer, runner_factory):
    async def run():
        engine = AsyncLLM("unused", tokenizer=tokenizer, runner_factory=runner_factory)
        await engine.start()
        app = create_app(engine)
        app.freeze()
        try:
            for content, status in [
                ([{"type": "text", "text": "你"}, {"type": "text", "text": "好"}], 200),
                ([{"type": "image_url", "image_url": {"url": "x"}}], 400),
                ([{"type": "text", "text": 1}], 400),
            ]:
                request = make_mocked_request("POST", "/v1/chat/completions", app=app)
                request._read_bytes = json.dumps(
                    {
                        "model": "rwkv7",
                        "max_tokens": 1,
                        "messages": [{"role": "user", "content": content}],
                    }
                ).encode()
                response = await app._handle(request)
                assert response.status == status
                if status == 200:
                    expected = tokenizer.apply_chat_template(
                        [{"role": "user", "content": "你好"}]
                    )
                    assert json.loads(response.text)["usage"]["prompt_tokens"] == len(
                        expected
                    )
        finally:
            await engine.close()

    asyncio.run(run())
