# SPDX-License-Identifier: Apache-2.0
import asyncio
import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

pytest.importorskip("gradio")
pytest.importorskip("openai")
from jrwkv import ui


def test_ui_streaming_parameters_and_history(monkeypatch):
    requests = []

    async def completion(request):
        body = await request.json()
        requests.append(body)
        events = [
            dict(
                id="test",
                object="chat.completion.chunk",
                created=0,
                model="test",
                choices=[dict(index=0, delta={"content": part}, finish_reason=None)],
            )
            for part in ("你", "好")
        ]
        data = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
        return web.Response(
            text=data + "data: [DONE]\n\n", content_type="text/event-stream"
        )

    async def run():
        app = web.Application()
        app.router.add_post("/v1/chat/completions", completion)
        async with TestServer(app) as server:
            monkeypatch.setenv("JRWKV_API_URL", str(server.make_url("/v1")))
            monkeypatch.setenv("JRWKV_MODEL", "test")
            defaults = {key: component.value for key, component in ui.INPUTS.items()}
            parts = [part async for part in ui.respond("你好", [], *defaults.values())]
            assert parts == ["你", "你好"]
            assert requests[0]["max_tokens"] == 8192
            assert requests[0]["stop_on_repetition"] is True
            assert requests[0]["stop"] is None and requests[0]["seed"] is None
            changed = dict(
                defaults,
                seed="9223372036854775806",
                top_k=40,
                stop='["\\nUser:", "<|endoftext|>"]',
                stop_token_ids="[0]",
            )
            history = [
                {"role": "assistant", "content": [{"type": "text", "text": "你好"}]}
            ]
            assert [s async for s in ui.respond("继续", history, *changed.values())][
                -1
            ] == "你好"
            body = requests[1]
            assert body["messages"] == history + [{"role": "user", "content": "继续"}]
            assert body["seed"] == 9223372036854775806 and body["top_k"] == 40
            assert body["stop"] == ["\nUser:", "<|endoftext|>"]
            assert body["stop_token_ids"] == [0]
            changed["stop"] = "not JSON"
            with pytest.raises(ui.gr.Error, match="参数格式错误"):
                async for _ in ui.respond("bad", [], *changed.values()):
                    pass
            assert len(requests) == 2

    asyncio.run(run())
