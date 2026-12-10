# SPDX-License-Identifier: Apache-2.0
import asyncio
import json
from types import SimpleNamespace

import pytest
from aiohttp.test_utils import make_mocked_request

from jrwkv.engine import AsyncLLM
from jrwkv.io import Parser, RwkvTokenizer
from jrwkv.server import create_app
from tests.test_config_stops import scripted_runner


def collect(parser, chunks):
    result = {"content": "", "reasoning": "", "tool_calls": []}
    for delta in [
        *(parser.parse_delta(chunk) for chunk in chunks),
        parser.parse_delta("", finished=True),
    ]:
        for key, value in delta.items():
            result[key] += value
    return {key: value for key, value in result.items() if value}


@pytest.mark.parametrize(
    "prefix,generated,expected",
    [
        ("<think>", "思考</think>答复", {"reasoning": "思考", "content": "答复"}),
        ("<think", ">思考</think>答复", {"reasoning": "思考", "content": "答复"}),
        ("<think></think", ">答复", {"content": "答复"}),
        ("<think></think", ">>答复", {"content": ">答复"}),
        ("<think></think", ">\n答复", {"content": "\n答复"}),
        ("<think></think", "", {"reasoning": "</think"}),
        ("<think></think", "未补全标记", {"reasoning": "</think未补全标记"}),
        ("", "普通文本</thi", {"content": "普通文本</thi"}),
    ],
)
def test_default_rules_at_every_chunk_boundary(tmp_path, prefix, generated, expected):
    tokenizer = RwkvTokenizer(tmp_path)
    rules = tokenizer.output_rules("Bot✿" + prefix)
    for boundary in range(len(generated) + 1):
        parser = Parser(rules)
        assert collect(parser, [generated[:boundary], generated[boundary:]]) == expected
        assert parser.parse_delta("late", finished=True) == {}
    assert collect(Parser(rules), generated) == expected


def test_custom_templates_and_independent_parsers(tmp_path):
    (tmp_path / "chat_template.jinja").write_text("{{ messages[0].content }}BOT[r")
    (tmp_path / "output_template.jinja").write_text(r"""
{{ {'prefix': '[r' if prompt.endswith('[r') else '',
    'markers': {'[r]': 'reasoning', '[/r]': 'content', '[call]': 'tool'},
    'tool_pattern': '\\[call\\](.*?)\\[/call\\]'} | tojson }}
""")
    tokenizer = RwkvTokenizer(tmp_path)
    messages = [{"role": "user", "content": "你好"}]
    tokens, rules = tokenizer.prepare_chat(messages)
    assert tokens == tokenizer.apply_chat_template(messages)
    assert tokenizer.decode(tokens) == "你好BOT[r"
    first, second = Parser(rules), Parser(rules)
    assert first.edges is second.edges
    assert first.parse_delta("]一[/r]答") == {"reasoning": "一", "content": "答"}
    assert second.parse_delta("]二[/r]<think>literal</think>") == {
        "reasoning": "二",
        "content": "<think>literal</think>",
    }
    result = collect(
        first, '[call]{"name":"lookup","arguments":{"城市":"杭州"}}[/call]'
    )
    assert result["tool_calls"][0]["function"] == {
        "name": "lookup",
        "arguments": '{"城市": "杭州"}',
    }


def test_raw_output_template_preserves_all_markers_and_legacy_input(tmp_path):
    (tmp_path / "output_template.jinja").write_text("{}")
    (tmp_path / "chat_template.jinja").write_text("old {{ messages[0].content }}")
    tokenizer = RwkvTokenizer(tmp_path)
    tokens, rules = tokenizer.prepare_chat([{"role": "user", "content": "hello"}])
    assert tokenizer.decode(tokens) == "old hello"
    text = '<think>text</think><tool_call>{"name":"x"}</tool_call>'
    assert collect(Parser(rules), text) == {"content": text}


@pytest.mark.parametrize(
    "payload",
    [
        '<tool_call>{"name":"one"}</tool_call><tool_call>{"name":"two"}</tool_call>',
        '**Tool Call:**\n```json\n[{"name":"one"},{"name":"two"}]\n```',
    ],
)
def test_tool_calls_split_into_characters(tmp_path, payload):
    tokenizer = RwkvTokenizer(tmp_path)
    result = collect(Parser(tokenizer.output_rules(tools=True)), payload)
    assert [call["function"]["name"] for call in result["tool_calls"]] == ["one", "two"]
    assert collect(Parser(tokenizer.output_rules(tools=False)), payload) == {
        "content": payload
    }


@pytest.mark.parametrize(
    "rules",
    [
        [],
        {"unknown": 1},
        {"mode": "other"},
        {"markers": {"": "content"}},
        {"markers": {"x": "other"}},
        {"prefix": "not-a-marker"},
        {"markers": {"x": "tool"}},
        {"tool_pattern": "("},
    ],
)
def test_invalid_output_rules_fail_before_generation(rules):
    with pytest.raises(ValueError):
        Parser(rules)


@pytest.mark.parametrize("streaming", [False, True])
def test_http_uses_custom_output_template_for_all_choices(tmp_path, streaming):
    (tmp_path / "chat_template.jinja").write_text("{{ messages[0].content }}[r")
    (tmp_path / "output_template.jinja").write_text(r"""
{{ {'prefix': '[r',
    'markers': {'[r]': 'reasoning', '[/r]': 'content', '[call]': 'tool'},
    'tool_pattern': '\\[call\\](.*?)\\[/call\\]' if tools else none} | tojson }}
""")
    tokenizer = RwkvTokenizer(tmp_path)
    generated = ']检查[/r]答复[call]{"name":"lookup","arguments":{"q":"你好"}}[/call]'

    async def run():
        engine = AsyncLLM(
            "unused",
            tokenizer=tokenizer,
            max_num_seqs=2,
            runner_factory=scripted_runner(tokenizer, [generated]),
        )
        await engine.start()
        app = create_app(engine)
        app.freeze()
        output = bytearray()

        async def write(data):
            output.extend(data)

        async def headers(*args):
            pass

        writer = SimpleNamespace(
            write=write,
            write_headers=headers,
            write_eof=headers,
            enable_chunking=lambda: None,
            send_headers=lambda: None,
            output_size=0,
        )
        try:
            request = make_mocked_request(
                "POST", "/v1/chat/completions", app=app, writer=writer
            )
            request._read_bytes = json.dumps(
                {
                    "model": "rwkv7",
                    "messages": [{"role": "user", "content": "你好"}],
                    "tools": [{"type": "function", "function": {"name": "lookup"}}],
                    "stream": streaming,
                    "n": 3,
                    "max_tokens": 128,
                }
            ).encode()
            response = await app._handle(request)
            assert response.status == 200
            if streaming:
                chunks = [
                    json.loads(line[6:])
                    for line in output.decode().splitlines()
                    if line.startswith("data: {")
                ]
                choices = [{"message": {}, "finish_reason": None} for _ in range(3)]
                for chunk in chunks:
                    for delta in chunk["choices"]:
                        choice = choices[delta["index"]]
                        for key, value in delta["delta"].items():
                            if key == "role":
                                continue
                            if key == "tool_calls":
                                choice["message"][key] = value
                            else:
                                message = choice["message"]
                                message[key] = message.get(key, "") + value
                        choice["finish_reason"] = delta["finish_reason"]
                assert output.endswith(b"data: [DONE]\n\n")
            else:
                choices = json.loads(response.text)["choices"]
            assert len(choices) == 3
            ids = set()
            for choice in choices:
                assert choice["finish_reason"] == "tool_calls"
                message = choice["message"]
                assert message["content"] == "答复" and message["reasoning"] == "检查"
                (call,) = message["tool_calls"]
                assert call["function"] == {
                    "name": "lookup",
                    "arguments": '{"q": "你好"}',
                }
                ids.add(call["id"])
            assert len(ids) == 3
        finally:
            await engine.close()
        assert not engine.worker_thread.is_alive()

    asyncio.run(run())
