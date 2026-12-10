# SPDX-License-Identifier: Apache-2.0
import asyncio
import json
import random
from types import SimpleNamespace

import pytest
from aiohttp.test_utils import make_mocked_request

from jrwkv.engine import AsyncLLM
from jrwkv.io import Parser, RwkvTokenizer
from jrwkv.server import create_app
from tests.test_config_stops import scripted_runner


def parse(rules, chunks):
    result = {}
    parser = Parser(rules)
    for chunk in chunks:
        for key, value in parser.parse_delta(chunk).items():
            result[key] = result.get(key, "") + value
    for key, value in parser.parse_delta("", finished=True).items():
        result[key] = result.get(key, "") + value
    return result


def reference(prefix, answer, separator):
    # Whole-string specification, independent of the incremental automaton.
    text = prefix + answer
    begin = separator + "<think>"
    if text.startswith(begin):
        text = text[len(begin) :]
        if "</think>" in text:
            reasoning, content = text.split("</think>", 1)
            return {"reasoning": reasoning, **({"content": content} if content else {})}
        return {"reasoning": text}
    content = text[len(separator) :] if text.startswith(separator) else text[2:]
    return {"content": content} if content else {}


@pytest.mark.parametrize("separator", [": ", "✿"])
@pytest.mark.parametrize("mode", ["think", "auto", "fake"])
def test_thinking_spec_is_independent_of_chunk_boundaries(tmp_path, separator, mode):
    tokenizer = RwkvTokenizer(tmp_path)
    tokenizer.chat_template = (
        "{% set rwkv_prompt_template = '"
        + ("bot" if separator == "✿" else "assistant")
        + "' %}"
        + tokenizer.chat_template
    )
    tokens, rules = tokenizer.prepare_chat(
        [{"role": "user", "content": "hi"}], thinking_mode=mode
    )
    prefix = (
        separator.rstrip(" ")
        if mode == "auto"
        else separator + {"think": "<think", "fake": "<think></think"}[mode]
    )
    assert tokenizer.decode(tokens).endswith(prefix)
    assert rules["initial"]["prefix"] == prefix
    answers = [
        "",
        ">",
        ">>答复",
        ">\n答复",
        ">思考</think>答复",
        ">思考</thi",
        "X正文",
        "<thi",
        "正文<think>保留</think>",
        "<think>思考</think>正文<think>保留</think>",
        " <think>思考</think>正文<think>保留</think>",
        ">思考<think>也是思考</think>正文</think>",
    ]
    rng = random.Random(20)
    for answer in answers:
        expected = reference(prefix, answer, separator)
        for boundary in range(len(answer) + 1):
            assert parse(rules, [answer[:boundary], answer[boundary:]]) == expected
        assert parse(rules, answer) == expected
        boundaries = sorted(
            {0, len(answer), *(rng.randrange(len(answer) + 1) for _ in range(5))}
        )
        assert (
            parse(rules, [answer[a:b] for a, b in zip(boundaries, boundaries[1:])])
            == expected
        )


def test_malformed_initial_format_drops_two_characters():
    rules = {
        "initial": {
            "prefix": "",
            "begin": ": <think>",
            "auto": ": ",
            "end": "</think>",
            "fallback_skip": 2,
        }
    }
    parser = Parser(rules)
    assert parser.parse_delta("甲") == {}
    assert parser.parse_delta("乙") == {}
    assert parser.parse_delta("正文<think>保留</think>", finished=True) == {
        "content": "正文<think>保留</think>"
    }


def test_initial_classifier_uses_declared_boundaries_only():
    rules = {
        "initial": {
            "prefix": "BOT[[",
            "begin": "BOT[[",
            "auto": "BOT",
            "end": "]]",
            "fallback_skip": 2,
        }
    }
    assert parse(rules, "思考<think>字面]]正文<think>保留</think>") == {
        "reasoning": "思考<think>字面",
        "content": "正文<think>保留</think>",
    }


@pytest.mark.parametrize("style", ["bot", "assistant", "function_calling"])
@pytest.mark.parametrize("reasoning", ["思考 \n", "", None, ...])
def test_history_preserves_reasoning_presence_and_whitespace(
    tmp_path, style, reasoning
):
    tokenizer = RwkvTokenizer(tmp_path)
    tokenizer.chat_template = (
        "{% set rwkv_prompt_template = '" + style + "' %}" + tokenizer.chat_template
    )
    message = {"role": "assistant", "content": "正文 \n"}
    if reasoning is not ...:
        message["reasoning"] = reasoning
    text = tokenizer.decode(
        tokenizer.apply_chat_template([message], thinking_mode="auto")
    )
    body = (
        "<think>" + reasoning + "</think>" if isinstance(reasoning, str) else ""
    ) + "正文 \n"
    expected = {
        "bot": "Bot✿" + body + "✿\nBot✿",
        "assistant": "Assistant: " + body + "\n\nAssistant:",
        "function_calling": "### Assistant: " + body + "\n### Assistant:",
    }
    assert text == expected[style]


def test_tools_are_not_parsed_until_reasoning_ends(tmp_path):
    tokenizer = RwkvTokenizer(tmp_path)
    _, rules = tokenizer.prepare_chat(
        [{"role": "user", "content": "hi"}],
        thinking_mode="think",
        tools=[{"function": {"name": "lookup", "parameters": {}}}],
    )
    parser = Parser(rules)
    literal = '<tool_call>{"name":"fake"}</tool_call>'
    assert parser.parse_delta(">" + literal + "</think>") == {"reasoning": literal}
    result = parser.parse_delta('<tool_call>{"name":"real"}</tool_call>', finished=True)
    assert result["tool_calls"][0]["function"]["name"] == "real"


@pytest.mark.parametrize(
    "mode,answer,expected",
    [
        (
            "think",
            ">思考</think>正文<think>保留</think>",
            {"reasoning": "思考", "content": "正文<think>保留</think>"},
        ),
        ("fake", ">>正文", {"reasoning": "", "content": ">正文"}),
        ("auto", "正文<think>保留</think>", {"content": "正文<think>保留</think>"}),
    ],
)
@pytest.mark.parametrize("streaming", [False, True])
def test_http_history_modes_and_three_independent_choices(
    tmp_path, mode, answer, expected, streaming
):
    tokenizer = RwkvTokenizer(tmp_path)
    prompts = []
    base_runner = scripted_runner(tokenizer, [answer])

    class Runner(base_runner):
        def add_requests(self, requests):
            prompts.extend(tokenizer.decode(r.prompt_token_ids) for r in requests)
            super().add_requests(requests)

    async def run():
        engine = AsyncLLM(
            "unused", tokenizer=tokenizer, runner_factory=Runner, max_num_seqs=2
        )
        await engine.start()
        app = create_app(engine)
        app.freeze()
        output = bytearray()

        async def write(data):
            output.extend(data)

        async def noop(*args):
            pass

        writer = SimpleNamespace(
            write=write,
            write_headers=noop,
            write_eof=noop,
            enable_chunking=lambda: None,
            send_headers=lambda: None,
            output_size=0,
        )
        try:
            messages = [
                {"role": "user", "content": "Q1"},
                {"role": "assistant", "reasoning": "旧思考", "content": "A1"},
                {"role": "user", "content": "Q2"},
            ]
            request = make_mocked_request(
                "POST", "/v1/chat/completions", app=app, writer=writer
            )
            request._read_bytes = json.dumps(
                {
                    "model": "rwkv7",
                    "messages": messages,
                    "n": 3,
                    "max_tokens": 128,
                    "chat_template_kwargs": {"thinking_mode": mode},
                    "stream": streaming,
                }
            ).encode()
            response = await app._handle(request)
            assert response.status == 200
            if streaming:
                choices = [{"content": ""} for _ in range(3)]
                for line in output.decode().splitlines():
                    if not line.startswith("data: {"):
                        continue
                    for choice in json.loads(line[6:])["choices"]:
                        message = choices[choice["index"]]
                        for key, value in choice["delta"].items():
                            if key != "role":
                                message[key] = message.get(key, "") + value
                assert output.endswith(b"data: [DONE]\n\n")
            else:
                choices = [c["message"] for c in json.loads(response.text)["choices"]]
                for message in choices:
                    assert message.pop("role") == "assistant"
            assert choices == [expected] * 3
            assert len(prompts) == 3 and len(set(prompts)) == 1
            assert "Bot✿<think>旧思考</think>A1✿" in prompts[0]
            # Feeding the returned message back recreates the original generated text.
            history = messages + [
                {"role": "assistant", **choices[0]},
                {"role": "user", "content": "Q3"},
            ]
            rendered = tokenizer.decode(
                tokenizer.apply_chat_template(history, thinking_mode=mode)
            )
            assert rendered.startswith(prompts[0] + answer)
        finally:
            await engine.close()
        assert not engine.worker_thread.is_alive()

    asyncio.run(run())


def test_http_rejects_invalid_reasoning_and_mode(tokenizer, runner_factory):
    async def run():
        engine = AsyncLLM("unused", tokenizer=tokenizer, runner_factory=runner_factory)
        await engine.start()
        app = create_app(engine)
        app.freeze()
        try:
            for reasoning, mode in [
                (False, "fake"),
                ([], "auto"),
                (1, "think"),
                (None, "invalid"),
                (None, None),
            ]:
                request = make_mocked_request("POST", "/v1/chat/completions", app=app)
                request._read_bytes = json.dumps(
                    {
                        "model": "rwkv7",
                        "messages": [
                            {
                                "role": "assistant",
                                "content": "old",
                                "reasoning": reasoning,
                            }
                        ],
                        "chat_template_kwargs": {"thinking_mode": mode},
                    }
                ).encode()
                assert (await app._handle(request)).status == 400
            assert not engine.requests
        finally:
            await engine.close()

    asyncio.run(run())
