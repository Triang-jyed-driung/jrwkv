# SPDX-License-Identifier: Apache-2.0
import asyncio
import json

import pytest
from aiohttp.test_utils import make_mocked_request

from jrwkv import LLM, AsyncLLM, SamplingParams
from jrwkv.detokenizer import IncrementalDetokenizer
from jrwkv.server import create_app
from jrwkv.tokenizers.rwkv import RwkvTokenizer

END = "<|endoftext|>"


def test_only_token_id_config_encodes_endoftext_as_zero(tmp_path):
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "bos_token": "start" + END + END + "end",
                "eos_token": {"content": END},
                "chat_template": END
                + "{{ bos_token }}{{ messages[0].content }}{{ eos_token }}",
            }
        )
    )
    (tmp_path / "generation_config.json").write_text(
        json.dumps(
            {
                "eos_token_id": END,
                "stop_token_ids": [END, 12],
            }
        )
    )
    tokenizer = RwkvTokenizer(tmp_path)
    literal = "user " + END + " assistant"
    assert 0 not in tokenizer.encode(literal)
    assert tokenizer.decode(tokenizer.encode(literal)) == literal
    raw = literal.encode()
    assert 0 not in tokenizer.encode_bytes(raw)
    assert tokenizer.decode_bytes(tokenizer.encode_bytes(raw)) == raw
    assert tokenizer.decode([0]) == "" and tokenizer.decode_bytes([0]) == b""
    assert tokenizer.config["bos_token"] == "start" + END + END + "end"
    assert tokenizer.config["eos_token"] == {"content": END}
    assert tokenizer._encode_config("start" + END + END + "end") == (
        tokenizer.encode("start") + [0, 0] + tokenizer.encode("end")
    )
    assert tokenizer._encode_config(END + "tail" + END) == (
        [0] + tokenizer.encode("tail") + [0]
    )
    messages = [{"role": "user", "content": literal}]
    expected = tokenizer.encode(END + "start" + END + END + "end" + literal + END)
    assert tokenizer.apply_chat_template(messages) == expected
    assert tokenizer.prepare_chat(messages)[0] == expected
    assert 0 not in expected
    assert tokenizer.eos_token_ids == {0}
    assert tokenizer.sampling_params({}).stop_token_ids == [0, 12]
    (tmp_path / "chat_template.jinja").write_text(
        END + "{{ eos_token }}{{ messages[0].content }}"
    )
    tokenizer = RwkvTokenizer(tmp_path)
    assert tokenizer.apply_chat_template(
        [{"role": "assistant", "content": literal}]
    ) == tokenizer.encode(END + END + literal)


@pytest.mark.parametrize(
    "stops, payload, expected, finish",
    [
        ([END], ["left", 0, "right"], "leftright", "length"),
        ([END], ["left" + END + "right"], "left", "stop"),
        (["a" + END + "b"], ["lefta", 0, "bright"], "leftabright", "length"),
        (["a" + END + "b"], ["lefta" + END + "bright"], "left", "stop"),
        (["a" + END + "b"], ["leftab"], "leftab", "length"),
        ([END + END], ["left", 0, 0, "right"], "leftright", "length"),
        ([END + END], ["left" + END + END + "right"], "left", "stop"),
        ([END + "b"], ["left", 0, "c"], "leftc", "length"),
        ([END + "x", "ab"], ["lefta", 0, "bright"], "left", "stop"),
        ([], ["left" + END, 0, "right"], "left" + END + "right", "length"),
        (["✿", "\nUser:", "\n### User"], ["answer✿extra"], "answer", "stop"),
        (["✿", "\nUser:", "\n### User"], ["answer\nUser:extra"], "answer", "stop"),
        (["✿", "\nUser:", "\n### User"], ["answer\n### Userextra"], "answer", "stop"),
    ],
)
def test_stop_strings_match_literal_text_and_zero_decodes_empty(
    tokenizer, stops, payload, expected, finish
):
    params = tokenizer.sampling_params({"stop": stops, "ignore_eos": True})
    assert params.stop == stops
    # Single-byte tokens deliberately split Unicode and stop strings at every byte.
    tokens = [
        token
        for part in payload
        for token in (
            [part] if isinstance(part, int) else [byte + 1 for byte in part.encode()]
        )
    ]
    decoder = IncrementalDetokenizer(tokenizer, params.stop)
    output = ""
    for index, token in enumerate(tokens):
        text, reason = decoder.update(
            token, "length" if index == len(tokens) - 1 else None
        )
        output += text
        assert expected.startswith(output)
        if reason:
            break
    assert (output, reason) == (expected, finish)


def test_text_stop_matches_inside_a_multi_character_token(tokenizer):
    token = next(
        token
        for token in range(257, tokenizer.vocab_size)
        if tokenizer.decode_bytes([token]) == b" the"
    )
    decoder = IncrementalDetokenizer(tokenizer, stop=("he",))
    assert decoder.update(token, "length") == (" t", "stop")


def test_python_literal_stop_does_not_become_a_zero_token(tokenizer):
    params = tokenizer.sampling_params(SamplingParams(stop=(END,), ignore_eos=True))
    decoder = IncrementalDetokenizer(tokenizer, params.stop)
    assert decoder.update(0) == ("", None)
    text = "before" + END + "after"
    output = ""
    for token in tokenizer.encode(text):
        delta, reason = decoder.update(token)
        output += delta
        if reason:
            break
    assert output == "before" and reason == "stop"


def scripted_runner(tokenizer, parts):
    tokens = [
        token
        for part in parts
        for token in ([part] if isinstance(part, int) else tokenizer.encode(part))
    ]

    class Runner:
        def __init__(self, *args, **kwargs):
            self.positions = {}

        def add_requests(self, requests):
            for request in requests:
                self.positions[request.slot] = 0

        def execute_model(self, batch):
            result = []
            for index in batch.sample_indices:
                slot = batch.requests[index].slot
                pos = self.positions[slot]
                result.append(tokens[pos] if pos < len(tokens) else 0)
                self.positions[slot] += 1
            return result

    return Runner


def test_python_generation_and_chat_inherit_stops_and_allow_empty_override(tmp_path):
    (tmp_path / "generation_config.json").write_text(
        json.dumps(
            {
                "stop_strings": ["END"],
                "stop_token_ids": [0],
            }
        )
    )
    tokenizer = RwkvTokenizer(tmp_path)
    runner = scripted_runner(tokenizer, ["answerENDextra"])
    with LLM("unused", tokenizer=tokenizer, runner_factory=runner) as model:
        params = SamplingParams(max_tokens=32)
        assert model.generate("prompt", params)[0].text == "answer"
        assert model.generate("prompt")[0].text == "answer"
        assert model.chat([{"role": "user", "content": "hi"}], params).text == "answer"
        result = model.generate("prompt", SamplingParams(max_tokens=32, stop=[]))[0]
        assert result.text == "answerENDextra"
        resolved = tokenizer.sampling_params(params)
        assert resolved.stop_token_ids == [0]
        assert (
            tokenizer.sampling_params(SamplingParams(stop_token_ids=[])).stop_token_ids
            == []
        )


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    "stop_settings, expected",
    [
        ({"stop_token_ids": [END]}, END + "ok"),
        ({"stop": [END]}, ""),
    ],
)
def test_http_config_zero_stop_and_literal_marker_are_distinct(
    tokenizer, streaming, stop_settings, expected
):
    async def run():
        runner = scripted_runner(tokenizer, [END + "ok", 0, "unwanted"])
        engine = AsyncLLM("unused", tokenizer=tokenizer, runner_factory=runner)
        await engine.start()
        app = create_app(engine)
        app.freeze()
        try:
            # Existing HTTP streaming coverage supplies an in-memory writer.
            from types import SimpleNamespace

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
            request = make_mocked_request(
                "POST", "/v1/completions", app=app, writer=writer
            )
            request._read_bytes = json.dumps(
                {
                    "model": "rwkv7",
                    "prompt": END,
                    **stop_settings,
                    "ignore_eos": True,
                    "max_tokens": 64,
                    "stream": streaming,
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
                assert "".join(c["choices"][0]["text"] for c in chunks) == expected
                assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
            else:
                choice = json.loads(response.text)["choices"][0]
                assert choice["text"] == expected and choice["finish_reason"] == "stop"
        finally:
            await engine.close()

    asyncio.run(run())
