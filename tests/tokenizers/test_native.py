# SPDX-License-Identifier: Apache-2.0
import ast
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from jrwkv.detokenizer import IncrementalDetokenizer
from jrwkv.tokenizers.rwkv import RwkvTokenizer


@pytest.fixture(scope="module")
def vocabulary():
    # Read the supplied static data independently of the C++ trie implementation.
    text = (Path(__file__).parents[2] / "jrwkv/tokenizers/vocab_data.hpp").read_text()
    block = text.split("VOCAB_DATA[] = {")[1].split("};")[0]
    data = bytes(int(x) for x in re.findall(r"\d+", re.sub(r"//[^\n]*", "", block)))
    entries, offset = {}, 0
    while offset < len(data):
        length = data[offset]
        entries[len(entries) + 1] = data[offset + 1 : offset + 1 + length]
        offset += length + 1
    return entries


def test_all_vocab_tokens_and_official_file(vocabulary):
    tokenizer = RwkvTokenizer()
    assert tokenizer.vocab_size == len(vocabulary) + 1 == 65530
    for token, raw in vocabulary.items():
        assert tokenizer.decode_bytes([token]) == raw
        if token <= 256:
            assert raw == bytes([token - 1])
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        assert tokenizer.encode(text) == [token]
    official = Path("/home/zrc/RWKV-LM/RWKV-v7/rwkv_vocab_v20230424.txt")
    if official.is_file():
        for row in official.read_text().splitlines():
            token, rest = row.split(" ", 1)
            literal, length = rest.rsplit(" ", 1)
            raw = ast.literal_eval(literal)
            raw = raw.encode() if isinstance(raw, str) else raw
            assert len(raw) == int(length)
            assert vocabulary[int(token)] == raw


def test_greedy_encoding_against_independent_reference(vocabulary):
    lookup = {raw: token for token, raw in vocabulary.items()}
    maximum = max(map(len, lookup))

    def reference(text):
        raw, result = text.encode(), []
        while raw:
            size = min(maximum, len(raw))
            while raw[:size] not in lookup:
                size -= 1
            result.append(lookup[raw[:size]])
            raw = raw[size:]
        return result

    rng = random.Random(91)
    texts = [
        "",
        "Hello, world!",
        "你好，世界！",
        "a\x00b\n\t",
        "😀中文é𐍈",
        " " * 257,
        "<think>reason</think>\n**Tool Call:**",
    ]
    texts += [
        "".join(rng.choice("abcdef 你好😀\n\tαβé123") for _ in range(200))
        for _ in range(40)
    ]
    tokenizer = RwkvTokenizer()
    with ThreadPoolExecutor(4) as pool:
        actual = list(pool.map(tokenizer.encode, texts))
    assert actual == [reference(text) for text in texts]
    assert [tokenizer.decode(ids) for ids in actual] == texts


def test_incremental_utf8_eof_stop_and_invalid_ids():
    tokenizer = RwkvTokenizer()
    for text in ["你好😀é𐍈", "a\x00b", "abc"]:
        decoder = IncrementalDetokenizer(tokenizer)
        tokens = [byte + 1 for byte in text.encode()]
        pieces = [
            decoder.update(token, "length" if i == len(tokens) - 1 else None)[0]
            for i, token in enumerate(tokens)
        ]
        assert "".join(pieces) == text
    decoder = IncrementalDetokenizer(tokenizer, stop=("你好",))
    pieces = [decoder.update(byte + 1)[0] for byte in "a你好z".encode()]
    assert "".join(pieces) == "a" and decoder.finished
    decoder = IncrementalDetokenizer(tokenizer)
    assert decoder.update(0xE4 + 1)[0] == ""
    assert decoder.update(0, "stop", skip=True)[0] == "\ufffd"
    assert tokenizer.decode([0]) == ""
    assert tokenizer.decode_bytes(range(1, 257)) == bytes(range(256))
    for ids in [[-1], [65530], [65535], [True], [1.5]]:
        with pytest.raises((ValueError, TypeError)):
            tokenizer.decode(ids)


def test_jinja_template_and_profiles_remain_compatible(tmp_path):
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"bos_token": {"content": "<s>"}})
    )
    (tmp_path / "chat_template.jinja").write_text(
        "{{ bos_token }}{% for m in messages %}"
        "{{ m.role|upper }}:{{ m.content }}\n{% endfor %}"
        "{% if tools %}{{ tools|tojson }}{% endif %}"
        "{% if fake_cot_mode %}<think></think>"
        "{% elif add_generation_prompt %}<think>{% endif %}"
    )
    tokenizer = RwkvTokenizer(tmp_path)
    messages = [{"role": "user", "content": "你好😀"}]
    assert (
        tokenizer.decode(tokenizer.apply_chat_template(messages))
        == "<s>USER:你好😀\n<think>"
    )
    tools = [{"name": "搜索"}]
    text = tokenizer.decode(
        tokenizer.apply_chat_template(messages, tools=tools, fake_cot_mode=True)
    )
    assert json.dumps(tools, ensure_ascii=False) in text and text.endswith(
        "<think></think>"
    )


def test_bundled_chat_profiles_need_only_checkpoint_path(tmp_path):
    checkpoint = tmp_path / "model.pth"
    checkpoint.touch()
    tokenizer = RwkvTokenizer(checkpoint)
    messages = [{"role": "user", "content": "你好"}]

    def render(**kwargs):
        return tokenizer.decode(tokenizer.apply_chat_template(messages, **kwargs))

    assert render() == "User✿你好✿\nBot✿<think></think"
    assert render(fake_cot_mode=True).endswith("<think></think")
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    assert "### `lookup`" in render(tools=tools)
    assert render(tools=tools).endswith("### Assistant: <think></think")
    params = tokenizer.sampling_params({})
    assert params.temperature == 0.96 and params.penalty_decay == 0.994
    assert tuple(params.stop) == ("✿", "\nUser:", "\n### User")
    assert tokenizer.sampling_params({}, tools=tools).top_p == 0.76
    assert tokenizer.sampling_params({}, fake_cot_mode=True).top_p == 0.28
    assert tokenizer.eos_token_ids == {0}
    assert tokenizer.sampling_params({"stop": [], "temperature": 0}).stop == []


def test_local_configuration_overrides_bundled_defaults(tmp_path):
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "chat_template": "custom {{ messages[0].content }}",
                "eos_token_id": 5,
            }
        )
    )
    tokenizer = RwkvTokenizer(tmp_path)
    messages = [{"role": "user", "content": "hello"}]
    assert tokenizer.decode(tokenizer.apply_chat_template(messages)) == "custom hello"
    assert tokenizer.eos_token_ids == {5}
    assert tokenizer.sampling_params({}).temperature == 0.96
    (tmp_path / "config.json").write_text('{"eos_token_id": 6}')
    (tmp_path / "chat_template.jinja").write_text("file {{ messages[0].content }}")
    (tmp_path / "generation_config.json").write_text(
        json.dumps(
            {
                "temperature": 0.2,
                "stop_strings": ["END"],
                "eos_token_id": 7,
            }
        )
    )
    tokenizer = RwkvTokenizer(tmp_path)
    assert tokenizer.decode(tokenizer.apply_chat_template(messages)) == "file hello"
    assert tokenizer.eos_token_ids == {7}
    params = tokenizer.sampling_params({})
    assert params.temperature == 0.2 and tuple(params.stop) == ("END",)
    assert params.presence_penalty == 0  # A local profile replaces the bundled file.
    assert tokenizer.sampling_params({}, fake_cot_mode=True).top_p == 0.28
    (tmp_path / "generation_config.json").unlink()
    assert RwkvTokenizer(tmp_path).eos_token_ids == {6}


def test_binary_roundtrip_and_greedy_reference(vocabulary):
    tokenizer = RwkvTokenizer()
    lookup = {raw: token for token, raw in vocabulary.items()}
    rng = random.Random(2026)
    samples = [b"", bytes(range(256)), b"\x00" * 256, b"\xff\xfe\xc0\x80\xed\xa0\x80"]
    samples += [rng.randbytes(size) for size in (1, 2, 127, 128, 129, 1024, 4096)]
    for raw in samples:
        expected, pos = [], 0
        while pos < len(raw):
            size = min(128, len(raw) - pos)
            while raw[pos : pos + size] not in lookup:
                size -= 1
            expected.append(lookup[raw[pos : pos + size]])
            pos += size
        assert tokenizer.encode_bytes(raw) == expected
        assert tokenizer.decode_bytes(expected) == raw
    for path in (
        Path("/bin/ls"),
        Path("/home/zrc/RWKV-LM/RWKV-vs-MHA.png"),
        Path("/home/zrc/RWKV-LM/RWKV-v5/demo.jsonl"),
    ):
        if path.is_file():
            raw = path.read_bytes()
            assert tokenizer.decode_bytes(tokenizer.encode_bytes(raw)) == raw
    assert tokenizer._native.memory_usage() < 10_000_000


@pytest.mark.parametrize("fake", [False, True])
@pytest.mark.parametrize("style", ["bot", "assistant", "function_calling"])
@pytest.mark.parametrize("answer", ["2", "你好。", "正文\n  缩进\t\n"])
def test_bundled_template_preserves_multiturn_token_prefix(
    tmp_path, fake, style, answer, cache_state
):
    from jrwkv.cache import BlockPool

    tokenizer = RwkvTokenizer(tmp_path)
    # Render all bundled styles through the same Jinja environment.
    tokenizer.chat_template = (
        "{% set rwkv_prompt_template = '" + style + "' %}" + tokenizer.chat_template
    )
    first = [{"role": "user", "content": "请回答。"}]
    second = first + [
        {"role": "assistant", "reasoning": "", "content": answer},
        {"role": "user", "content": "继续。"},
    ]
    prompt = tokenizer.apply_chat_template(first, fake_cot_mode=fake)
    history = tokenizer.apply_chat_template(second, fake_cot_mode=fake)
    assert history[: len(prompt)] == prompt
    assert tokenizer.decode(prompt).endswith("<think></think")
    assert tokenizer.decode(history).startswith(tokenizer.decode(prompt) + ">" + answer)
    # Model generation can use a different segmentation; matching always uses IDs.
    cache = BlockPool(tmp_path / "cache", 1, tokenizer)
    cache.store(prompt, 0, cache_state)
    assert cache.match(history)[0] == tuple(prompt)
