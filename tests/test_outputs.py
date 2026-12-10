# SPDX-License-Identifier: Apache-2.0
import math

import pytest

from jrwkv.io import Parser, RwkvTokenizer
from jrwkv.sampling_params import SamplingParams


@pytest.mark.parametrize(
    "field,value",
    [
        ("temperature", math.nan),
        ("temperature", True),
        ("top_p", 0),
        ("top_k", 0),
        ("max_tokens", False),
        ("penalty_decay", 1.1),
        ("stop", [""]),
        ("seed", -1),
        ("stop_on_repetition", 1),
        ("stop_on_repetition", "true"),
    ],
)
def test_invalid_sampling_controls_are_rejected(field, value):
    with pytest.raises(ValueError):
        SamplingParams(**{field: value})


def test_omitted_or_null_controls_preserve_checkpoint_profile(tokenizer):
    params = tokenizer.sampling_params({"temperature": None})
    assert params.temperature == 0.7 and params.penalty_decay == 0.9
    assert tokenizer.sampling_params({"temperature": 0}).temperature == 0
    assert tokenizer.sampling_params({}, fake_cot_mode=True).temperature == 0.2
    with pytest.raises(ValueError, match="Unsupported"):
        SamplingParams.from_dict({"typo": 1})


def test_removed_min_p_is_rejected_and_checkpoint_default_is_ignored(tokenizer):
    with pytest.raises(TypeError, match="min_p"):
        SamplingParams(min_p=0.1)
    with pytest.raises(ValueError, match="min_p"):
        tokenizer.sampling_params({"min_p": 0.1})
    tokenizer.defaults["default"]["min_p"] = 0.9
    params = tokenizer.sampling_params({})
    assert params.temperature == 0.7 and not hasattr(params, "min_p")


def test_reasoning_and_tool_markers_split_across_chunks():
    parser = Parser(RwkvTokenizer().output_rules(tools=True))
    deltas = []
    for text in [
        "<thi",
        "nk>reason</th",
        "ink>answer **Tool ",
        'Call:**\n```json\n{"name":"search","arguments":{"q":"hi"}}\n```',
    ]:
        deltas.append(parser.parse_delta(text))
    deltas.append(parser.parse_delta("", finished=True))
    assert "".join(delta.get("reasoning", "") for delta in deltas) == "reason"
    assert "".join(delta.get("content", "") for delta in deltas) == "answer "
    assert deltas[-1]["tool_calls"][0]["function"] == {
        "name": "search",
        "arguments": '{"q": "hi"}',
    }


@pytest.mark.parametrize("fake", [False, True])
def test_partial_thinking_tag_in_chat_prompt(fake):
    prompt = "Bot✿<think></think" if fake else "Bot✿<think"
    parser = Parser(RwkvTokenizer().output_rules(prompt))
    chunks = [">", "answer"] if fake else [">", "reason", "</thi", "nk>", "answer"]
    deltas = [parser.parse_delta(chunk) for chunk in chunks]
    deltas.append(parser.parse_delta("", finished=True))
    assert "".join(d.get("content", "") for d in deltas) == "answer"
    assert "".join(d.get("reasoning", "") for d in deltas) == ("" if fake else "reason")


def test_malformed_tool_output_is_returned_as_content():
    parser = Parser(RwkvTokenizer().output_rules(tools=True))
    text = "<tool_call>invalid</tool_call>"
    result = parser.parse_delta(text, finished=True)
    assert result == {"content": text}


def test_resolved_sampling_params_are_reused_with_profile_and_seed(tokenizer):
    from dataclasses import replace

    resolved = tokenizer.sampling_params({}, fake_cot_mode=True)
    assert resolved.temperature == 0.2
    assert tokenizer.sampling_params(resolved) is resolved
    seeded = replace(resolved, seed=17)
    assert tokenizer.sampling_params(seeded) is seeded
    assert seeded.temperature == 0.2 and seeded.seed == 17


def test_stop_automaton_matches_reference_across_overlaps_and_chunks():
    import random

    from jrwkv.detokenizer import IncrementalDetokenizer

    rng = random.Random(41)
    for _ in range(250):
        stops = tuple(
            "".join(rng.choices("ab中文", k=rng.randint(1, 6))) for _ in range(4)
        )
        pieces = [
            "".join(rng.choices("ab中文", k=rng.randint(1, 7))) for _ in range(20)
        ]

        class Tokenizer:
            def __init__(self, pieces):
                self.pieces = pieces

            def decode_bytes(self, tokens):
                return self.pieces[tokens[0] - 1].encode()

        decoder = IncrementalDetokenizer(Tokenizer(pieces), stops)
        pending = ""
        for token, piece in enumerate(pieces, 1):
            pending += piece
            reason = "length" if token == len(pieces) else None
            matches = [i for stop in stops if (i := pending.find(stop)) >= 0]
            if matches:
                expected, reason = pending[: min(matches)], "stop"
            else:
                held = (
                    0
                    if reason
                    else max(
                        (
                            n
                            for stop in stops
                            for n in range(1, len(stop))
                            if pending.endswith(stop[:n])
                        ),
                        default=0,
                    )
                )
                split = len(pending) - held
                expected, pending = pending[:split], pending[split:]
            assert decoder.update(
                token, "length" if token == len(pieces) else None
            ) == (expected, reason)
            if reason:
                break


def test_stop_automaton_tables_are_shared_but_progress_is_independent(tokenizer):
    from jrwkv.detokenizer import IncrementalDetokenizer

    first = IncrementalDetokenizer(tokenizer, ("ab", "abc"))
    second = IncrementalDetokenizer(tokenizer, ("ab", "abc"))
    assert first.matcher.edges is second.matcher.edges
    first.update(ord("a") + 1)
    assert first.matcher.node != second.matcher.node
