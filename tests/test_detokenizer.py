# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest

from jrwkv.detokenizer import IncrementalDetokenizer


def test_stop_string_split_between_tokens_is_never_emitted(tokenizer):
    decoder = IncrementalDetokenizer(tokenizer, stop=("b c",))
    text = ""
    for token in [98, 33, 99, 33, 100]:
        delta, reason = decoder.update(token)
        text += delta
    assert text == "a "
    assert reason == "stop"
    assert decoder.tokens == 5


def test_eos_is_counted_but_not_decoded(tokenizer):
    decoder = IncrementalDetokenizer(tokenizer)
    first, _ = decoder.update(98)
    last, reason = decoder.update(0, "stop", skip=True)
    assert first + last == "a"
    assert reason == "stop" and decoder.tokens == 2


def test_length_limit_flushes_held_text(tokenizer):
    decoder = IncrementalDetokenizer(tokenizer, stop=("absent",))
    first, _ = decoder.update(98)
    middle, _ = decoder.update(33)
    last, reason = decoder.update(99, "length")
    assert first + middle + last == "a b"
    assert reason == "length"


@pytest.mark.parametrize(
    "payload, stops, expected",
    [
        (b"a\xe2", ("\ufffd",), "a"),
        (b"abc", ("bc",), "a"),
        (b"abc", ("c", "b"), "a"),
    ],
)
def test_stop_detection_before_and_after_final_flush(payload, stops, expected):
    tokenizer = SimpleNamespace(decode_bytes=lambda tokens: payload)
    decoder = IncrementalDetokenizer(tokenizer, stop=stops)
    assert decoder.update(1, "length") == (expected, "stop")
    assert decoder.finished and decoder.tokens == 1
    assert decoder.update(2) == ("", None)
    assert decoder.tokens == 1
