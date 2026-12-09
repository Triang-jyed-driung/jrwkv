# SPDX-License-Identifier: Apache-2.0
import hashlib

import pytest
import torch

from jrwkv.cache import BlockPool, read_header


def test_text_hash_matches_different_token_splits_and_survives_restart(
    tmp_path, tokenizer, cache_state
):
    pool = BlockPool(tmp_path, 2, tokenizer)
    prefix = [byte + 1 for byte in b" t"]
    incoming = tokenizer.encode(" the suffix")
    assert incoming[: len(prefix)] != prefix
    pool.store(prefix, 0, cache_state)
    expected = cache_state.storage[0].clone()
    name = hashlib.sha1(b" t").hexdigest()
    assert (tmp_path / name).is_file()
    metadata, offset, elements = read_header(tmp_path / name)
    assert offset % 64 == 0 and elements == 4
    assert (tmp_path / name).stat().st_size == offset + elements * 4
    pool = BlockPool(tmp_path, 2, tokenizer)
    cached, path = pool.match(incoming)
    assert cached == tuple(prefix) and path.name == name
    resumed = pool.resume_tokens(incoming, cached)
    assert resumed[: len(prefix)] == prefix
    assert tokenizer.decode_bytes(resumed) == b" the suffix"
    pool.restore(path, 3, cache_state)
    torch.testing.assert_close(cache_state.storage[3], expected, atol=0, rtol=0)


def test_longest_hash_prefix_and_configured_disk_capacity(
    tmp_path, tokenizer, cache_state
):
    pool = BlockPool(tmp_path, 3, tokenizer)
    for text in ("a", "abc", "ab"):
        pool.store(tokenizer.encode(text), 0, cache_state)
    prefix, _ = pool.match(tokenizer.encode("abcd"))
    assert tokenizer.decode(prefix) == "abc"
    reduced = BlockPool(tmp_path, 1, tokenizer)
    assert len(reduced.entries) == 1 and reduced.match(tokenizer.encode("abcd"))
    disabled = BlockPool(tmp_path / "disabled", 0, tokenizer)
    disabled.store([1], 0, cache_state)
    assert disabled.match([1]) is None and not disabled.directory.exists()


def test_zero_marker_and_invalid_utf8_are_not_merged(tmp_path, tokenizer, cache_state):
    pool = BlockPool(tmp_path, 4, tokenizer)
    pool.store([0, 98], 0, cache_state)
    assert pool.match([98]) is None
    assert pool.match([1, 98]) is None  # Literal NUL is not token 0.
    pool.store([129], 0, cache_state)
    assert pool.match([130]) is None  # Both decode to replacement text, bytes differ.
    prefix, _ = pool.match([0, 98, 0, 1, 99])
    assert pool.resume_tokens([0, 98, 0, 1, 99], prefix) == [0, 98, 0, 1, 99]


def test_invalid_payload_or_layout_never_partially_restores(
    tmp_path, tokenizer, cache_state
):
    pool = BlockPool(tmp_path, 1, tokenizer)
    pool.store([98], 0, cache_state)
    _, path = pool.match([98])
    expected = cache_state.storage.clone()
    path.write_bytes(path.read_bytes()[:-4])
    with pytest.raises(ValueError, match="payload size"):
        pool.restore(path, 1, cache_state)
    assert torch.equal(cache_state.storage, expected)
