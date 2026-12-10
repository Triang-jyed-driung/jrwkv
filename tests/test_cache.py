# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import struct

import pytest
import torch

from jrwkv.cache import HEADER, MAGIC, BlockPool, read_header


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
    assert pool.restore(path, 3, cache_state)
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


@pytest.mark.parametrize("damage", ["truncated", "layout", "missing"])
def test_invalid_payload_or_layout_never_partially_restores(
    tmp_path, tokenizer, cache_state, caplog, damage
):
    pool = BlockPool(tmp_path, 1, tokenizer)
    pool.store([98], 0, cache_state)
    _, path = pool.match([98])
    expected = cache_state.storage.clone()
    if damage == "truncated":
        path.write_bytes(path.read_bytes()[:-4])
    elif damage == "layout":
        metadata, _, _ = read_header(path)
        metadata["shapes"] = [[4]]
        path.write_bytes(snapshot(metadata))
    else:
        path.unlink()
    assert pool.restore(path, 1, cache_state) is False
    assert torch.equal(cache_state.storage, expected)
    assert not pool.entries and not path.exists()
    assert "Ignoring invalid state cache" in caplog.text
    # The next successful prefill can replace the bad snapshot.
    pool.store([98], 0, cache_state)
    assert pool.restore(pool.match([98])[1], 1, cache_state)
    assert torch.equal(cache_state.storage[0], cache_state.storage[1])


def snapshot(metadata):
    body = json.dumps(metadata, separators=(",", ":")).encode()
    header = HEADER.pack(MAGIC, len(body), 4) + body
    return header + b"\0" * (-len(header) % 64) + struct.pack("4f", 1, 2, 3, 4)


@pytest.mark.parametrize(
    "damage",
    [
        "empty",
        "short",
        "magic",
        "length",
        "json",
        "utf8",
        "truncated",
        "missing_field",
        "metadata_type",
        "tokens",
        "token_range",
        "shape",
        "text_length",
        "hash",
        "deep_json",
    ],
)
def test_startup_skips_bad_snapshots_and_preserves_good_ones(
    tmp_path, tokenizer, cache_state, caplog, damage
):
    pool = BlockPool(tmp_path, 2, tokenizer)
    pool.store(tokenizer.encode("good"), 0, cache_state)
    good = pool.match(tokenizer.encode("good"))[1]
    pool.store(tokenizer.encode("bad"), 0, cache_state)
    bad = pool.match(tokenizer.encode("bad"))[1]
    metadata, _, _ = read_header(bad)
    raw = bad.read_bytes()
    if damage == "empty":
        raw = b""
    elif damage == "short":
        raw = raw[: HEADER.size - 1]
    elif damage == "magic":
        raw = b"INVALID!" + raw[8:]
    elif damage == "length":
        raw = HEADER.pack(MAGIC, len(raw) + 1, 4) + raw[HEADER.size :]
    elif damage == "truncated":
        raw = raw[:-1]
    elif damage in ("json", "utf8", "deep_json"):
        payload = {"json": b"{", "utf8": b"\xff", "deep_json": b"[" * 10000}[damage]
        raw = HEADER.pack(MAGIC, len(payload), 4) + payload
    else:
        if damage == "missing_field":
            del metadata["tokens"]
        elif damage == "metadata_type":
            metadata = []
        elif damage == "tokens":
            metadata["tokens"] = [True]
        elif damage == "token_range":
            metadata["tokens"] = [2**100]
        elif damage == "shape":
            metadata["shapes"] = [[-2], [6]]
        elif damage == "text_length":
            metadata["text_length"] += 1
        elif damage == "hash":
            metadata["tokens"] = tokenizer.encode("new")
        raw = snapshot(metadata)
    bad.write_bytes(raw)
    interrupted = tmp_path / ".writing-interrupted"
    interrupted.write_bytes(b"partial")
    loaded = BlockPool(tmp_path, 2, tokenizer)
    assert list(loaded.entries) == [good.name]
    assert loaded.match(tokenizer.encode("bad")) is None
    assert not bad.exists() and interrupted.exists()
    assert "Ignoring invalid state cache" in caplog.text
    assert loaded.restore(loaded.match(tokenizer.encode("good"))[1], 1, cache_state)
    assert torch.equal(cache_state.storage[0], cache_state.storage[1])


def test_bad_snapshot_that_cannot_be_removed_is_still_skipped(
    tmp_path, tokenizer, cache_state, monkeypatch, caplog
):
    from pathlib import Path

    pool = BlockPool(tmp_path, 1, tokenizer)
    pool.store([98], 0, cache_state)
    bad = pool.match([98])[1]
    bad.write_bytes(b"")
    unlink = Path.unlink

    def denied(path, *args, **kwargs):
        if path == bad:
            raise PermissionError("read-only cache")
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", denied)
    assert not BlockPool(tmp_path, 1, tokenizer).entries
    assert bad.exists() and "Cannot remove state cache" in caplog.text


def test_cache_io_errors_are_misses_but_copy_failures_propagate(
    tmp_path, tokenizer, cache_state, monkeypatch
):
    pool = BlockPool(tmp_path, 1, tokenizer)
    pool.store([98], 0, cache_state)
    path = pool.match([98])[1]
    expected = cache_state.storage.clone()

    def failure(*args, **kwargs):
        raise RuntimeError("copy failed")

    with monkeypatch.context() as patch:
        patch.setattr(cache_state, "restore_slot", failure)
        with pytest.raises(RuntimeError, match="copy failed"):
            pool.restore(path, 1, cache_state)
        assert path.exists() and pool.entries
    with monkeypatch.context() as patch:
        patch.setattr(torch, "from_file", failure)
        assert pool.restore(path, 1, cache_state) is False
    assert torch.equal(cache_state.storage, expected)
    assert not path.exists() and not pool.entries


def test_missing_longest_cache_falls_back_without_creating_an_empty_file(
    tmp_path, tokenizer, cache_state
):
    pool = BlockPool(tmp_path, 2, tokenizer)
    for text in ("a", "ab"):
        pool.store(tokenizer.encode(text), 0, cache_state)
    longest = pool.match(tokenizer.encode("ab"))[1]
    longest.unlink()
    prefix, _ = pool.match(tokenizer.encode("abc"))
    assert tokenizer.decode(prefix) == "a"
    assert not longest.exists()


def test_failed_restore_keeps_original_prompt_and_clean_state(
    tmp_path, tokenizer, cache_state, monkeypatch
):
    from types import SimpleNamespace

    from jrwkv.request import Request
    from jrwkv.runner import GPUModelRunner, rapid_sampling
    from jrwkv.sampling_params import SamplingParams

    pool = BlockPool(tmp_path, 1, tokenizer)
    prefix = [byte + 1 for byte in b" t"]
    incoming = tokenizer.encode(" the suffix")
    assert incoming[: len(prefix)] != prefix
    pool.store(prefix, 1, cache_state)
    pool.match(incoming)[1].write_bytes(b"broken")
    monkeypatch.setattr(
        rapid_sampling, "create_rng", lambda seed, n: torch.zeros(n * 2)
    )
    cache_state.reset_state_slots = lambda slots: cache_state.storage.index_fill_(
        0, torch.tensor(slots), 0
    )
    runner = SimpleNamespace(
        state=cache_state,
        sampling_states=torch.zeros(1, 2),
        parameters=torch.zeros(1, 6),
        device="cpu",
        prefix_cache=pool,
    )
    request = Request("test", incoming, SamplingParams(), slot=0)
    GPUModelRunner.add_requests(runner, [request])
    assert request.prompt_token_ids is incoming
    assert request.num_computed_tokens == 0
    assert torch.count_nonzero(cache_state.storage[0]).item() == 0
    assert not pool.entries
