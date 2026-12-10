# SPDX-License-Identifier: Apache-2.0
"""Disk LRU snapshots addressed by SHA-1 of exact prefix text bytes."""

import hashlib
import json
import logging
import math
import os
import struct
import tempfile
from collections import OrderedDict
from pathlib import Path

import torch

from jrwkv.io import RwkvTokenizer

HEADER = struct.Struct("<8sQQ")
MAGIC = b"JRWKV01\0"
CACHE_ERRORS = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    struct.error,
    RuntimeError,
    OverflowError,
)
logger = logging.getLogger(__name__)


def read_header(path):
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        magic, length, elements = HEADER.unpack(stream.read(HEADER.size))
        if magic != MAGIC or not 0 < length <= size - HEADER.size:
            raise ValueError("Invalid state-cache header")
        data = json.loads(stream.read(length))
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("tokens"), list)
        or not data["tokens"]
        or any(type(token) is not int or token < 0 for token in data["tokens"])
        or type(data.get("text_length")) is not int
        or data["text_length"] <= 0
        or not isinstance(data.get("shapes"), list)
        or not data["shapes"]
        or any(
            not isinstance(shape, list)
            or any(type(n) is not int or n <= 0 for n in shape)
            for shape in data["shapes"]
        )
    ):
        raise ValueError("Invalid state-cache metadata")
    offset = (HEADER.size + length + 63) // 64 * 64
    if (
        elements != sum(math.prod(shape) for shape in data["shapes"])
        or size != offset + elements * 4
    ):
        raise ValueError("Invalid state-cache payload size")
    return data, offset, elements


class BlockPool:
    def __init__(self, directory, capacity, tokenizer=None):
        self.directory = Path(directory)
        self.capacity = capacity
        self.tokenizer = tokenizer if tokenizer is not None else RwkvTokenizer()
        self.entries = OrderedDict()
        if capacity:
            self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            files = []
            for path in self.directory.iterdir():
                if len(path.name) != 40 or any(
                    c not in "0123456789abcdef" for c in path.name
                ):
                    continue
                try:
                    if not path.is_file():
                        continue
                    data, _, _ = self._read_entry(path)
                    files.append(
                        (
                            path.stat().st_mtime_ns,
                            path.name,
                            (tuple(data["tokens"]), data["text_length"]),
                        )
                    )
                except CACHE_ERRORS as error:
                    self._discard(path, error)
            for _, digest, entry in sorted(files):
                self.entries[digest] = entry
            self._trim()

    def _read_entry(self, path):
        data, offset, elements = read_header(path)
        text = self.text_key(data["tokens"])
        if (
            len(text) != data["text_length"]
            or hashlib.sha1(text).hexdigest() != path.name
        ):
            raise ValueError("Cached prefix differs from its SHA-1 filename")
        return data, offset, elements

    def _unlink(self, path):
        try:
            path.unlink(missing_ok=True)
        except OSError as error:
            logger.warning("Cannot remove state cache %s: %s", path, error)

    def _discard(self, path, error):
        self.entries.pop(path.name, None)
        logger.warning("Ignoring invalid state cache %s: %s", path, error)
        self._unlink(path)

    def _trim(self):
        while len(self.entries) > self.capacity:
            digest, _ = self.entries.popitem(last=False)
            self._unlink(self.directory / digest)

    def text_key(self, tokens):
        # Escape literal NUL bytes; token 0 remains a distinct semantic boundary.
        if 0 not in tokens:
            return self.tokenizer.decode_bytes(tokens).replace(b"\0", b"\0\1")
        parts, start = [], 0
        for i, token in enumerate(tokens):
            if token == 0:
                parts.append(
                    self.tokenizer.decode_bytes(tokens[start:i]).replace(b"\0", b"\0\1")
                )
                start = i + 1
        parts.append(
            self.tokenizer.decode_bytes(tokens[start:]).replace(b"\0", b"\0\1")
        )
        return b"\0\0".join(parts)

    def match(self, tokens):
        if not self.entries:
            return None
        text = memoryview(self.text_key(tokens))
        hasher, offset, best = hashlib.sha1(), 0, None
        for length in sorted({length for _, length in self.entries.values()}):
            if length > len(text):
                break
            hasher.update(text[offset:length])
            offset = length
            digest = hasher.hexdigest()
            if digest in self.entries:
                best = digest
        if best is None:
            return None
        self.entries.move_to_end(best)
        path = self.directory / best
        try:
            os.utime(path, None)
        except OSError as error:
            self._discard(path, error)
            return self.match(tokens)
        return self.entries[best][0], path

    def resume_tokens(self, tokens, prefix):
        suffix = self.text_key(tokens)[len(self.text_key(prefix)) :]
        result = list(prefix)
        for i, part in enumerate(suffix.split(b"\0\0")):
            if i:
                result.append(0)
            result.extend(self.tokenizer.encode_bytes(part.replace(b"\0\1", b"\0")))
        return result

    def restore(self, path, target, state):
        try:
            data, offset, elements = self._read_entry(path)
            if self.entries.get(path.name) != (
                tuple(data["tokens"]),
                data["text_length"],
            ):
                raise ValueError("Cached prefix metadata changed")
            tensors = state.tensors()
            if data["shapes"] != [list(t.shape[1:]) for t in tensors] or any(
                t.dtype != torch.float32 for t in tensors
            ):
                raise ValueError("Cached state layout differs from the model")
            packed = torch.from_file(
                str(path), size=offset // 4 + elements, dtype=torch.float32
            )
        except CACHE_ERRORS as error:
            self._discard(path, error)
            return False
        # GPU failures are not cache misses; copying starts only after file validation.
        state.restore_slot(target, packed[offset // 4 :])
        return True

    def store(self, tokens, source, state):
        if not self.capacity:
            return
        text = self.text_key(tokens)
        digest = hashlib.sha1(text).hexdigest()
        path = self.directory / digest
        if digest not in self.entries:
            tensors = state.tensors()
            if any(t.dtype != torch.float32 for t in tensors):
                raise ValueError("State cache requires FP32 tensors")
            packed = state.pack_slot(source)
            data = dict(
                tokens=list(tokens),
                text_length=len(text),
                shapes=[list(t.shape[1:]) for t in tensors],
            )
            metadata = json.dumps(data, separators=(",", ":")).encode()
            header = HEADER.pack(MAGIC, len(metadata), packed.numel()) + metadata
            header += b"\0" * (-len(header) % 64)
            fd, temporary = tempfile.mkstemp(prefix=".writing-", dir=self.directory)
            try:
                with os.fdopen(fd, "wb") as output:
                    output.write(header)
                    output.write(memoryview(packed.numpy()).cast("B"))
                os.replace(temporary, path)
            finally:
                Path(temporary).unlink(missing_ok=True)
            self.entries[digest] = (tuple(tokens), len(text))
        path.touch()
        self.entries.move_to_end(digest)
        self._trim()
