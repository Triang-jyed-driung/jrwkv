# SPDX-License-Identifier: Apache-2.0
"""Disk LRU snapshots addressed by SHA-1 of exact prefix text bytes."""

import hashlib
import json
import math
import os
import struct
import tempfile
from collections import OrderedDict
from pathlib import Path

import torch

from jrwkv.tokenizers.rwkv import RwkvTokenizer

HEADER = struct.Struct("<8sQQ")
MAGIC = b"JRWKV01\0"


def read_header(path):
    with path.open("rb") as stream:
        magic, length, elements = HEADER.unpack(stream.read(HEADER.size))
        if magic != MAGIC or length > path.stat().st_size - HEADER.size:
            raise ValueError("Invalid state-cache header")
        data = json.loads(stream.read(length))
    offset = (HEADER.size + length + 63) // 64 * 64
    if (
        elements != sum(math.prod(shape) for shape in data["shapes"])
        or path.stat().st_size != offset + elements * 4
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
            files = [
                p
                for p in self.directory.iterdir()
                if p.is_file()
                and len(p.name) == 40
                and all(c in "0123456789abcdef" for c in p.name)
            ]
            for path in sorted(files, key=lambda p: p.stat().st_mtime_ns):
                data, _, _ = read_header(path)
                self.entries[path.name] = (tuple(data["tokens"]), data["text_length"])
            self._trim()

    def _trim(self):
        while len(self.entries) > self.capacity:
            digest, _ = self.entries.popitem(last=False)
            (self.directory / digest).unlink(missing_ok=True)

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
        if not path.is_file():
            del self.entries[best]
            return self.match(tokens)
        path.touch()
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
        data, offset, elements = read_header(path)
        tensors = state.tensors()
        if data["shapes"] != [list(t.shape[1:]) for t in tensors] or any(
            t.dtype != torch.float32 for t in tensors
        ):
            raise ValueError("Cached state layout differs from the model")
        packed = torch.from_file(
            str(path), size=offset // 4 + elements, dtype=torch.float32
        )
        state.storage[target].copy_(packed[offset // 4 :])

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
            packed = state.storage[source].detach().cpu()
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
