# SPDX-License-Identifier: Apache-2.0
import codecs
from collections import deque
from dataclasses import dataclass
from functools import lru_cache

from jrwkv.sampling_params import EOS_MARKER


@dataclass(frozen=True)
class RequestOutput:
    request_id: str
    text: str
    token_id: int | None
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str | None = None


@lru_cache(maxsize=128)
def stop_automaton(patterns):
    """Aho-Corasick transitions, failure links, depths and longest matches."""
    edges, fail, depth, match = [{}], [0], [0], [0]
    for pattern in patterns:
        node = 0
        for char in pattern:
            if char not in edges[node]:
                edges[node][char] = len(edges)
                edges.append({})
                fail.append(0)
                depth.append(depth[node] + 1)
                match.append(0)
            node = edges[node][char]
        match[node] = len(pattern)
    pending = deque(edges[0].values())
    while pending:
        node = pending.popleft()
        for char, child in edges[node].items():
            suffix = fail[node]
            while suffix and char not in edges[suffix]:
                suffix = fail[suffix]
            fail[child] = edges[suffix].get(char, 0)
            match[child] = max(match[child], match[fail[child]])
            pending.append(child)
    return edges, fail, depth, match


class StopMatcher:
    def __init__(self, patterns, ignore_zero):
        self.edges, self.fail, self.depth, self.match = stop_automaton(patterns)
        self.ignore_zero = ignore_zero
        self.positions = [0] * max(map(len, patterns))
        self.node = self.count = 0

    def start(self, length):
        return self.positions[(self.count - length) % len(self.positions)]

    def advance(self, char, position):
        if self.ignore_zero and char == EOS_MARKER:
            return None
        self.positions[self.count % len(self.positions)] = position
        self.count += 1
        while self.node and char not in self.edges[self.node]:
            self.node = self.fail[self.node]
        self.node = self.edges[self.node].get(char, 0)
        length = self.match[self.node]
        return self.start(length) if length else None


class IncrementalDetokenizer:
    def __init__(self, tokenizer, stop=()):
        self.tokenizer = tokenizer
        self.stream = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.matchers = [
            StopMatcher(patterns, ignore_zero)
            for ignore_zero in (True, False)
            if (
                patterns := tuple(
                    s for s in (stop or ()) if (EOS_MARKER not in s) == ignore_zero
                )
            )
        ]
        self.pending = ""
        self.position = self.start = 0
        self.finished = False
        self.tokens = 0

    def _consume(self, piece):
        self.pending += piece
        earliest = None
        if self.matchers:
            for position, char in enumerate(piece, self.position):
                for matcher in self.matchers:
                    match = matcher.advance(char, position)
                    if match is not None:
                        earliest = match if earliest is None else min(earliest, match)
        self.position += len(piece)
        return earliest

    def update(self, token, reason=None, skip=False):
        if self.finished:
            return "", reason
        self.tokens += 1
        piece = EOS_MARKER if token == 0 else ""
        if not skip:
            piece += self.stream.decode(self.tokenizer.decode_bytes([token]))
        match = self._consume(piece)
        if reason and match is None:
            match = self._consume(self.stream.decode(b"", final=True))
        if match is not None:
            reason = "stop"
        end = self.position if match is None else match
        if not reason:
            for matcher in self.matchers:
                if length := matcher.depth[matcher.node]:
                    end = min(end, matcher.start(length))
        length = end - self.start
        text, self.pending = self.pending[:length], self.pending[length:]
        self.start = end
        self.finished = reason is not None
        return text.replace(EOS_MARKER, ""), reason
