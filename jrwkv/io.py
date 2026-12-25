# SPDX-License-Identifier: Apache-2.0
"""Model text I/O: tokenization, Jinja templates, streaming and stop automata."""

import codecs
import json
import re
import uuid
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from jrwkv.sampling_params import ResolvedSamplingParams, SamplingParams
from jrwkv.tokenizers.native import extension


class RwkvTokenizer:
    def __init__(self, path="."):
        self._native = extension()
        path = Path(path)
        if path.is_file():
            path = path.parent
        bundled = Path(__file__).with_name("tokenizers") / "defaults"
        self.config = self._read_json(bundled / "tokenizer_config.json")
        self.config.update(self._read_json(path / "tokenizer_config.json"))
        model_config = self._read_json(path / "config.json")
        eos = model_config.get("eos_token_id", self.config.get("eos_token_id", 0))
        self.eos_token_ids = set(self._token_ids(eos))
        self.defaults = {}
        generation_eos = None
        for name, file in (
            ("default", "generation_config.json"),
            ("fake", "fake_think_generation_config.json"),
            ("tools", "tools_generation_config.json"),
        ):
            target = path / file
            profile = self._read_json(target if target.exists() else bundled / file)
            if "stop_strings" in profile and "stop" not in profile:
                profile["stop"] = profile["stop_strings"]
            self.defaults[name] = profile
            if name == "default" and target.exists():
                generation_eos = profile.get("eos_token_id")
        if generation_eos is not None:
            self.eos_token_ids = set(self._token_ids(generation_eos))
        template = path / "chat_template.jinja"
        self.chat_template = (
            template.read_text(encoding="utf-8")
            if template.exists()
            else self.config.get("chat_template")
            or (bundled / "chat_template.jinja").read_text(encoding="utf-8")
        )
        output = path / "output_template.jinja"
        self.output_template = (
            output if output.exists() else bundled / output.name
        ).read_text(encoding="utf-8")
        self._template = self._output_template = self._env = None
        self.vocab_size = self._native.vocab_size()
        self._token_bytes = {}

    @staticmethod
    def _read_json(path):
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def _encode_config(self, text):
        tokens = []
        for index, part in enumerate(text.split("<|endoftext|>")):
            if index:
                tokens.append(0)
            tokens.extend(self.encode(part))
        return tokens

    def _token_ids(self, value):
        if value is None:
            return []
        if isinstance(value, str):
            return self._encode_config(value)
        if isinstance(value, int):
            return [value]
        return [token for item in value for token in self._token_ids(item)]

    def encode(self, text):
        return self._native.encode(text)

    def encode_bytes(self, data):
        if not isinstance(data, bytes):
            raise TypeError("encode_bytes requires bytes")
        return self._native.encode_bytes(data)

    def decode_bytes(self, tokens):
        # Single-token decoding is on the critical path for every active row.
        # Cache bytes, since UTF-8 code points may span multiple tokens.
        if isinstance(tokens, list) and len(tokens) == 1 and type(tokens[0]) is int:
            token = tokens[0]
            piece = self._token_bytes.get(token)
            if piece is None:
                piece = self._token_bytes[token] = self._native.decode_bytes(tokens)
            return piece
        return self._native.decode_bytes(tokens)

    def decode(self, tokens):
        return self.decode_bytes(tokens).decode("utf-8", errors="replace")

    def _compile_template(self, source):
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        if not isinstance(source, str):
            raise ValueError("Template must be a single Jinja template string")
        if self._env is None:
            env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)

            def raise_exception(message):
                raise ValueError(message)

            env.globals.update(
                raise_exception=raise_exception,
                strftime_now=lambda fmt: datetime.now().strftime(fmt),
            )
            env.filters["tojson"] = lambda value, **kwargs: json.dumps(
                value, ensure_ascii=False, **kwargs
            )
            self._env = env
        return self._env.from_string(source)

    def _render_chat(self, messages, tools, fake_cot_mode, thinking_mode):
        if thinking_mode not in ("think", "auto", "fake"):
            raise ValueError("thinking_mode must be think, auto or fake")
        if self._template is None:
            self._template = self._compile_template(self.chat_template)
        special = {
            name: value.get("content") if isinstance(value, dict) else value
            for name, value in self.config.items()
            if name.endswith("_token")
        }
        context = dict(
            messages=messages,
            tools=tools,
            add_generation_prompt=True,
            fake_cot_mode=fake_cot_mode,
            thinking_mode=thinking_mode,
            **special,
        )
        module = self._template.make_module(context)
        context["output_context"] = getattr(module, "output_context", None)
        return str(module), context

    def apply_chat_template(
        self, messages, *, tools=None, fake_cot_mode=False, thinking_mode="fake"
    ):
        text, _ = self._render_chat(messages, tools, fake_cot_mode, thinking_mode)
        return self.encode(text)

    def output_rules(self, prompt="", **context):
        if self._output_template is None:
            self._output_template = self._compile_template(self.output_template)
        return json.loads(self._output_template.render(prompt=prompt, **context))

    def prepare_chat(
        self, messages, *, tools=None, fake_cot_mode=False, thinking_mode="fake"
    ):
        text, context = self._render_chat(messages, tools, fake_cot_mode, thinking_mode)
        return self.encode(text), self.output_rules(text, **context)

    def sampling_params(self, values, *, tools=None, fake_cot_mode=False):
        if isinstance(values, ResolvedSamplingParams):
            return values
        profile = "tools" if tools else "fake" if fake_cot_mode else "default"
        values = asdict(values) if isinstance(values, SamplingParams) else dict(values)
        defaults = dict(self.defaults.get(profile, {}))
        for settings in (defaults, values):
            if settings.get("stop_token_ids") is not None:
                settings["stop_token_ids"] = self._token_ids(settings["stop_token_ids"])
        return ResolvedSamplingParams.from_dict(values, defaults)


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


class Parser:
    """Incremental output channels and JSON calls, configured entirely by Jinja."""

    def __init__(self, rules=None):
        rules = {} if rules is None else rules
        if not isinstance(rules, dict) or set(rules) - {
            "mode",
            "prefix",
            "markers",
            "tool_pattern",
            "initial",
        }:
            raise ValueError("Invalid output template rules")
        self.mode = rules.get("mode", "content")
        self.pending = rules.get("prefix", "")
        self.markers = rules.get("markers", {})
        self.initial = rules.get("initial")
        if (
            self.mode not in ("content", "reasoning")
            or not isinstance(self.pending, str)
            or not isinstance(self.markers, dict)
            or any(
                not isinstance(marker, str)
                or not marker
                or channel not in ("content", "reasoning", "tool")
                for marker, channel in self.markers.items()
            )
        ):
            raise ValueError("Invalid output channels or markers")
        if self.initial is not None:
            if (
                not isinstance(self.initial, dict)
                or set(self.initial)
                != {"prefix", "begin", "auto", "end", "fallback_skip"}
                or any(
                    not isinstance(self.initial[k], str)
                    for k in ("prefix", "begin", "auto", "end")
                )
                or any(not self.initial[k] for k in ("begin", "auto", "end"))
                or type(self.initial["fallback_skip"]) is not int
                or self.initial["fallback_skip"] < 0
            ):
                raise ValueError("Invalid initial output rules")
            self.mode, self.pending = "begin", self.initial["prefix"]
        elif self.pending and not any(
            marker.startswith(self.pending) and marker != self.pending
            for marker in self.markers
        ):
            raise ValueError("Output prefix must be an incomplete marker")
        pattern = rules.get("tool_pattern")
        try:
            self.tool_pattern = re.compile(pattern, re.DOTALL) if pattern else None
        except (TypeError, re.error) as error:
            raise ValueError("Invalid tool_pattern") from error
        if "tool" in self.markers.values() and (
            self.tool_pattern is None or not self.tool_pattern.groups
        ):
            raise ValueError("Tool output needs a pattern capturing JSON payloads")
        self._set_mode(self.mode)
        if self.initial is None:
            for char in self.pending:
                self.node = self.edges[self.node][char]
        self.prefix = len(self.pending) if self.initial is None else 0
        self.tool_parts = []
        self.tool_prefix = 0
        self.finished = False

    def _set_mode(self, mode):
        self.mode = mode
        self.active_markers = (
            {self.initial["end"]: "content"}
            if self.initial is not None and mode == "reasoning"
            else self.markers
        )
        self.edges, self.fail, self.depth, self.match = stop_automaton(
            tuple(self.active_markers)
        )
        self.node = 0

    def _tool_calls(self, text):
        calls = []
        try:
            for match in self.tool_pattern.finditer(text):
                payload = next(part for part in match.groups() if part is not None)
                values = json.loads(payload)
                for value in values if isinstance(values, list) else [values]:
                    arguments = value.get("arguments", {})
                    if not isinstance(value.get("name"), str) or not isinstance(
                        arguments, (dict, str)
                    ):
                        raise ValueError("Invalid tool call")
                    calls.append(
                        {
                            "id": "call_" + uuid.uuid4().hex,
                            "type": "function",
                            "function": {
                                "name": value["name"],
                                "arguments": arguments
                                if isinstance(arguments, str)
                                else json.dumps(arguments, ensure_ascii=False),
                            },
                        }
                    )
        except (ValueError, AttributeError, TypeError, StopIteration):
            return []
        return calls

    def parse_delta(self, text, finished=False):
        if self.finished:
            return {}
        result = {"content": "", "reasoning": ""}
        entered_reasoning = False
        if self.mode == "begin":
            self.pending += text
            begin, auto = self.initial["begin"], self.initial["auto"]
            skip = self.initial["fallback_skip"]
            if self.pending.startswith(begin):
                skip, entered_reasoning = len(begin), True
                self._set_mode("reasoning")
            elif not finished and (
                begin.startswith(self.pending) or auto.startswith(self.pending)
            ):
                return {}
            else:
                if self.pending.startswith(auto):
                    skip = len(auto)
                elif not finished and len(self.pending) < skip:
                    return {}
                self._set_mode("content")
            text, self.pending = self.pending[skip:], ""
        if self.mode == "tool":
            self.tool_parts.append(text)
        else:
            offset, cursor = len(self.pending), 0
            self.pending += text
            for end, char in enumerate(text, offset + 1):
                while self.node and char not in self.edges[self.node]:
                    self.node = self.fail[self.node]
                self.node = self.edges[self.node].get(char, 0)
                if length := self.match[self.node]:
                    start = end - length
                    result[self.mode] += self.pending[max(cursor, self.prefix) : start]
                    self.mode = self.active_markers[self.pending[start:end]]
                    if self.mode == "tool":
                        self.tool_parts.append(self.pending[start:])
                        self.tool_prefix = max(0, self.prefix - start)
                        self.pending = ""
                        break
                    cursor = end
                    self._set_mode(self.mode)
            else:
                end = len(self.pending) - (0 if finished else self.depth[self.node])
                result[self.mode] += self.pending[max(cursor, self.prefix) : end]
                self.pending = self.pending[end:]
                self.prefix = max(0, self.prefix - end)
        if finished and self.mode == "tool":
            raw = "".join(self.tool_parts)
            if calls := self._tool_calls(raw):
                result["tool_calls"] = calls
            else:
                result["content"] += raw[self.tool_prefix :]
            self.tool_parts.clear()
        self.finished = finished
        return {
            key: value
            for key, value in result.items()
            if value or (key == "reasoning" and entered_reasoning)
        }


class StopMatcher:
    def __init__(self, patterns):
        self.edges, self.fail, self.depth, self.match = stop_automaton(patterns)
        self.starts = frozenset(self.edges[0])
        self.node = 0

    def advance(self, char, position):
        while self.node and char not in self.edges[self.node]:
            self.node = self.fail[self.node]
        self.node = self.edges[self.node].get(char, 0)
        length = self.match[self.node]
        return position + 1 - length if length else None


class IncrementalDetokenizer:
    def __init__(self, tokenizer, stop=()):
        self.tokenizer = tokenizer
        self.stream = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.matcher = StopMatcher(tuple(stop)) if stop else None
        self.pending = ""
        self.position = self.start = 0
        self.finished = False
        self.tokens = 0

    def _consume(self, piece):
        self.pending += piece
        earliest = None
        if self.matcher:
            for position, char in enumerate(piece, self.position):
                match = self.matcher.advance(char, position)
                if match is not None:
                    earliest = match if earliest is None else min(earliest, match)
        self.position += len(piece)
        return earliest

    def update(self, token, reason=None, skip=False):
        if self.finished:
            return "", reason
        self.tokens += 1
        piece = "" if skip else self.stream.decode(self.tokenizer.decode_bytes([token]))
        if (
            not reason
            and not self.pending
            and (not self.matcher or self.matcher.starts.isdisjoint(piece))
        ):
            # No previous partial stop and no character can start a new one.
            self.position += len(piece)
            self.start = self.position
            return piece, None
        match = self._consume(piece)
        if reason and match is None:
            match = self._consume(self.stream.decode(b"", final=True))
        if match is not None:
            reason = "stop"
        end = self.position if match is None else match
        if not reason and self.matcher:
            end -= self.matcher.depth[self.matcher.node]
        length = end - self.start
        text, self.pending = self.pending[:length], self.pending[length:]
        self.start = end
        self.finished = reason is not None
        return text, reason
