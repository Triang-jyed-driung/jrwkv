# SPDX-License-Identifier: Apache-2.0
"""Native RWKV byte tokenizer with compatible Jinja chat/profile configuration."""

import json
from dataclasses import asdict
from pathlib import Path

from jrwkv.sampling_params import (
    EOS_MARKER,
    ResolvedSamplingParams,
    SamplingParams,
    parse_config,
)
from jrwkv.tokenizers.native import extension


class RwkvTokenizer:
    def __init__(self, path="."):
        self._native = extension()
        path = Path(path)
        if path.is_file():
            path = path.parent
        bundled = Path(__file__).with_name("defaults")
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
        self._template = None
        self.vocab_size = self._native.vocab_size()

    @staticmethod
    def _read_json(path):
        return (
            parse_config(json.loads(path.read_text(encoding="utf-8")))
            if path.exists()
            else {}
        )

    def _encode_config(self, text):
        tokens = []
        for index, part in enumerate(text.split(EOS_MARKER)):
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
        return self._native.decode_bytes(tokens)

    def decode(self, tokens):
        return self.decode_bytes(tokens).decode("utf-8", errors="replace")

    def apply_chat_template(self, messages, *, tools=None, fake_cot_mode=False):
        from datetime import datetime

        from jinja2.sandbox import ImmutableSandboxedEnvironment

        # Message/tool text must not impersonate the internal configuration marker.
        json.dumps([messages, tools], ensure_ascii=False).encode("utf-8")
        if self._template is None:
            if not isinstance(self.chat_template, str):
                raise ValueError("chat_template must be a single Jinja template string")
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
            self._template = env.from_string(self.chat_template)
        special = {
            name: value.get("content") if isinstance(value, dict) else value
            for name, value in self.config.items()
            if name.endswith("_token")
        }
        text = self._template.render(
            messages=messages,
            tools=tools,
            add_generation_prompt=True,
            fake_cot_mode=fake_cot_mode,
            **special,
        )
        return self._encode_config(text)

    def sampling_params(self, values, *, tools=None, fake_cot_mode=False):
        if isinstance(values, ResolvedSamplingParams):
            return values
        profile = "tools" if tools else "fake" if fake_cot_mode else "default"
        values = (
            asdict(values)
            if isinstance(values, SamplingParams)
            else parse_config(values)
        )
        defaults = dict(self.defaults.get(profile, {}))
        for settings in (defaults, values):
            if settings.get("stop_token_ids") is not None:
                settings["stop_token_ids"] = self._token_ids(settings["stop_token_ids"])
        return ResolvedSamplingParams.from_dict(values, defaults)
