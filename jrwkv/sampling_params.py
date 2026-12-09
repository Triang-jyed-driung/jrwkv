# SPDX-License-Identifier: Apache-2.0
import math
from dataclasses import dataclass, fields

# A surrogate cannot occur in valid UTF-8 text; it represents token 0 in settings.
EOS_MARKER = "\ud800"


def parse_config(value):
    if isinstance(value, str):
        return EOS_MARKER.join(value.split("<|endoftext|>"))
    if isinstance(value, list):
        return [parse_config(item) for item in value]
    if isinstance(value, dict):
        return {key: parse_config(item) for key, item in value.items()}
    return value


SAMPLING_FIELDS = (
    "temperature",
    "top_k",
    "top_p",
    "presence_penalty",
    "frequency_penalty",
    "penalty_decay",
)


@dataclass(frozen=True)
class SamplingParams:
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    penalty_decay: float = 1.0
    max_tokens: int = 128
    seed: int | None = None
    stop: tuple[str, ...] | None = None
    stop_token_ids: tuple[int, ...] | None = None
    ignore_eos: bool = False
    stop_on_repetition: bool = False

    def __post_init__(self):
        for name in (
            "temperature",
            "top_p",
            "presence_penalty",
            "frequency_penalty",
            "penalty_decay",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"{name} must be a finite number")
        if not 0 <= self.temperature <= 2 or not 0 < self.top_p <= 1:
            raise ValueError("Invalid temperature or top_p")
        if (
            not -2 <= self.presence_penalty <= 2
            or not -2 <= self.frequency_penalty <= 2
        ):
            raise ValueError("Penalties must be between -2 and 2")
        if not 0 <= self.penalty_decay <= 1:
            raise ValueError("penalty_decay must be between 0 and 1")
        if type(self.top_k) is not int or self.top_k == 0 or self.top_k < -1:
            raise ValueError("top_k must be -1 or a positive integer")
        if type(self.max_tokens) is not int or self.max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        if self.seed is not None and (
            type(self.seed) is not int or not 0 <= self.seed < 2**63
        ):
            raise ValueError("seed must be an integer in [0, 2**63)")
        for name in ("ignore_eos", "stop_on_repetition"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        if self.stop is not None and (
            not isinstance(self.stop, (list, tuple))
            or len(self.stop) > 4
            or any(not isinstance(s, str) or not s for s in self.stop)
        ):
            raise ValueError("stop must contain up to four nonempty strings")
        if self.stop_token_ids is not None and (
            not isinstance(self.stop_token_ids, (list, tuple))
            or any(type(i) is not int or i < 0 for i in self.stop_token_ids)
        ):
            raise ValueError("stop_token_ids must contain nonnegative integers")

    @classmethod
    def from_dict(cls, values, defaults=None):
        names = {field.name for field in fields(cls)}
        unknown = set(values) - names
        if unknown:
            raise ValueError(f"Unsupported sampling parameters: {sorted(unknown)}")
        merged = {
            k: v for k, v in (defaults or {}).items() if k in names and v is not None
        }
        merged.update({k: v for k, v in values.items() if v is not None})
        for name in ("stop", "stop_token_ids"):
            value = merged.get(name, ())
            merged[name] = (value,) if isinstance(value, str) else value
        return cls(**merged)


class ResolvedSamplingParams(SamplingParams):
    """Sampling parameters with tokenizer defaults already applied."""
