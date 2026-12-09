# SPDX-License-Identifier: Apache-2.0
from jrwkv.sampling_params import SamplingParams

__all__ = ["LLM", "AsyncLLM", "SamplingParams"]


def __getattr__(name):
    if name == "LLM":
        from jrwkv.llm import LLM

        return LLM
    if name == "AsyncLLM":
        from jrwkv.engine import AsyncLLM

        return AsyncLLM
    raise AttributeError(name)
