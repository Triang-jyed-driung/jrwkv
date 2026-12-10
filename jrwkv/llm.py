# SPDX-License-Identifier: Apache-2.0
import asyncio
from dataclasses import dataclass

from jrwkv.engine import AsyncLLM


@dataclass(frozen=True)
class CompletionOutput:
    text: str
    token_ids: list[int]
    finish_reason: str
    prompt_tokens: int


class LLM:
    def __init__(self, model, **kwargs):
        self.loop = asyncio.Runner()
        self.engine = AsyncLLM(model, **kwargs)
        try:
            self.loop.run(self.engine.start())
        except BaseException:
            self.loop.close()
            raise

    def generate(self, prompts, sampling_params=None):
        if isinstance(prompts, str):
            prompts = [prompts]

        async def generate(prompt):
            text, tokens = "", []
            async for result in self.engine.generate(prompt, sampling_params):
                text += result.text
                if result.token_id is not None:
                    tokens.append(result.token_id)
            return CompletionOutput(
                text, tokens, result.finish_reason, result.prompt_tokens
            )

        async def run():
            return await asyncio.gather(*(generate(prompt) for prompt in prompts))

        return self.loop.run(run())

    def chat(
        self,
        messages,
        sampling_params=None,
        *,
        tools=None,
        fake_cot_mode=False,
        thinking_mode="fake",
    ):
        tokenizer = self.engine.tokenizer
        tokens = tokenizer.apply_chat_template(
            messages,
            tools=tools,
            fake_cot_mode=fake_cot_mode,
            thinking_mode=thinking_mode,
        )
        params = tokenizer.sampling_params(
            sampling_params or {}, tools=tools, fake_cot_mode=fake_cot_mode
        )
        return self.generate([tokens], params)[0]

    def reload_weights(self, path):
        self.loop.run(self.engine.reload_weights(path))

    def close(self):
        self.loop.run(self.engine.close())
        self.loop.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
