# Python API

[Home](../README.md) · [Serving](serving.md) · [Models](models.md)

## Text generation

```python
from jrwkv import LLM, SamplingParams

params = SamplingParams(max_tokens=64, temperature=0.8, top_p=0.9, seed=42)
with LLM("models/rwkv7/model.pth", max_num_seqs=4) as model:
    results = model.generate(["The sky is", "Once upon a time"], params)
    for result in results:
        print(result.text)
        print(result.token_ids, result.finish_reason, result.prompt_tokens)
```

`generate()` accepts a string, a list of strings, or a list of token-ID sequences.
It returns a list of results in prompt order. For a tokenized prompt, use
`model.generate([[1, 2, 3]], params)`.

The synchronous API owns an event loop and should be closed with a `with` block
or `model.close()`. In applications already running an event loop, use `AsyncLLM`.
Both APIs keep 8 LRU disk snapshots per model by default. Pass
`prefix_cache_slots=0` to disable caching or choose another snapshot limit.
Use `prefix_cache_dir` to override the default `/tmp/.jrwkv` directory.
Both default to `consistency="strict"`. Pass `consistency="none"` to `LLM` or
`AsyncLLM` to select the native inference acceleration path. This permits
shape-dependent arithmetic and does not guarantee identical results across batch sizes.

## Chat

Install `.[chat]` or `.[serve]`. The [default chat configuration](models.md) is bundled.

```python
from jrwkv import LLM

with LLM("models/rwkv7/model.pth", max_num_seqs=4) as model:
    result = model.chat([{"role": "user", "content": "Hello!"}])
    print(result.text)
```

`chat()` accepts `sampling_params`, `tools`, `fake_cot_mode` and `thinking_mode`.
Use `thinking_mode="think"`, `"auto"` or `"fake"` (the default) to select the
assistant generation prefix. Assistant history accepts `reasoning` as a string
or null; an empty string preserves an empty thinking section, while null or an
omitted field adds no thinking tags.
Without explicit parameters it selects the corresponding model generation profile.
Pass the complete conversation history for each turn. The Python result contains
generated text; structured reasoning and tool-call parsing is provided by the HTTP API.

## Asynchronous streaming

```python
import asyncio

from jrwkv import AsyncLLM, SamplingParams


async def main():
    engine = AsyncLLM("models/rwkv7/model.pth", max_num_seqs=4)
    await engine.start()
    try:
        stream = engine.generate("The sky is", SamplingParams(max_tokens=64))
        try:
            async for part in stream:
                print(part.text, end="", flush=True)
        finally:
            await stream.aclose()
    finally:
        await engine.close()


asyncio.run(main())
```

Each item contains a text fragment, `token_id`, `prompt_tokens`,
`completion_tokens` and `finish_reason`. Text fragments can be empty while a
UTF-8 character is incomplete. Close a stream when stopping early to release its request.
Multiple coroutines can consume separate `engine.generate()` streams concurrently.

## Sampling

`SamplingParams` supports `temperature`, `top_p`, `top_k`, `presence_penalty`,
`frequency_penalty`, `penalty_decay`, `max_tokens`, `seed`, `stop`,
`stop_token_ids`, `ignore_eos` and `stop_on_repetition`. Use `temperature=0` for greedy decoding and
`top_k=-1` to disable top-k filtering. Stop strings can be passed as a tuple,
for example `stop=("\nUser:",)`.

The default `stop=None` and `stop_token_ids=None` inherit stopping conditions from
the selected generation profile, including when only `max_tokens` is specified.
Use `stop=[]` or `stop_token_ids=[]` to disable the corresponding profile setting.
Strings passed directly through `SamplingParams` are literal text; to stop at
token 0 explicitly, use `stop_token_ids=(0,)`. `ignore_eos=True` disables automatic
EOS stopping, but does not disable explicit stop strings or token IDs.

Set `stop_on_repetition=True` to stop when any 20-token sequence occurs three
times in one answer. Overlapping occurrences count: 22 identical tokens trigger
a stop. Only generated tokens count; each answer has independent tracking.
The triggering token is included, and `finish_reason` is `"stop"`. This option
is disabled by default and remains effective with `ignore_eos=True`.

Python rejects unknown sampling fields. Unlike the HTTP API, it does not ignore
unsupported options such as `min_p`.

## Weight replacement

Call `model.reload_weights("models/rwkv7/updated.pth")` on `LLM`, or
`await engine.reload_weights("models/rwkv7/updated.pth")` on `AsyncLLM`.

New requests are rejected while active requests drain. The new checkpoint must have the
same parameter names and shapes. Reloading resets active state and selects the
checkpoint-specific disk cache; unchanged checkpoint files can reuse snapshots. If an update
fails, restart the engine with a complete checkpoint before submitting more requests.
