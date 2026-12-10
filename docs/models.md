# Models and chat configuration

[Home](../README.md) · [Serving](serving.md) · [Python API](python.md)

## Checkpoints

Use an official dense RWKV-7 `.pth` checkpoint with head size 64.
Pass the checkpoint file or a directory containing exactly one `.pth` file.
Model dimensions are inferred from the weights; a model configuration file is
not required for architecture loading.

FP16, BF16 and FP32 checkpoint tensors are accepted and converted to BF16 execution
weights. Activations, logits and recurrent state use FP32. Quantized checkpoints,
safetensors files and standalone LoRA/NoRA adapters are not supported. Merge
adapters into a dense official-format checkpoint before loading.

Weights are loaded locally with PyTorch's `weights_only=True` and memory mapping.
Use PyTorch's ZIP-based checkpoint serialization; legacy serialization is
incompatible with memory mapping. jrwkv does not download model files.

## Chat templates and profiles

The official RWKV byte vocabulary is bundled. No `tokenizer.json` or separate
vocabulary file is required.

A minimal model directory is:

```text
models/rwkv7/
└── model.pth
```

Only the checkpoint is required, including for chat. The package includes the
template, tokenizer configuration and three generation profiles from
[RWKV7-G1m-1.5B-20261130](https://www.modelscope.cn/models/RWKV/RWKV7-G1m-1.5B-20261130/files),
revision `8a35bb8bda19be2b0b1e4746ac5c779fd1c3d41d`, under Apache-2.0.
The files are bundled in [tokenizers/defaults](../jrwkv/tokenizers/defaults).
The template is adapted to preserve chat prefixes: the generation prompt ends
with `<think></think` (without the final `>`), which the model completes.
Historical assistant messages use `<think>…</think>` only when their `reasoning`
field is a string, including the empty string. Missing or null `reasoning` adds no
tags. Reasoning and assistant content retain their whitespace. The default G1m
`User✿` / `Bot✿` format requests direct answers; `thinking_mode` can select explicit
or automatic reasoning. Tool conversations use `### Assistant: ` with the same
thinking modes. `fake_cot_mode` continues to select its sampling profile.
No configuration is downloaded at runtime.

For another model family or custom behavior, place overrides beside the checkpoint.
To select a different override directory:

```sh
jrwkv serve models/rwkv7/model.pth --tokenizer configs/rwkv7 --max-num-seqs 4
```

| File | Purpose |
|---|---|
| `chat_template.jinja` | Formats chat messages and the assistant generation prompt |
| `output_template.jinja` | Declares streaming output channels and tool-call syntax |
| `tokenizer_config.json` | Optional template string and special-token strings |
| `generation_config.json` | Default generation profile and optional EOS IDs |
| `tools_generation_config.json` | Generation profile for function tools |
| `fake_think_generation_config.json` | Generation profile for `fake_cot_mode` |
| `config.json` | Optional EOS IDs; not needed to infer model architecture |

Missing files use the bundled defaults. A local generation profile replaces the
corresponding bundled profile; unspecified sampling fields use `SamplingParams`
defaults. Local tokenizer configuration fields override the bundled fields.
Template precedence is local `chat_template.jinja`, then the local
`tokenizer_config.json` template string, then the bundled template.

EOS defaults to token 0. Local `config.json` takes precedence over
`tokenizer_config.json`; a local `generation_config.json` can override both.
Generation-profile `stop_strings` are used as stopping conditions. An explicit
request `stop` overrides them, including an empty list to disable string stops.

HTTP generation and Python generation/chat use these profiles when parameters
are omitted. Explicit non-null request values override profile values. With a
Python `SamplingParams` object, `stop=None` and `stop_token_ids=None` inherit the
selected profile's stopping conditions; empty lists explicitly disable them.

String values for token-ID settings (`eos_token_id` and `stop_token_ids`) interpret
each `<|endoftext|>` as token 0. For example, `"stop_token_ids": ["<|endoftext|>"]`
stops at token 0, just like `"stop_token_ids": [0]`.

JSON loading preserves strings unchanged. Prompts, user/assistant messages,
rendered chat templates and stop strings are ordinary text. This also applies to
`bos_token` and `eos_token` variables inserted into a template. A stop string such
as `A<|endoftext|>B` matches those literal characters; it does not match token 0.
Decoding token 0 produces no visible text. The byte tokenizer does not recognize
special markers.

## Output parsing

`output_template.jinja` controls how the chat API separates content, reasoning and
function calls. Place it beside `chat_template.jinja` (or in the `--tokenizer`
directory) to override the bundled RWKV rules. Existing chat templates still work
without changes and use the bundled output rules when no override is present.
Text completions and the Python generation API continue to return raw decoded text.

The output template receives the same variables as the chat template, plus `prompt`,
the exact rendered input, and an optional `output_context` exported by the chat
template. The bundled chat template uses this to pass its generation prefix and
boundaries directly to the output template. It renders JSON once per request; independent
incremental parsers handle each answer, including `n > 1`. Template compilation and
automaton tables are cached. No Jinja rendering runs per generated token.

| Rule | Meaning |
|---|---|
| `mode` | Initial channel: `content` (default) or `reasoning` |
| `prefix` | Incomplete marker already at the end of the prompt; never echoed |
| `markers` | Map from literal marker strings to `content`, `reasoning` or `tool` |
| `tool_pattern` | Regular expression with JSON payload capture groups, used in `tool` mode |
| `initial` | Optional opening classifier: `prefix`, `begin`, `auto`, `end`, `fallback_skip` |

The bundled rules classify `THINK_PROMPT + generated text` only at the start.
They wait while an opening reasoning marker is still possible, enter reasoning
when it completes, and switch permanently to content at the first closing marker.
Without an opening marker, the ordinary assistant separator is removed and the
remaining text becomes content. Malformed openings discard two Unicode characters.
Once content starts, later `<think>` and `</think>` strings remain literal content.
An unfinished marker is flushed into the current channel when generation ends.

The classifier preserves the distinction between absent reasoning and empty
reasoning: if it entered reasoning, the API includes `reasoning`, even when `""`.
Return that field with assistant history to preserve the model's original prefix.

For example, a model whose generation prompt ends in `: [analysis` can use:

```jinja
{{ {
    'initial': {
        'prefix': ': [analysis', 'begin': ': [analysis]',
        'auto': ': ', 'end': '[/analysis]', 'fallback_skip': 2
    }
} | tojson }}
```

`initial.prefix` is the assistant generation suffix, not the entire conversation.
Its characters participate in classification along with generated characters.
Markers are consumed when complete, even across output chunks. Without `initial`,
custom templates can still use `mode`, `prefix` and the general `markers` map for
channel switching. Prefer distinct markers that do not contain one another.

Tool mode buffers the remainder of the answer until generation finishes. Each
regular-expression match must capture one JSON object or an array of objects with
`name` and optional `arguments` (an object or JSON string). Alternatives can use
separate capture groups; use non-capturing groups for other regex structure.
Malformed calls fall back to ordinary content. The bundled rules enable tool mode
only when tools are supplied; custom templates can make the same choice with `tools`.
To preserve all generated text literally, use an output template containing `{}`.

## Replacing weights

The Python API supports replacing weights with a checkpoint of the same structure.
See [weight replacement](python.md#weight-replacement). There is no HTTP endpoint
for this operation.
