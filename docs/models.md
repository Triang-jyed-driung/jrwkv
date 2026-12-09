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
Historical assistant messages use the complete `<think></think>` prefix, and
assistant content retains its whitespace. The default G1m `User✿` / `Bot✿` format
therefore requests direct answers without a reasoning section. Tool conversations
remain supported; `fake_cot_mode` selects its sampling profile. Use a custom
template to request reasoning. No configuration is downloaded at runtime.

For another model family or custom behavior, place overrides beside the checkpoint.
To select a different override directory:

```sh
jrwkv serve models/rwkv7/model.pth --tokenizer configs/rwkv7 --max-num-seqs 4
```

| File | Purpose |
|---|---|
| `chat_template.jinja` | Formats chat messages and the assistant generation prompt |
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

JSON configuration strings interpret each `<|endoftext|>` as token 0. This applies
to JSON-defined template literals, special-token values and stopping conditions.
For example, the stop string `A<|endoftext|>B` matches text `A`, then token 0, then
text `B` in that order. It does not match ordinary text `AB` or the literal marker.

Prompt text and user/assistant messages always treat `<|endoftext|>` as ordinary
text. Literal text in a standalone Jinja file also remains ordinary text; use the
JSON-configured `bos_token` or `eos_token` variable to insert token 0. Decoding token
0 produces no visible text. The byte tokenizer does not recognize special markers.

## Replacing weights

The Python API supports replacing weights with a checkpoint of the same structure.
See [weight replacement](python.md#weight-replacement). There is no HTTP endpoint
for this operation.
