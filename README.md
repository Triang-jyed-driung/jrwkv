# jrwkv

[中文](README_CN.md)

jrwkv runs RWKV-7 language models on a single NVIDIA GPU, with a Python API
and HTTP endpoints for text completion and chat. It is derived from
[irwkv](https://github.com/rwkv-org/irwkv/).

It loads official dense `.pth` checkpoints and supports continuous batching,
streaming responses, prompt caching and request cancellation. The RWKV vocabulary
and default chat configuration are included, so only a checkpoint is required.

## Installation

Requirements:

- Python 3.11 or newer.
- CUDA-enabled PyTorch 2.5 or newer, with a Python version supported by that release.
- An NVIDIA GPU with compute capability 8.0 or newer and sufficient VRAM.
- A CUDA Toolkit compatible with your PyTorch build, a C++ compiler and Ninja.

Install CUDA-enabled PyTorch for your environment first. Make sure `nvcc --version`
works and `torch.cuda.is_available()` returns `True`. From the repository root:

```sh
python -m pip install 'setuptools>=77' wheel ninja
python -m pip install --no-build-isolation ./rwkv_native/production
python -m pip install --no-build-isolation ./rapid-sampling
python -m pip install '.[serve]'
```

For Python-only text generation, replace the last command with
`python -m pip install .`. For Python chat, use `python -m pip install '.[chat]'`.

Native extensions compile during installation or first use, so the first startup
can take longer. No Rust toolchain is needed.

## Prepare a model

Download an official dense RWKV-7 `.pth` checkpoint and place it at
`models/rwkv7/model.pth`, or substitute your own path in the examples.
jrwkv does not download weights automatically.

Both text completion and chat work with just the checkpoint. The bundled template
and generation profiles come from RWKV7-G1m. To customize them, place configuration
files beside the checkpoint or select a directory with `--tokenizer`.
See [model and chat configuration](docs/models.md).

## Start a server

```sh
jrwkv serve models/rwkv7/model.pth --served-model-name rwkv7 --max-num-seqs 4
```

For a model that needs two GPUs, add `--device cuda:0,cuda:1`. This uses a
layer pipeline with local state on each GPU and per-stage decode graphs.
See [two-GPU serving](docs/serving.md#two-gpu-layer-pipeline) for microbatch options.

For a browser chat UI, install `python -m pip install '.[serve,ui]'`, keep the API
server running, and run `jrwkv-chat` in another terminal. Open
`http://127.0.0.1:7860` for streaming chat, saved history and generation settings.

To stop, press `Ctrl+C` in each of the API and UI terminals. For background
processes, use `kill -TERM PID`; stop both processes separately. Exiting the API
process releases model VRAM. See [stopping services](docs/serving.md#stop-the-services).

The server listens on `http://127.0.0.1:8000`. Send a text completion request:

```sh
curl http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"rwkv7","prompt":"The sky is","max_tokens":64}'
```

For chat, use `/v1/chat/completions`:

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"rwkv7","messages":[{"role":"user","content":"Hello!"}],"max_tokens":128}'
```

Add `"stream": true` to receive server-sent events.
Prefix caching keeps 8 disk snapshots by default in `/tmp/.jrwkv`. Set
`--prefix-cache-slots` to change the LRU limit (0 disables caching), or
`--prefix-cache-dir` to choose another directory.
Execution defaults to the native consistency path (`--consistency strict`). Use
`--consistency none` to enable inference acceleration with shape-dependent arithmetic.
See [serving](docs/serving.md) for authentication, capacity settings and API support.

## Generate from Python

```python
from jrwkv import LLM, SamplingParams

with LLM("models/rwkv7/model.pth", max_num_seqs=4) as model:
    results = model.generate(
        ["The sky is", "Once upon a time"],
        SamplingParams(max_tokens=64, temperature=0.8),
    )
    for result in results:
        print(result.text)
```

See [Python API](docs/python.md) for chat, asynchronous streaming and weight replacement.

## Supported models

Execution uses BF16 weights and FP32 recurrent state. Quantized checkpoints and
standalone LoRA/NoRA adapters are not supported; merge adapters into a dense
checkpoint before loading. A single instance uses one GPU. For multiple GPUs,
run separate instances and route requests between them.

The HTTP API supports text Completions and Chat Completions. Set `"n": 4` to
request four answers, including in streaming mode. Multimodal input, Responses API, logprobs and constrained decoding are
not implemented.
