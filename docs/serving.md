# Serving

[Home](../README.md) · [Python API](python.md) · [Models](models.md)

## Start and configure

```sh
jrwkv serve models/rwkv7/model.pth \
  --served-model-name rwkv7 \
  --max-num-seqs 4 \
  --max-model-len 16384
```

The request's `model` must match `--served-model-name`. Use `--tokenizer configs/rwkv7`
if the chat template and generation profiles are stored separately from the weights.
Run `jrwkv serve --help` for all options.

| Option | Default | Purpose |
|---|---|---|
| `--host` | `127.0.0.1` | Listening address |
| `--port` | `8000` | HTTP port |
| `--device` | `cuda:0` | GPU, or two pipeline devices such as `cuda:0,cuda:1` |
| `--pipeline-microbatch-size` | Whole active batch | Optional decode microbatch size for two GPUs |
| `--consistency` | `strict` | Native consistency path; `none` permits inference acceleration |
| `--served-model-name` | `rwkv7` | Model name accepted by the API |
| `--max-num-seqs` | `64` | Concurrent active sequences |
| `--max-num-batched-tokens` | `4096` | Token budget per scheduling iteration |
| `--prefill-chunk-size` | `4096` | Maximum prompt chunk per sequence |
| `--max-model-len` | `16384` | Maximum prompt plus requested output length |
| `--max-queue-size` | `1024` | Request capacity |
| `--prefix-cache-slots` | `8` | LRU disk snapshot limit per model; zero disables caching |
| `--prefix-cache-dir` | `/tmp/.jrwkv` | Persistent prefix-state cache directory |
| `--enforce-eager` | Off | Disable decode CUDA graphs |

Each scheduling round executes its prefill batch first, then its decode batch.
The GPU worker decodes each sampled token and checks all stop conditions before
scheduling further computation for that request. Stop strings use a cached
Aho–Corasick automaton with independent incremental matching state per request,
including matches spanning tokens and configured token-0 markers.
Requests completing prefill join decode immediately in the same round, unless
their first sampled token already finishes the request.
Decode retains one token of budget per active sequence and uses a CUDA graph
when eligible. Prefill requests rotate fairly and do not wait for a full batch.

Prefill model calls process at most 4096 tokens per sequence. If a call runs out
of GPU memory, its chunk limit falls to the next smaller power of two and the
unprocessed tokens are retried. The reduced limit is shared with the scheduler and retained for this instance;
an OOM at one token is propagated. Scheduling budgets may produce smaller chunks.

Keep `--max-model-len` within the model's intended context length.
The default `--consistency strict` preserves the native backend's batch/chunk
consistency guarantees within the same hardware and software environment.
Use `--consistency none` for its inference acceleration path, which can change
arithmetic with batch or chunk shape and produce different results. This is a
startup setting; both paths use BF16 weights and FP32 state and support CUDA graphs.

Active sequences and CUDA graphs consume VRAM in addition to weights.
Start with a small `--max-num-seqs` and increase it as memory permits. Eager mode
can reduce graph-related memory use. Cached snapshots reside on disk and are
loaded into an active slot on a hit.
Decode uses the smallest captured graph that fits the active batch, without
splitting the batch. Unused rows use temporary state and their outputs are discarded.
You can specify `--max-num-seqs 1,2,4` to capture those graph sizes with a maximum
concurrency of 4; three active requests use the four-row graph. Python APIs accept
`max_num_seqs=[1, 2, 4]`. A single integer retains automatic graph-size selection.
Prefix cache lookup incrementally hashes candidate text prefixes with SHA-1 and
selects the longest matching hash, without comparing token IDs. On a hit,
the cached token sequence is retained and only the remaining bytes are encoded,
including when the boundary falls inside a newly tokenized token. Token 0 is
preserved as a separate marker; invalid UTF-8 is never merged through replacement
characters. This can change tokenization and generated output compared with a
cold request. Reported prompt usage retains the submitted token count.
An exact prompt-cache hit restores the saved logits and samples immediately,
without recomputing the final prompt token. Cached state includes recurrent state,
last logits and sampling penalties; RNG storage is limited to the maximum concurrency.
Snapshots are named by their 40-character text SHA-1, under a subdirectory keyed
by checkpoint path, size, modification time and consistency mode. They survive
server restarts until LRU eviction or deletion; `/tmp` may be cleared by the OS.
Startup skips unreadable or structurally invalid snapshots, logs a warning and
attempts to remove them. Restore also checks metadata, payload length and model
layout before copying state. An invalid snapshot becomes a cache miss: the request
keeps its original token sequence and runs normal prefill. Snapshot validation does
not checksum the FP32 payload, so it does not detect arbitrary same-size data changes.
Each file has a versioned header, JSON metadata and a 64-byte-aligned contiguous
FP32 payload. Each active slot also stores all internal states, logits and
penalties contiguously, allowing a single CPU/GPU transfer per save or restore.
RNG is temporary execution state, not part of cache snapshots. Unused graph rows
may advance their RNG normally; their sampling results are discarded.

## Measure HTTP decode throughput

The benchmark loads a separate model and runs a local chat server and client.
Use a GPU with enough free memory for the model and the requested batch size.
This command sends 192 simultaneous single-answer requests.

```sh
python tools/benchmark_api.py models/rwkv7/model.pth --batch-size 192 --consistency none
```

Add `--stream` to measure SSE, or `--n 4` to send 48 requests with four choices
each. The benchmark uses one graph size, disables prefix caching and ignores EOS
to keep the output length fixed. Pass `--stop` for each text stop to test.
Throughput includes HTTP and prefill. The median and p95 gaps measure time
between successive full-batch decode calls in the worker. They exclude work
inside the model runner, including graph input preparation.

## Two-GPU layer pipeline

To serve a checkpoint that exceeds one GPU's memory:

```sh
jrwkv serve models/rwkv7/model.pth --device cuda:0,cuda:1 \
  --max-num-seqs 4 --max-model-len 65536
```

The native backend places the first half of the layers on the first GPU and the
remaining layers and output head on the second. Each GPU retains its own recurrent
states; only hidden activations and the first layer's value cross the boundary.
At startup the pipeline verifies cross-device copies. If copied values differ,
it logs a warning and routes transfers through host memory, which can reduce throughput.
Prefill uses bounded temporal microbatches and separate stage workers. Decode uses
per-stage CUDA graphs; `--enforce-eager` disables them for diagnostics. Graphs are
captured on first use, so warm up the batch sizes before measuring latency.
Decode keeps the active batch intact by default to reuse weights across rows.
Use `--pipeline-microbatch-size 1` or `2` to overlap smaller decode microbatches;
this is not necessarily faster for B=1,2,4 because each microbatch reads the weights
again. Prefill still overlaps temporal chunks and batch rows independently.

The default consistency mode remains `strict`. One sequence's next token depends
on its previous output, so B=1 cannot overlap successive decode tokens across the
two stages. More sequences allow microbatch overlap, but small-batch performance
also depends on weight bandwidth and inter-GPU transfers.

State snapshots remain compact, with one allocation and bulk transfer per GPU.
Pipeline caches use a separate namespace from single-GPU snapshots. Specifying
one device retains the existing single-GPU execution and cache format.

For RWKV7-G1m 13.3B (2026-11-30), two RTX 4090s measured the following decode
throughput with BF16 weights, FP32 state and whole-batch stage graphs:

| Total batch | `strict` tokens/s | `none` tokens/s |
|---|---:|---:|
| 1 | 31.1 | 38.9 |
| 2 | 53.3 | 62.3 |
| 4 | 99.9 | 125.3 |

These are aggregate rates from the median of 32 warmed decode steps, including
sampling and CPU token delivery but excluding HTTP transport and prefill, using
PyTorch 2.15 / CUDA 13.4. At B=4, splitting into two-row microbatches instead gave
71.3 (`strict`) and 83.2 (`none`) tokens/s. Results depend on hardware and workload.
Reproduce the microbatch comparison without starting a server:

```sh
python tools/benchmark_pipeline.py models/rwkv7/model.pth \
  --device cuda:0,cuda:1 --consistency strict --output pipeline-benchmark.json
```

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Service health |
| GET | `/v1/models` | Served model name |
| POST | `/v1/completions` | Text or token-ID prompt |
| POST | `/v1/chat/completions` | Text-message conversation |
| POST | `/tokenize` | Token IDs and count for a text prompt |
| GET | `/metrics` | Active requests, completed requests and output-token counters |

Both generation endpoints require `model`. Completions accepts one string or one
array of token IDs as `prompt`; it does not accept a batch of text prompts.
Chat requires a nonempty `messages` array and uses the [bundled configuration](models.md)
unless you provide overrides.
Set `n` to request multiple outputs (default: 1). Each answer has its own
`choices[].index`, starting at zero. For example, add `"n": 4` to a chat request
to generate four answers. Up to `--max-num-seqs` sequences run at once; additional
answers queue for a slot. `n` must be a positive integer no greater than
`--max-queue-size`, and all answers must fit the available request capacity.
For example, with six active slots, a running `n=5` request leaves one slot for
a second `n=4` request. Each completed answer frees a slot for the next queued
answer; the second request does not wait for the entire first request to finish.

Each request processes its prompt once, even with `--prefix-cache-slots 0`.
Before sampling the first token, the server copies the recurrent state and logits
to the active choices. If more choices are queued, the server keeps one snapshot
in host memory until all of them have started or been cancelled.

Both generation endpoints accept `"stop_on_repetition": true` (default: false).
An answer stops when the same 20-token sequence occurs three times, including
overlapping occurrences. For example, 22 identical generated tokens trigger it.
Prompt tokens are excluded, and each choice tracks repetitions independently.
The triggering token is included and the finish reason is `"stop"`.

Streaming events may interleave answers; assemble each one by its index.
`max_tokens` applies to each answer. Usage counts the prompt once and sums output
tokens across all answers. A supplied seed gives answer `i` seed `(seed + i) % 2**63`;
without a seed, answers use independent random seeds. Greedy answers can be identical.
Disconnecting cancels all unfinished answers; failure of one answer cancels the rest.

```sh
curl http://127.0.0.1:8000/tokenize \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Hello, world!"}'
```

## Streaming and sampling

For streaming, set `stream` to `true`. Responses use SSE and finish with
`data: [DONE]`. Set `stream_options.include_usage` to `true` for a final usage event.

```sh
curl -N http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"rwkv7","prompt":"The sky is","max_tokens":64,"stream":true,"stream_options":{"include_usage":true}}'
```

Sampling controls include `temperature`, `top_p`, `top_k`, `presence_penalty`,
`frequency_penalty`, `penalty_decay`, `seed`, `stop`, `stop_token_ids` and `ignore_eos`.
Temperature zero selects greedy decoding. Explicit non-null values override the
model's generation profile. RWKV's decaying penalties differ from OpenAI frequency counts.

Omitted or null stopping controls inherit the profile; `stop: []` and
`stop_token_ids: []` clear the respective defaults. In `stop_token_ids`, the string
`"<|endoftext|>"` represents token 0. In `stop`, prompts, messages and rendered
templates, it remains literal text. `ignore_eos: true` does not disable explicit
stopping conditions.

If omitted, the output limit is 16 tokens for Completions and 128 for Chat.
Chat also accepts `max_completion_tokens`, which takes precedence over `max_tokens`.
Prompt length plus the requested output limit must fit `--max-model-len`.

Chat can return `reasoning` and function `tool_calls` when supported by the model
and template. Tool choice supports `auto` and `none`; jrwkv returns calls for the
client to execute. Bundled profiles cover tool use and
`chat_template_kwargs.fake_cot_mode`; custom profiles can override them.

Set `chat_template_kwargs.thinking_mode` to choose the generation prefix:

| Mode | Colon format | `✿` format |
|---|---|---|
| `think` | `Assistant: <think` | `Bot✿<think` |
| `auto` | `Assistant:` | `Bot✿` |
| `fake` (default) | `Assistant: <think></think` | `Bot✿<think></think` |

The model completes the prefix. Reasoning is returned in
`choices[i].message.reasoning`, or `choices[i].delta.reasoning` for streaming.
Content remains in `content`. After content starts, later thinking tags are literal
text. Empty reasoning is returned as `""`; a response that never enters reasoning
omits the field. The Gradio UI currently displays only `content`.

Pass returned `reasoning` along with assistant history. A string wraps the reasoning
in `<think>…</think>`, `""` inserts `<think></think>`, and null or omission inserts
no thinking tags. For example:

```json
{
  "model": "rwkv7",
  "messages": [
    {"role": "user", "content": "Q1"},
    {"role": "assistant", "reasoning": "Previous reasoning", "content": "A1"},
    {"role": "user", "content": "Q2"}
  ],
  "chat_template_kwargs": {"thinking_mode": "auto"}
}
```

Unknown fields and unimplemented controls, including `best_of`, `echo`,
`logprobs` and `min_p`, are ignored with server-side warnings. Invalid values for
supported fields return errors. This is a subset of the OpenAI API; Responses,
multimodal input and constrained decoding are not supported.

## Authentication and deployment

Set `JRWKV_API_KEY` before startup or pass `--api-key`. Clients then send
`Authorization: Bearer <key>` on every route except `/health`.

```sh
export JRWKV_API_KEY='replace-with-your-key'
jrwkv serve models/rwkv7/model.pth --max-num-seqs 4
```

The default listener accepts local connections. Use `--host 0.0.0.0` to listen on
other interfaces; place TLS and public access controls at a reverse proxy.
Request bodies are limited to 1 MiB. Full request capacity returns HTTP 429.
Slow consumers can be cancelled; clients should read streaming responses promptly.

Prefix caching is shared within an instance. Use separate instances when callers
need isolated caches. Select available devices and a different port when starting
additional instances.

## Gradio chat UI

Install the optional UI, run the API server, then start the chat UI in another terminal:

```sh
python -m pip install '.[serve,ui]'
jrwkv-chat
```

Open `http://127.0.0.1:7860`. The UI uses Gradio's chat interface with streaming and
browser-saved history, connected to `http://127.0.0.1:8000/v1` by default.
File uploads are disabled. The default output limit is 8192 tokens and repetition
detection is enabled; both can be changed in the UI.
Expand the generation settings below the chat to set output length, sampling,
penalties, seed, stop strings/token IDs and repetition detection for each turn.
Stop lists accept JSON arrays (for example `["\nUser:"]`); leave them blank to
inherit the server defaults, or enter `[]` to disable that list.
Set `JRWKV_API_URL`, `JRWKV_MODEL` and `JRWKV_API_KEY` to override the API connection;
`JRWKV_UI_HOST` and `JRWKV_UI_PORT` control the UI listener. Gradio is optional and
is not required to run the jrwkv API server.
The source-tree entry `python examples/gradio_chat.py` remains available.

## Stop the services

For foreground launches, press `Ctrl+C` in the API terminal and in the Gradio
terminal. The API and UI run as independent processes. Closing a browser tab
leaves both services running; exiting the API process releases model VRAM.

For background launches, find the relevant process IDs:

```sh
pgrep -af 'jrwkv[.]cli serve|jrwkv serve|jrwkv-chat|examples/gradio_chat[.]py'
```

Check the model path and command in the output to identify your instance, then
run `kill -TERM PID` for each of its UI and API processes, replacing `PID` with
the displayed number. Wait for the processes to exit. Requests in progress may
be interrupted. Prefix-cache files remain on disk for subsequent starts.
