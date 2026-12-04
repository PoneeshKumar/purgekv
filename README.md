# purgekv

[![lint](https://github.com/PoneeshKumar/purgekv/actions/workflows/lint.yml/badge.svg)](https://github.com/PoneeshKumar/purgekv/actions/workflows/lint.yml)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![Apple Silicon](https://img.shields.io/badge/platform-Apple%20Silicon-black?logo=apple)
![MLX](https://img.shields.io/badge/built%20on-MLX-orange)

**Keep local LLM agents fast on a Mac that can't hold all their chats in RAM.**
`purgekv-server` is `mlx_lm.server` with an SSD tier under its prompt cache. When a
chat is pushed out of RAM or lost to a restart, its KV cache is read back from SSD in
about a second instead of being recomputed, which takes 20–45 s for an 8K-token chat.

## Install

Needs an Apple Silicon Mac and Python 3.10+.

```bash
pip install purgekv
purgekv-server --model mlx-community/Llama-3.2-3B-Instruct-4bit --prompt-cache-bytes 2GB
```

It takes every `mlx_lm.server` flag and serves the same OpenAI-compatible API at
`http://localhost:8080/v1`, so chat apps and agent frameworks work unchanged: point
them at that URL. Add `--kv-bits 8` to halve the bytes stored and read (replies can
differ slightly from full precision). Saved chats live in `~/.cache/purgekv/server`
(`--kv-dir` to change it), up to 20 GB: past that, the chats used least recently are
deleted first (`--disk-gb` to change it, `0` for no limit).

It also gives RAM back. Every chat in the RAM cache is on the SSD too, so when less than
15% of the Mac's RAM is available, the server drops cached chats from RAM, least recently
used first, until it is (all of them at critical memory pressure), and hands MLX's freed
buffers back to macOS. Nothing is lost: a dropped chat is read back in about a second,
and the Mac doesn't swap. `--min-free` sets the percentage; `0` turns it off.

## Results

Four agents sharing one server on a 16 GB M4 (8K-token contexts, RAM for about one):

| Time to first token | Stock mlx_lm.server | **purgekv-server** | **+ `--kv-bits 8`** |
|---|---|---|---|
| Typical agent turn | 29.3 s (recomputes the chat) | **1.33 s** | **1.13 s (26×)** |
| Worst turn | 33.4 s | 2.51 s | **1.19 s** |
| After a server restart | 45.6 s | 1.85 s | **1.35 s** |

- After every reply, the chat is appended to SSD (only new tokens). A chat pushed out
  of RAM, or lost to a restart, is read back instead of recomputed.
- **Think-time prefetch:** while an agent runs a tool, its chat is read back from SSD in
  the background, so its next turn does not wait for the disk.
- `--kv-bits 8` (an mlx-lm flag) caches are stored 8-bit: half the bytes on disk and on
  every reload. Replies can differ slightly from full precision (mlx-lm's trade-off).
- Replies match stock mlx-lm with enough RAM to keep every chat: 20 of 20 turns.

**Faster replies with `--spec` (new, opt-in).** Agents copy: an edit repeats most of the
file it read, a tool call repeats the last one's arguments. With `--spec`, each step looks
up the chat's last tokens in the chat itself and in earlier replies (kept on the SSD, so
they survive restarts), guesses the tokens that followed, and the model checks the guess
in one pass. Replies are the ones the model gives without it. No draft model, so no extra
RAM. Checking guessed tokens costs more on a Mac GPU than on a datacenter GPU (3B on an
M4: 25 ms for 1 token, 185 ms for 16), so the server measures that cost while it runs
and checks only as many as pay off. kvbench, 16 GB M4, replies match no cache in 30 of 30:

| Reply speed (tok/s) | purgekv | **purgekv `--spec`** | Whole workload |
|---|---|---|---|
| `edits`, Llama 3.2 1B | 96 | **340 (3.5×)** | 33.9 s → 15.7 s |
| `agents`, Llama 3.2 1B | 77 | **107 (1.4×)** | 27.7 s → 22.0 s |
| `edits`, Llama 3.2 3B | 33 | **41 (1.24×)** | 36.2 s → 32.1 s |
| `agents`, Llama 3.2 3B | 30 | 30 | 57.9 s → 54.2 s |

`edits` asks each agent to rewrite a function of the file in its context; `agents` replies
are free text. With `--spec`, requests are served one at a time instead of batched, so
it suits one agent (or agents taking turns) better than many at once. Models with
recurrent layers (Qwen3.5) keep batching and don't speculate.

**A real multi-agent task.** Five agents (ideas, code, QA, backtest, paper execution)
building a trading strategy on Qwen3-8B, 1 GB of RAM for their chats: average wait for
the first token **15.7 s → 7.0 s**; agents whose chat had left RAM **21.8 s → 6.9 s**.
Run it yourself: `python examples/trading_agents.py` (paper trading only).

Details: [docs/RESEARCH.md](https://github.com/PoneeshKumar/purgekv/blob/main/docs/RESEARCH.md#k-a-server-for-agents-ssd-tier-prefetch-8-bit-kv-purgekvserverpy-researchbench_serverpy).

## kvbench: test any local server's cache

Does your server actually reuse its KV cache on agent workloads, and does reuse change
the answer? `kvbench` replays the same requests against any OpenAI-compatible server and
measures it. It doesn't depend on any one server: purgekv is just one of the engines it
can test.

```bash
git clone https://github.com/PoneeshKumar/purgekv && cd purgekv && pip install -e .
python -m kvbench --model mlx-community/Llama-3.2-1B-Instruct-4bit --ram-gb 0.3

# another server: give its launch command, with placeholders
python -m kvbench --model M --engines mlx-lm,my-server \
    --engine 'my-server=my-server serve {model} --port {port} --cache-dir {cache_dir}'
```

- **Workloads:**
  - `agents`: agents with their own long contexts take turns, and the server restarts.
  - `sessions`: new sessions share one long system prompt, as coding agents send.
  - `volatile`: the same, but the system prompt's first line changes on every request,
    as some agent harnesses do.
- **Same requests for every engine:** each conversation is built from the reference
  engine's replies.
- **Measured:**
  - time to first token, and the speedup over computing the same prompt from scratch;
  - cached tokens, for engines that report them;
  - whether each greedy reply matches the reply computed with no cache;
  - the server's peak memory (GPU included), the bytes it read from and wrote to the
    SSD, and the size of its cache directory.

Llama 3.2 1B on a 16 GB M4, 4K-token contexts, 0.3 GB of RAM for cached prompts, one
server at a time: stock mlx_lm.server 0.32, purgekv-server, oMLX (2b70b33) with its SSD
cache, vllm-mlx 0.4.1 with `--continuous-batching` and its SSD cache
([full report](https://github.com/PoneeshKumar/purgekv/blob/main/results/kvbench/kvbench-Llama-3.2-1B-Instruct-4bit-20261202-224825.md)):

| Time to first token | mlx-lm | purgekv | oMLX | vllm-mlx |
|---|---|---|---|---|
| `agents`, typical turn | 3.79 s | 0.39 s | 0.49 s | **0.34 s** |
| `agents`, first turn after a restart | 5.16 s | **0.98 s** | 2.34 s | 4.45 s |
| `sessions`, first new session after a restart | 7.33 s | **0.21 s** | 1.29 s | 7.87 s |
| `volatile`, typical request | **8.15 s** | 8.96 s | 8.45 s | 11.21 s |

- purgekv is fastest after a restart; vllm-mlx is fastest while the chats are still in
  memory, but recomputes them after a restart.
- Greedy replies matched the no-cache reference on mlx-lm and purgekv in every request
  (28/28). oMLX matched 4/34 and vllm-mlx 4/34, but they also differ on `volatile`,
  where nothing is reused, so most of the difference comes from how they run the model,
  not from their caches.
- `volatile` showed a gap in purgekv: when the start of every prompt changes, there is
  nothing to reuse, and purgekv still saved every request to the SSD and read saved ones
  back ahead of time (1.3 GB written, never used). Fixed since: purgekv now notices
  prompts that repeat an earlier one under a new start and keeps them in RAM only, as
  stock does. Same run setup, stock vs purgekv: 8.16 s vs 8.38 s, 0.22 GB written
  (the first request only), peak memory 2.84 GB instead of 3.31 GB; `agents` and
  `sessions` unchanged
  ([report](https://github.com/PoneeshKumar/purgekv/blob/main/results/kvbench/kvbench-Llama-3.2-1B-Instruct-4bit-20261202-233726.md)).

## Library: layer-streamed resume

For your own MLX code, purgekv also streams a saved KV cache
from SSD layer by layer, so the GPU starts computing immediately instead of waiting
for the whole cache to load.

<p align="center"><img src="https://raw.githubusercontent.com/PoneeshKumar/purgekv/main/docs/assets/streaming.gif" alt="SSD reads layer i+1 while the GPU computes layer i; resume drops from 0.46 s to 0.29 s" width="800"></p>

| Resume a 6K-token chat from SSD (M4 MacBook, Llama 3.2 3B) | Load, then compute | **Streamed** | |
|---|---|---|---|
| 32-token new message | 0.46 s | **0.29 s** | **1.6× faster** |
| 256-token new message | 1.25 s | **0.99 s** | 1.3× faster |
| Output | | bit-identical | every resume |

### Large chats, and prefetch

Start reading the cache when the user opens the chat or starts typing, and the resume
is compute-only. Measured on the same M4 MacBook (16 GB), Llama 3.2 3B, 32-token message:

| Chat history | Today: load, then compute | Streamed | **Prefetched** | Recompute instead |
|---|---|---|---|---|
| 8K tokens | 0.54 s | 0.32 s | **0.15 s** | 27 s |
| 16K tokens | 0.96 s | 0.63 s | **0.21 s** | 62 s |
| 32K tokens | 1.80 s | 1.40 s | **0.31 s (5.8×)** | 169 s |

Llama 3.2 1B at **64K tokens**: 1.06 s → 0.80 s streamed → **0.19 s prefetched**, against
205 s to recompute. Output was identical to a never-saved cache in every run.
Details, 256-token messages and memory: [docs/RESEARCH.md](https://github.com/PoneeshKumar/purgekv/blob/main/docs/RESEARCH.md#i-large-chats-8k64k-tokens-measured-researchbench_scalepy).

### Try it

```bash
git clone https://github.com/PoneeshKumar/purgekv && cd purgekv
pip install -e .
python examples/demo.py
```

The demo builds a 6K-token chat, saves its KV cache to SSD, and resumes it three ways
with cold reads: load-then-compute, streamed, and prefetched. It prints the times and
checks that the output is identical. Bigger chats: `python research/bench_scale.py`.
Got a different Mac? [Share your numbers](https://github.com/PoneeshKumar/purgekv/issues/new?template=benchmark.yml).

### Use it

```python
from mlx_lm import load
from purgekv.segstore import SegmentKVStore
from purgekv.stream import stream_prefill, prefetch

model, tok = load("mlx-community/Llama-3.2-3B-Instruct-4bit")
store = SegmentKVStore("/path/to/kv-cache", codec="raw")   # append-only SSD tier

store.save("chat-1", cache)              # after each turn: writes only the new tokens
store.compact("chat-1")                  # optional, while idle: merge small segments
store.save_index()                       # survive a restart: SegmentKVStore.open(root)

p = prefetch(model, store, "chat-1")     # when the chat is opened / the user types
cache, logits = stream_prefill(model, store, "chat-1", new_tokens, prefetched=p)
```

**Shared prompts:** cache a long system prompt or document once, then
`store.fork("doc", "chat-7")` starts a chat from it without copying. Four chats on one
32K-token prompt used 3.9 GB of disk instead of 15.2 GB.

`codec="raw"` is lossless. `codec="q8"` halves SSD space and reads, but it is lossy:
it changed the greedy output in 3 of 6 short resumes in our tests.

## How streaming works

<img src="https://raw.githubusercontent.com/PoneeshKumar/purgekv/main/docs/assets/timeline.png" alt="Timeline: load then compute takes 0.46 s; streamed takes 0.29 s" width="800">

Mac LLM servers (oMLX, LM Studio's mlx-engine, vllm-mlx) resume a chat in two steps:
load the entire cache from SSD, then run the new message through the model. Time to
first token is **load + compute**.

But layer *i* only needs layer *i*'s cache, and only when the forward pass reaches
it. `stream_prefill` starts the forward pass at once. Four I/O threads read each
layer's keys and values with the page cache bypassed. The main thread hands each
layer to the GPU with `mx.async_eval`, so the GPU computes layer *i* while layer
*i + 1* is still arriving. Time to first token becomes about **max(load, compute)**.

On Apple Silicon, unified memory means the bytes read from SSD land in memory the
GPU reads directly, with no host-to-device copy to schedule. The gain is largest when
load and compute take similar time: short messages, like agent tool results and quick
replies. Long prompts are compute-bound, so the gain fades.

Layer-wise KV loading is established on NVIDIA servers (LMCache). purgekv brings it
to MLX on the Mac.

## Supported models

purgekv-server works with any model `mlx_lm.server` runs. Layers that grow with the chat
(full attention, plain or `--kv-bits 8`) are appended to SSD a turn at a time. Every
other layer type (sliding window, linear attention / recurrent state, anything mlx-lm
adds) is saved whole with mlx-lm's own `save_prompt_cache`; those layers have a fixed
size, so the snapshot stays small.

| Model family | Cache layout | purgekv-server | Streaming library |
|---|---|---|---|
| Llama 3.x, Qwen3, Mistral… | full attention | Tested: Llama 3.2 1B/3B, Qwen3-8B | Supported |
| Gemma 3 | sliding window + full attention | Tested: Gemma 3 1B, 17.3 s → 1.99 s per agent turn | Refused with a clear error |
| Qwen3.5 | linear attention + full attention | Tested: Qwen3.5 0.8B, 12.3 s → 0.94 s | Refused with a clear error |
| Anything else mlx-lm runs | any | Expected to work (untested) | `check_supported(model)` tells you |

A chat whose cache cannot be rewound (a full sliding window, a recurrent state) is reused
only at exactly the length it was saved, the same rule as mlx-lm's RAM cache, which saves
a checkpoint at the end of each prompt for this. Models with no full-attention layer at
all stay in RAM only. Replies matched stock mlx-lm with RAM for every chat in 20 of 20
turns on both Gemma 3 and Qwen3.5.

## Tests

```bash
pip install -e ".[dev]"
pytest                                   # fast, no model download
PURGEKV_MODEL_TESTS=1 pytest             # also runs streaming on real models
```

## The research behind it

purgekv started as an investigation into LLM memory on the Mac. Some findings:

- Keeping idle chats' KV caches in RAM pushed 3–5 GB to swap when a big app opened.
- An SSD tier that writes only new tokens cut SSD writes 7.5× against rewriting the whole cache.
- Letting the macOS kernel purge idle caches (purgeable memory) does **not** work: it deletes them before it ever signals memory pressure.

The full log, with every experiment, negative result and raw data, is in
[docs/RESEARCH.md](https://github.com/PoneeshKumar/purgekv/blob/main/docs/RESEARCH.md).

## Limits

Tested on one M4 MacBook (16 GB). The disk limit counts only the models the server has
loaded since it started; delete `--kv-dir` to clear everything. The newest chat is always
kept, even if it alone is larger than `--disk-gb`. Models whose cache cannot be
rewound keep each prompt checkpoint on disk (4 Qwen3.5 agents with 8K-token chats: 1.6 GB).
With chat templates that rewrite earlier replies (Qwen3 drops the empty `<think></think>`),
each save also rewrites the previous turn, so SSD writes are about 2× the minimum.
The `--min-free` RAM release has been tested with a forced threshold and in unit tests,
not yet under real memory pressure; it checks memory at most every 2 seconds, after
each saved reply. `--spec` has been measured on Llama 3.2 1B and 3B only; its gain on 3B
is well below 1B's, and it learns check costs afresh after each restart.

## License

MIT
