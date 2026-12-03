# kvbench: mlx-community/Llama-3.2-1B-Instruct-4bit

Apple M4, 16 GB, macOS 26.6.2 · ctx 4096 · RAM budget 0.3 GB · reference: mlx-lm-nocache

## agents

| engine | TTFT median | first request after restart | speedup vs no cache | reused | same reply as no cache | peak memory | SSD read / written | cache on disk |
|---|---|---|---|---|---|---|---|---|
| mlx-lm | 3.787 s | 5.164 s | 1.017× | 1% | 16/16 | 2.23 GB | 0.448 / 0.0 GB | 0.0 GB |
| purgekv | 0.39 s | 0.979 s | 9.602× | 95% | 16/16 | 2.98 GB | 2.53 / 0.555 GB | 0.554 GB |
| omlx | 0.485 s | 2.341 s | 8.31× | 91% | 4/16 | 2.41 GB | 1.019 / 0.513 GB | 0.545 GB |
| vllm-mlx | 0.342 s | 4.448 s | 5.602× | — | 4/16 | 3.24 GB | 0.046 / 0.0 GB | 0.0 GB |

## sessions

| engine | TTFT median | first request after restart | speedup vs no cache | reused | same reply as no cache | peak memory | SSD read / written | cache on disk |
|---|---|---|---|---|---|---|---|---|
| mlx-lm | 0.143 s | 7.331 s | 48.016× | 100% | 6/6 | 2.1 GB | 0.0 / 0.0 GB | 0.0 GB |
| purgekv | 0.138 s | 0.21 s | 47.564× | 100% | 6/6 | 2.3 GB | 1.075 / 0.223 GB | 0.222 GB |
| omlx | 0.293 s | 1.291 s | 21.665× | 98% | 0/6 | 2.02 GB | 0.001 / 0.0 GB | 0.209 GB |
| vllm-mlx | 0.2 s | 7.872 s | 30.342× | — | 0/6 | 2.14 GB | 0.044 / 0.0 GB | 0.0 GB |

## volatile

| engine | TTFT median | first request after restart | speedup vs no cache | reused | same reply as no cache | peak memory | SSD read / written | cache on disk |
|---|---|---|---|---|---|---|---|---|
| mlx-lm | 8.152 s | 8.738 s | 0.857× | 1% | 6/6 | 2.42 GB | 1.119 / 0.0 GB | 0.0 GB |
| purgekv | 8.961 s | 10.862 s | 0.8× | 1% | 6/6 | 3.3 GB | 1.466 / 1.292 GB | 1.291 GB |
| omlx | 8.452 s | 8.55 s | 0.86× | 0% | 0/6 | 2.48 GB | 1.428 / 0.639 GB | 1.259 GB |
| vllm-mlx | 11.212 s | 13.599 s | 0.683× | — | 0/6 | 2.7 GB | 0.045 / 0.0 GB | 0.0 GB |

“Same reply as no cache” compares greedy replies with the reference engine computing each prompt from scratch. A cache hit can legitimately change a reply: the cached keys and values of a reply were computed one token at a time while it was generated, and the reference computes them all at once, so the floating-point results differ slightly. (On mlx-lm, stock's own RAM cache shows such differences too.) Treat a mismatch as a lead to check, not as proof of a bug. The JSON file has every reply and the character where it first differs.

Speedup is the reference's time to first token for the same request divided by the engine's. Peak memory is the server process's phys_footprint (GPU memory included). SSD read and written count only what the server did after it loaded the model. Reused is cached_tokens / prompt_tokens, for engines that report it. Cache on disk is what the server left in its cache directory, model excluded.
