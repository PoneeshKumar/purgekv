# kvbench: mlx-community/Llama-3.2-1B-Instruct-4bit

Apple M4, 16 GB, macOS 26.6.2 · ctx 4096 · RAM budget 0.3 GB · reference: mlx-lm-nocache

## agents

| engine | TTFT median | first request after restart | speedup vs no cache | reused | same reply as no cache | peak memory | SSD read / written | cache on disk |
|---|---|---|---|---|---|---|---|---|
| mlx-lm | 3.831 s | 4.379 s | 0.946× | 1% | 16/16 | 2.22 GB | 0.0 / 0.0 GB | 0.0 GB |
| purgekv | 0.395 s | 1.031 s | 8.732× | 95% | 16/16 | 2.98 GB | 2.646 / 0.555 GB | 0.554 GB |

## sessions

| engine | TTFT median | first request after restart | speedup vs no cache | reused | same reply as no cache | peak memory | SSD read / written | cache on disk |
|---|---|---|---|---|---|---|---|---|
| mlx-lm | 0.164 s | 6.965 s | 44.382× | 100% | 6/6 | 2.1 GB | 0.092 / 0.0 GB | 0.0 GB |
| purgekv | 0.143 s | 0.213 s | 49.165× | 100% | 6/6 | 2.48 GB | 1.074 / 0.223 GB | 0.223 GB |

## volatile

| engine | TTFT median | first request after restart | speedup vs no cache | reused | same reply as no cache | peak memory | SSD read / written | cache on disk |
|---|---|---|---|---|---|---|---|---|
| mlx-lm | 8.163 s | 8.378 s | 0.968× | 1% | 6/6 | 2.41 GB | 0.317 / 0.0 GB | 0.0 GB |
| purgekv | 8.383 s | 8.62 s | 0.952× | 1% | 6/6 | 2.84 GB | 0.654 / 0.216 GB | 0.216 GB |

“Same reply as no cache” compares greedy replies with the reference engine computing each prompt from scratch. A cache hit can legitimately change a reply: the cached keys and values of a reply were computed one token at a time while it was generated, and the reference computes them all at once, so the floating-point results differ slightly. (On mlx-lm, stock's own RAM cache shows such differences too.) Treat a mismatch as a lead to check, not as proof of a bug. The JSON file has every reply and the character where it first differs.

Speedup is the reference's time to first token for the same request divided by the engine's. Peak memory is the server process's phys_footprint (GPU memory included). SSD read and written count only what the server did after it loaded the model. Reused is cached_tokens / prompt_tokens, for engines that report it. Cache on disk is what the server left in its cache directory, model excluded.
