# kvbench: mlx-community/Llama-3.2-1B-Instruct-4bit

Apple M4, 16 GB, macOS 26.6.2 · ctx 4096 · RAM budget 0.3 GB · reference: mlx-lm-nocache

## edits

| engine | TTFT median | first request after restart | speedup vs no cache | reused | decode share | decode tok/s | same reply as no cache | peak memory | SSD read / written | cache on disk |
|---|---|---|---|---|---|---|---|---|---|---|
| purgekv | 0.312 s | 0.505 s | 10.288× | 98% | 70% | 96.4 | 9/9 | 2.38 GB | 0.883 / 0.362 GB | 0.361 GB |
| purgekv-spec | 0.197 s | 0.189 s | 14.441× | 98% | 43% | 339.8 | 9/9 | 2.56 GB | 0.876 / 0.363 GB | 0.363 GB |

## agents

| engine | TTFT median | first request after restart | speedup vs no cache | reused | decode share | decode tok/s | same reply as no cache | peak memory | SSD read / written | cache on disk |
|---|---|---|---|---|---|---|---|---|---|---|
| purgekv | 0.428 s | 1.524 s | 9.124× | 95% | 39% | 77.1 | 9/9 | 2.49 GB | 1.881 / 0.401 GB | 0.401 GB |
| purgekv-spec | 0.332 s | 0.933 s | 9.411× | 95% | 36% | 107.2 | 9/9 | 2.4 GB | 1.0 / 0.402 GB | 0.402 GB |

“Same reply as no cache” compares greedy replies with the reference engine computing each prompt from scratch. A cache hit can legitimately change a reply: the cached keys and values of a reply were computed one token at a time while it was generated, and the reference computes them all at once, so the floating-point results differ slightly. (On mlx-lm, stock's own RAM cache shows such differences too.) Treat a mismatch as a lead to check, not as proof of a bug. The JSON file has every reply and the character where it first differs.

Speedup is the reference's time to first token for the same request divided by the engine's. Peak memory is the server process's phys_footprint (GPU memory included). SSD read and written count only what the server did after it loaded the model. Reused is cached_tokens / prompt_tokens, for engines that report it. Decode share is the time after the first token over the whole request time, summed over the workload; decode tok/s is the tokens after the first over that time. Cache on disk is what the server left in its cache directory, model excluded.
