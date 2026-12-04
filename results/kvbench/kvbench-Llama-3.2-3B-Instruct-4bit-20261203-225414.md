# kvbench: mlx-community/Llama-3.2-3B-Instruct-4bit

Apple M4, 16 GB, macOS 26.6.2 · ctx 3072 · RAM budget 0.3 GB · reference: mlx-lm-nocache

## edits

| engine | TTFT median | first request after restart | speedup vs no cache | reused | decode share | decode tok/s | same reply as no cache | peak memory | SSD read / written | cache on disk |
|---|---|---|---|---|---|---|---|---|---|---|
| purgekv | 0.398 s | 1.452 s | 13.882× | 98% | 44% | 33.3 | 6/6 | 4.33 GB | 3.205 / 0.482 GB | 0.481 GB |
| purgekv-spec | 0.436 s | 1.595 s | 15.048× | 98% | 40% | 41.4 | 6/6 | 4.03 GB | 2.892 / 0.486 GB | 0.486 GB |

## agents

| engine | TTFT median | first request after restart | speedup vs no cache | reused | decode share | decode tok/s | same reply as no cache | peak memory | SSD read / written | cache on disk |
|---|---|---|---|---|---|---|---|---|---|---|
| purgekv | 1.444 s | 2.367 s | 8.963× | 93% | 39% | 30.3 | 6/6 | 5.57 GB | 6.702 / 0.768 GB | 0.767 GB |
| purgekv-spec | 1.198 s | 2.396 s | 10.021× | 93% | 42% | 30.2 | 6/6 | 4.72 GB | 4.362 / 0.772 GB | 0.772 GB |

“Same reply as no cache” compares greedy replies with the reference engine computing each prompt from scratch. A cache hit can legitimately change a reply: the cached keys and values of a reply were computed one token at a time while it was generated, and the reference computes them all at once, so the floating-point results differ slightly. (On mlx-lm, stock's own RAM cache shows such differences too.) Treat a mismatch as a lead to check, not as proof of a bug. The JSON file has every reply and the character where it first differs.

Speedup is the reference's time to first token for the same request divided by the engine's. Peak memory is the server process's phys_footprint (GPU memory included). SSD read and written count only what the server did after it loaded the model. Reused is cached_tokens / prompt_tokens, for engines that report it. Decode share is the time after the first token over the whole request time, summed over the workload; decode tok/s is the tokens after the first over that time. Cache on disk is what the server left in its cache directory, model excluded.
