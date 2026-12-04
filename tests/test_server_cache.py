"""SSD tier for mlx_lm.server's prompt cache, on synthetic caches (no model download)."""
import os

import mlx.core as mx
import pytest
from mlx_lm.models.cache import KVCache, QuantizedKVCache

from purgekv.segstore import SegmentKVStore
from purgekv.server import SSDPromptCache

from test_segstore import LAYERS, HEADS, DIM, grow, live

M = "test-model"
GB = 1 << 30


@pytest.fixture(autouse=True)
def plenty_of_ram(monkeypatch):
    """Tests must not depend on how much RAM this Mac has free right now."""
    import purgekv.server as srv
    monkeypatch.setattr(srv, "memory", lambda: (100, False))


def chat(n, seed, quant=False):
    cache = grow([KVCache() for _ in range(LAYERS)], n, seed, mx.bfloat16)
    if quant:
        cache = [c.to_quantized(group_size=64, bits=8) for c in cache]
    return cache


def same(a, b):
    if isinstance(a[0], QuantizedKVCache):
        return all(mx.array_equal(x[..., :ca.offset, :], y[..., :cb.offset, :]).item()
                   for ca, cb in zip(a, b) for x, y in zip((*ca.keys, *ca.values), (*cb.keys, *cb.values)))
    return all(mx.array_equal(k, k2).item() and mx.array_equal(v, v2).item() for (k, v), (k2, v2) in zip(live(a), live(b)))


def test_quantized_cache_round_trip_is_exact_and_half_size(tmp_path):
    full, q = chat(512, 1), chat(512, 1, quant=True)
    s = SegmentKVStore(str(tmp_path / "q"))
    s.save("c", q[:])
    k = mx.random.normal((1, HEADS, 40, DIM), key=mx.random.key(9)).astype(mx.bfloat16)
    for c in q:
        c.update_and_fetch(k, k)  # an appended turn
    s.save("c", q)
    r = s.load("c")
    assert isinstance(r[0], QuantizedKVCache) and r[0].offset == 552 and same(q, r)
    f = SegmentKVStore(str(tmp_path / "f"))
    f.save("c", full)
    qb = sum(m["nbytes"] for _, m in s.sessions["c"]["segs"]) * 512 / 552
    fb = sum(m["nbytes"] for _, m in f.sessions["c"]["segs"])
    assert 0.5 < qb / fb < 0.56  # 8 bits + a scale and bias per 64 values


def test_quantized_index_survives_restart(tmp_path):
    q = chat(300, 2, quant=True)
    s = SegmentKVStore(str(tmp_path))
    s.save("c", q)
    s.save_index()
    r = SegmentKVStore.open(str(tmp_path)).load("c")
    assert same(q, r)


def test_streaming_and_compaction_refuse_quantized(tmp_path):
    from purgekv.stream import _layout
    s = SegmentKVStore(str(tmp_path))
    q = chat(64, 3, quant=True)
    s.save("c", q)
    with pytest.raises(NotImplementedError):
        _layout(s, "c")
    s.save("c", q)
    with pytest.raises(NotImplementedError):
        s.compact("c")


def toks(n, base=0):
    return list(range(base, base + n))


@pytest.mark.parametrize("quant", [False, True])
def test_evicted_chat_comes_back_from_ssd(tmp_path, quant):
    pc = SSDPromptCache(max_size=1, kv_dir=str(tmp_path), prefetch_bytes=0)
    a, b = chat(300, 4, quant), chat(200, 5, quant)
    pc.insert_cache(M, toks(301), a)  # cache_key holds one more token than the cache
    pc.insert_cache(M, toks(201, 10_000), b)  # max_size=1: evicts chat a from RAM
    cache, rest = pc.fetch_nearest_cache(M, toks(301) + [7, 8])
    assert rest == [300, 7, 8] and pc.stats["ssd_loads"] == 1 and same(a, cache)
    cache, rest = pc.fetch_nearest_cache(M, toks(201, 10_000) + [1])
    assert pc.stats["ram_hits"] == 1 and rest == [1] and pc.stats["ssd_loads"] == 1  # RAM hit


def test_next_turn_writes_only_new_tokens(tmp_path):
    pc = SSDPromptCache(kv_dir=str(tmp_path), prefetch_bytes=0)
    a = chat(300, 6)
    pc.insert_cache(M, toks(300), a)
    first = pc.stats["bytes_written"]
    grow(a, 20, 7, mx.bfloat16)
    pc.insert_cache(M, toks(320), a)
    assert pc.stats["bytes_written"] - first == pytest.approx(first * 20 / 300, rel=0.01)
    st = pc.stores[M]
    assert len(st.sessions) == 1  # the 300-token prefix entry was folded into the new one
    r = st.load(next(iter(st.sessions)))
    assert same(a, r)


def test_prefetch_reads_waiting_chat_before_it_returns(tmp_path):
    pc = SSDPromptCache(max_size=1, kv_dir=str(tmp_path), prefetch_bytes=GB)
    a, b = chat(300, 8), chat(200, 9)
    pc.insert_cache(M, toks(300), a)
    pc.insert_cache(M, toks(200, 10_000), b)  # a leaves RAM -> prefetch starts
    assert list(pc.prefetched) and next(iter(pc.prefetched))[0] == M
    next(iter(pc.prefetched.values()))[0].result()
    cache, rest = pc.fetch_nearest_cache(M, toks(300) + [5])
    assert pc.stats["prefetch_hits"] == 1 and same(a, cache) and rest == [5]


def test_prefetch_respects_budget(tmp_path):
    pc = SSDPromptCache(max_size=1, kv_dir=str(tmp_path), prefetch_bytes=1)
    pc.insert_cache(M, toks(300), chat(300, 10))
    pc.insert_cache(M, toks(200, 10_000), chat(200, 11))
    assert not pc.prefetched


def test_server_restart_reloads_from_ssd(tmp_path):
    a = chat(300, 12)
    SSDPromptCache(kv_dir=str(tmp_path), prefetch_bytes=0).insert_cache(M, toks(300), a)
    pc = SSDPromptCache(kv_dir=str(tmp_path), prefetch_bytes=0)  # a new process
    cache, rest = pc.fetch_nearest_cache(M, toks(300) + [1, 2])
    assert rest == [1, 2] and same(a, cache)


def test_rewritten_history_reuses_the_shared_start(tmp_path):
    """Qwen3's template drops the empty <think></think> from past replies, so the saved
    chat (prompt + generated reply) is not a prefix of the next request. The SSD tier must
    reuse the shared start and trim the rest, as mlx-lm's RAM cache does."""
    pc = SSDPromptCache(max_size=1, kv_dir=str(tmp_path), prefetch_bytes=0)
    a = chat(300, 13)
    saved = toks(250) + [9_001, 9_002] + toks(48, 5_000)   # prompt, think tags, reply
    pc.insert_cache(M, saved, a)
    pc.insert_cache(M, toks(200, 10_000), chat(200, 14))  # push it out of RAM
    nxt = toks(250) + toks(48, 5_000) + [7, 7, 7]            # history without the think tags
    cache, rest = pc.fetch_nearest_cache(M, nxt)
    assert pc.stats["ssd_loads"] == 1 and cache[0].offset == 250 and rest == nxt[250:]
    k, v = live(a)[0]
    assert mx.array_equal(cache[0].keys[..., :250, :], k[..., :250, :]).item()


THINK = [9_001, 9_002]  # Qwen3's empty <think></think>: in the reply, dropped from history later


def agent_chat(pc, turns, rewrite=True):
    """An agent loop: each turn adds a tool result and a reply; another chat then pushes
    this one out of RAM. Returns the last cache and its tokens."""
    hist, nxt = toks(1000), 50_000
    for turn in range(turns):
        prompt = hist + toks(150, nxt)
        reply = toks(50, nxt + 150)
        nxt += 200
        full = prompt + (THINK if rewrite else []) + reply
        cache, _ = pc.fetch_nearest_cache(M, prompt + (THINK if rewrite else []))
        if cache is None:
            cache = [KVCache() for _ in range(LAYERS)]
        grow(cache, len(full) - cache[0].offset, turn, mx.bfloat16)
        pc.insert_cache(M, full, cache)
        pc.insert_cache(M, toks(5, 900_000 + 10 * turn), chat(5, 99))  # another agent's turn
        hist = prompt + reply
    return cache, full


def test_rewritten_history_writes_only_the_last_turn_again(tmp_path):
    """Before 0.4 a Qwen3 chat was written again in full on every turn, and the old
    copies stayed on disk. Now each save rewrites at most the previous turn."""
    pc = SSDPromptCache(max_size=1, kv_dir=str(tmp_path), prefetch_bytes=0)
    cache, full = agent_chat(pc, 10)
    st = pc.stores[M]
    per_token = 2 * LAYERS * HEADS * DIM * 2  # keys + values, bf16
    others = 10 * 5 * per_token
    # each turn rewrites the previous one once: about 2x the chat in all, was ~7x (and growing)
    assert pc.stats["bytes_written"] - others < 2.5 * len(full) * per_token
    ours = [k for k, s in st.sessions.items() if s["saved"] > 100]
    assert len(ours) == 1  # the superseded copies were deleted
    assert same(cache, st.load(ours[0]))


def test_exact_history_still_writes_each_token_once(tmp_path):
    pc = SSDPromptCache(max_size=1, kv_dir=str(tmp_path), prefetch_bytes=0)
    _, full = agent_chat(pc, 10, rewrite=False)
    per_token = 2 * LAYERS * HEADS * DIM * 2
    assert pc.stats["bytes_written"] == (len(full) + 10 * 5) * per_token


def test_a_chat_branching_off_early_keeps_the_original(tmp_path):
    pc = SSDPromptCache(kv_dir=str(tmp_path), prefetch_bytes=0)
    a = chat(300, 20)
    pc.insert_cache(M, toks(300), a)               # turn 1
    grow(a, 300, 22, mx.bfloat16)
    pc.insert_cache(M, toks(600), a)               # turn 2: forks turn 1
    b = grow(chat(300, 20), 100, 23, mx.bfloat16)  # same first 300 tokens as a
    pc.insert_cache(M, toks(300) + toks(100, 70_000), b)  # an edited second message
    st = pc.stores[M]
    assert sorted(s["saved"] for s in st.sessions.values()) == [400, 600]
    k600 = next(k for k, s in st.sessions.items() if s["saved"] == 600)
    assert same(a, st.load(k600))


def test_a_shorter_chat_does_not_delete_a_longer_one(tmp_path):
    pc = SSDPromptCache(kv_dir=str(tmp_path), prefetch_bytes=0)
    a = chat(500, 21)
    pc.insert_cache(M, toks(500), a)
    pc.insert_cache(M, toks(480) + [1, 2, 3], chat(483, 21))  # regenerated last reply, shorter
    assert 500 in {s["saved"] for s in pc.stores[M].sessions.values()}


def session(system, n, seed):
    """A new chat: the shared system prompt's KV, then n tokens of its own."""
    c = [KVCache() for _ in range(LAYERS)]
    for s, x in zip(system, c):
        x.update_and_fetch(s.keys[..., :s.offset, :], s.values[..., :s.offset, :])
    return grow(c, n, seed, mx.bfloat16)


def test_new_sessions_with_the_same_system_prompt_keep_each_other(tmp_path):
    """Before 0.4.3 a new chat that shared only the system prompt with a saved one, and was
    longer, deleted it from the SSD: coming back to the old chat meant recomputing it."""
    pc = SSDPromptCache(max_size=1, kv_dir=str(tmp_path), prefetch_bytes=0)
    system = chat(200, 80)
    chats = [(toks(200) + toks(100 + 50 * i, 10_000 * (i + 1)), session(system, 100 + 50 * i, 81 + i))
             for i in range(3)]  # each longer than the last
    for t, c in chats:
        pc.insert_cache(M, t, c)
    assert len(pc.stores[M].sessions) == 3
    for t, c in chats:
        cache, rest = pc.fetch_nearest_cache(M, t + [1])
        assert rest == [1] and same(c, cache)
    per_token = 2 * LAYERS * HEADS * DIM * 2
    # the system prompt is on disk at most twice: in chat 0's file, and split off for the rest
    assert pc._disk_used() < (2 * 200 + 100 + 150 + 200 + 3 * 5) * per_token


def test_a_regenerated_reply_keeps_the_original(tmp_path):
    pc = SSDPromptCache(kv_dir=str(tmp_path), prefetch_bytes=0)
    pc.insert_cache(M, toks(500), chat(500, 85))
    pc.insert_cache(M, toks(450) + toks(60, 70_000), chat(510, 86))  # same prompt, new reply
    assert sorted(s["saved"] for s in pc.stores[M].sessions.values()) == [500, 510]


# ---- every other cache layout: sliding window, hybrid recurrent, unknown types ----------
from mlx.utils import tree_flatten  # noqa: E402
from mlx_lm.models.cache import ArraysCache, ConcatenateKVCache, RotatingKVCache  # noqa: E402


def mixed(kind):
    """Per-layer caches the way models build them: Gemma 3 (sliding window + full attention),
    Qwen3.5 (linear attention state + full attention), or a type purgekv does not know."""
    other = {"sliding": lambda: RotatingKVCache(max_size=64), "hybrid": lambda: ArraysCache(size=2),
             "unknown": ConcatenateKVCache, "recurrent": lambda: ArraysCache(size=2)}[kind]
    if kind == "recurrent":
        return [other() for _ in range(LAYERS)]
    return [KVCache() if i % 2 else other() for i in range(LAYERS)]


def advance(cache, n, seed):
    """Process n more tokens: attention layers append K/V, recurrent layers replace their state."""
    k = mx.random.normal((1, HEADS, n, DIM), key=mx.random.key(seed)).astype(mx.bfloat16)
    for i, c in enumerate(cache):
        if isinstance(c, ArraysCache):
            c[0] = mx.random.normal((1, 3, 8), key=mx.random.key(seed + i))
            c[1] = mx.random.normal((1, 2, 4, 4), key=mx.random.key(seed + 100 + i))
        else:
            c.update_and_fetch(k, k * 0.5)
    return cache


def same_state(a, b):
    if [type(x) for x in a] != [type(y) for y in b]:
        return False
    for x, y in zip(a, b):
        if type(x) is KVCache:  # its state can include unused preallocated slots
            if x.offset != y.offset or not same([x], [y]):
                return False
            continue
        fx, fy = tree_flatten(x.state), tree_flatten(y.state)
        if len(fx) != len(fy):
            return False
        for (_, u), (_, v) in zip(fx, fy):
            if isinstance(u, mx.array) != isinstance(v, mx.array):
                return False
            if isinstance(u, mx.array) and not (u.shape == v.shape and mx.array_equal(u, v).item()):
                return False
            if not isinstance(u, mx.array) and u != v:
                return False
    return True


@pytest.mark.parametrize("kind", ["sliding", "hybrid", "unknown"])
def test_any_cache_layout_comes_back_from_ssd(tmp_path, kind):
    pc = SSDPromptCache(max_size=1, kv_dir=str(tmp_path), prefetch_bytes=0)
    a = advance(mixed(kind), 100, 30)  # 100 > the 64-token window: the sliding layers wrapped
    pc.insert_cache(M, toks(100), a)
    pc.insert_cache(M, toks(50, 10_000), advance(mixed(kind), 50, 31))  # evicts a from RAM
    cache, rest = pc.fetch_nearest_cache(M, toks(100) + [7, 8])
    assert pc.stats["ssd_loads"] == 1 and rest == [7, 8] and same_state(a, cache)


def test_untrimmable_chat_is_reused_only_at_its_saved_length(tmp_path):
    pc = SSDPromptCache(max_size=1, kv_dir=str(tmp_path), prefetch_bytes=0)
    a = advance(mixed("hybrid"), 300, 32)  # a recurrent state cannot be rewound
    pc.insert_cache(M, toks(300), a)
    pc.insert_cache(M, toks(50, 10_000), advance(mixed("hybrid"), 50, 33))
    cache, rest = pc.fetch_nearest_cache(M, toks(250) + [1, 2])  # diverges inside the saved chat
    assert cache is None and pc.stats["ssd_loads"] == 0
    cache, rest = pc.fetch_nearest_cache(M, toks(300) + [1, 2])
    assert pc.stats["ssd_loads"] == 1 and rest == [1, 2] and same_state(a, cache)


def test_untrimmable_checkpoints_are_kept_and_attention_layers_write_deltas(tmp_path):
    """mlx-lm checkpoints at the end of the prompt, then saves prompt + reply. For a model
    that cannot rewind, the checkpoint is what the next request (with the template's rewritten
    reply) reuses, so it must stay; the attention layers still share its files."""
    pc = SSDPromptCache(kv_dir=str(tmp_path), prefetch_bytes=0)
    a = advance(mixed("hybrid"), 300, 34)
    pc.insert_cache(M, toks(300), a, cache_type="user")
    first = pc.stats["bytes_written"]
    advance(a, 30, 35)
    pc.insert_cache(M, toks(330), a)
    st = pc.stores[M]
    assert sorted(s["saved"] for s in st.sessions.values()) == [300, 330]
    snap = os.path.getsize(os.path.join(st.root, next(s["info"]["snap"] for s in st.sessions.values())))
    kv_first, kv_next = first - snap, pc.stats["bytes_written"] - first - snap
    assert kv_next == pytest.approx(kv_first * 30 / 300, rel=0.01)


def test_mixed_layout_survives_restart(tmp_path):
    a = advance(mixed("sliding"), 120, 36)
    SSDPromptCache(kv_dir=str(tmp_path), prefetch_bytes=0).insert_cache(M, toks(120), a)
    pc = SSDPromptCache(kv_dir=str(tmp_path), prefetch_bytes=0)
    cache, rest = pc.fetch_nearest_cache(M, toks(120) + [3])
    assert rest == [3] and same_state(a, cache)


def test_mixed_layout_prefetch(tmp_path):
    pc = SSDPromptCache(max_size=1, kv_dir=str(tmp_path), prefetch_bytes=GB)
    a = advance(mixed("hybrid"), 200, 37)
    pc.insert_cache(M, toks(200), a)
    pc.insert_cache(M, toks(50, 10_000), advance(mixed("hybrid"), 50, 38))
    next(iter(pc.prefetched.values()))[0].result()
    cache, rest = pc.fetch_nearest_cache(M, toks(200) + [5])
    assert pc.stats["prefetch_hits"] == 1 and same_state(a, cache)


def test_forgetting_a_chat_removes_its_snapshot(tmp_path):
    pc = SSDPromptCache(kv_dir=str(tmp_path), prefetch_bytes=0)
    pc.insert_cache(M, toks(100), advance(mixed("sliding"), 30, 39))  # window not full: trimmable
    st = pc.stores[M]
    key = next(iter(st.sessions))
    snap = os.path.join(st.root, st.sessions[key]["info"]["snap"])
    pc._forget(M, key)
    assert not os.path.exists(snap)


def test_pure_recurrent_model_stays_ram_only(tmp_path):
    pc = SSDPromptCache(kv_dir=str(tmp_path), prefetch_bytes=0)
    pc.insert_cache(M, toks(10), advance(mixed("recurrent"), 10, 40))
    assert pc.stats["saves"] == 0  # no layer reports a token count to key the save on


def chat_bytes(n):
    return n * LAYERS * 2 * HEADS * DIM * 2  # keys and values, bf16


def test_disk_limit_deletes_the_least_recently_used_chats(tmp_path):
    pc = SSDPromptCache(max_size=1, kv_dir=str(tmp_path), prefetch_bytes=0, disk_bytes=int(2.5 * chat_bytes(300)))
    chats = [chat(300, 40 + i) for i in range(3)]
    pc.insert_cache(M, toks(301, 0), chats[0])
    pc.insert_cache(M, toks(301, 10_000), chats[1])
    pc.fetch_nearest_cache(M, toks(301, 0) + [1])  # chat 0 loads from SSD: now used more recently than chat 1
    pc.insert_cache(M, toks(301, 20_000), chats[2])  # over the limit: chat 1 goes
    assert pc.stats["evicted"] == 1 and pc.stats["disk_bytes"] <= pc.disk_bytes
    assert pc._disk_match(M, toks(301, 10_000), 300)[0] is None
    assert pc._disk_match(M, toks(301, 20_000), 300)[1] == 300  # chat 2 (in RAM too) is on SSD
    pc.insert_cache(M, toks(201, 30_000), chat(200, 49))  # pushes chat 2 out of RAM; chat 0 goes from SSD
    cache, rest = pc.fetch_nearest_cache(M, toks(301, 20_000) + [1])
    assert rest == [20_300, 1] and same(chats[2], cache)
    files = {f for f in os.listdir(tmp_path / M) if f.endswith(".raw")}
    assert len(files) == 2  # chat 1's files are gone from disk


def test_disk_limit_keeps_shared_files_and_the_newest_chat(tmp_path):
    pc = SSDPromptCache(kv_dir=str(tmp_path), prefetch_bytes=0, disk_bytes=chat_bytes(100))
    a = chat(300, 50)
    pc.insert_cache(M, toks(300), a)  # one chat over the limit is kept
    assert pc.stats["evicted"] == 0 and pc._disk_match(M, toks(300), 300)[1] == 300
    grow(a, 50, 51, mx.bfloat16)
    pc.insert_cache(M, toks(350), a)  # supersedes the first save and shares its segment
    cache, rest = pc.fetch_nearest_cache(M, toks(350) + [1])
    assert rest == [1] and same(a, cache)


def test_disk_limit_applies_after_restart(tmp_path):
    pc = SSDPromptCache(max_size=1, kv_dir=str(tmp_path), prefetch_bytes=0, disk_bytes=0)
    for i in range(3):
        pc.insert_cache(M, toks(301, 10_000 * i), chat(300, 60 + i))
    assert pc.stats["evicted"] == 0  # 0: no limit
    pc2 = SSDPromptCache(kv_dir=str(tmp_path), prefetch_bytes=0, disk_bytes=int(1.5 * chat_bytes(300)))
    assert pc2._disk_match(M, toks(301, 0), 300)[0] is None  # oldest chat deleted on reopen
    assert pc2._disk_match(M, toks(301, 20_000), 300)[1] == 300 and pc2.stats["evicted"] == 2


def test_a_short_shared_start_is_recomputed_not_read(tmp_path):
    pc = SSDPromptCache(max_size=1, kv_dir=str(tmp_path), prefetch_bytes=0)
    a = chat(2000, 70)
    pc.insert_cache(M, toks(2000), a)
    pc.insert_cache(M, toks(201, 50_000), chat(200, 71))  # a leaves RAM
    pc.insert_cache(M, toks(2000), a)  # already saved: a is "waiting" for its next turn
    pc.insert_cache(M, toks(201, 50_000), chat(200, 71))
    new = toks(20) + toks(500, 90_000)  # shares only a template header with chat a
    cache, rest = pc.fetch_nearest_cache(M, new)
    assert cache is None and rest == new and pc.stats["ssd_loads"] == 0
    assert any(k[1] in pc.stores[M].sessions and len(pc.tokens[k]) == 2000 for k in pc.waiting)  # still waiting


def test_a_partial_match_reads_only_the_segments_it_needs(tmp_path):
    pc = SSDPromptCache(max_size=1, kv_dir=str(tmp_path), prefetch_bytes=0)
    a = chat(300, 72)
    pc.insert_cache(M, toks(300), a)
    grow(a, 300, 73, mx.bfloat16)
    pc.insert_cache(M, toks(600), a)  # segments 0-300 and 300-600
    pc.insert_cache(M, toks(201, 50_000), chat(200, 74))  # a leaves RAM
    new = toks(250) + toks(100, 90_000)  # an edit inside the first turn
    cache, rest = pc.fetch_nearest_cache(M, new)
    assert rest == new[250:] and cache[0].offset == 250 and pc.stats["ssd_loads"] == 1
    assert pc.stats["bytes_read"] == chat_bytes(300)  # the second segment was never read
    k, v = live(cache)[0]
    k2, v2 = live(a)[0]
    assert mx.array_equal(k, k2[..., :250, :]).item() and mx.array_equal(v, v2[..., :250, :]).item()


# ---- giving RAM back under memory pressure ---------------------------------------------
def pressured(tmp_path, monkeypatch, free, critical=False, **kw):
    import purgekv.server as srv
    pc = SSDPromptCache(kv_dir=str(tmp_path), prefetch_bytes=0, **kw)
    chats = [(toks(301, 10_000 * i), chat(300, 90 + i)) for i in range(4)]
    for t, c in chats:
        pc.insert_cache(M, t, c)  # plenty of RAM: all four stay in RAM
    pc._ram_total = 20 * pc.nbytes // 4  # one chat is 5% of "RAM"
    pc._relieved = float("-inf")
    monkeypatch.setattr(srv, "memory", lambda: (free, critical))
    before = pc.nbytes
    pc.insert_cache(M, chats[-1][0], chats[-1][1])  # any insert checks memory
    return pc, chats, before


def test_low_memory_drops_the_oldest_chats_from_ram_but_not_from_ssd(tmp_path, monkeypatch):
    pc, chats, before = pressured(tmp_path, monkeypatch, free=6)  # 9% short of 15%: ~2 chats
    assert pc.stats["pressure_trims"] == 1 and len(pc) == 2 and pc.nbytes <= before - 0.09 * pc._ram_total
    for t, c in chats:  # every chat still comes back, from RAM or SSD
        cache, rest = pc.fetch_nearest_cache(M, t + [1])
        assert rest[-1] == 1 and same(c, cache)
    assert pc.stats["ssd_loads"] == 2  # the two oldest


def test_critical_pressure_drops_every_chat_from_ram(tmp_path, monkeypatch):
    pc, chats, _ = pressured(tmp_path, monkeypatch, free=40, critical=True)
    assert len(pc) == 0 and pc.nbytes == 0
    cache, rest = pc.fetch_nearest_cache(M, chats[0][0] + [1])
    assert same(chats[0][1], cache) and pc.stats["ssd_loads"] == 1


@pytest.mark.parametrize("free,min_free", [(30, 15), (5, 0)])  # enough free; turned off
def test_no_pressure_keeps_ram_as_is(tmp_path, monkeypatch, free, min_free):
    pc, _, before = pressured(tmp_path, monkeypatch, free=free, min_free=min_free)
    assert len(pc) == 4 and pc.nbytes == before and pc.stats["pressure_trims"] == 0


def test_low_memory_stops_prefetch(tmp_path, monkeypatch):
    import purgekv.server as srv
    pc = SSDPromptCache(max_size=1, kv_dir=str(tmp_path), prefetch_bytes=GB)
    monkeypatch.setattr(srv, "memory", lambda: (18, False))  # above 15%, but inside the 5% margin
    pc.insert_cache(M, toks(301), chat(300, 95))
    pc.insert_cache(M, toks(201, 10_000), chat(200, 96))  # pushes the first chat out of RAM
    assert not pc.prefetched and pc.stats["pressure_trims"] == 0


# ---- prompts whose start changes on every request ----------------------------------------
def volatile_request(pc, i, n_head=20, n_body=400):
    """A request whose first line (a timestamp, say) is new each time; the rest repeats."""
    t = toks(4) + toks(n_head, 50_000 + 100 * i) + toks(n_body, 1_000)
    cache, rest = pc.fetch_nearest_cache(M, t)
    done = t + toks(16, 90_000 + 100 * i)  # with its reply, as saved at the end of generation
    pc.insert_cache(M, done, chat(len(done), 90 + i))
    return cache, rest


def test_prompts_with_a_new_start_each_time_stop_being_saved(tmp_path):
    pc = SSDPromptCache(kv_dir=str(tmp_path), prefetch_bytes=0)
    for i in range(6):
        cache, rest = volatile_request(pc, i)
        assert len(rest) >= 420  # at most the 4-token header is reused, as on stock mlx-lm
    assert pc.stats["saves"] == 1 and pc.stats["volatile_skips"] == 5


def test_after_a_restart_saved_chats_count_as_seen(tmp_path):
    pc = SSDPromptCache(kv_dir=str(tmp_path), prefetch_bytes=0)
    volatile_request(pc, 0)
    pc = SSDPromptCache(kv_dir=str(tmp_path), prefetch_bytes=0)  # a restart: nothing recent
    volatile_request(pc, 1)
    assert pc.stats["saves"] == 0 and pc.stats["volatile_skips"] == 1


def test_volatile_prompts_stop_prefetch(tmp_path):
    pc = SSDPromptCache(max_size=1, kv_dir=str(tmp_path), prefetch_bytes=GB)
    volatile_request(pc, 0)
    volatile_request(pc, 1)  # pushes request 0 out of RAM: it would be read back ahead
    assert not pc.prefetched


def test_saving_resumes_when_a_cached_start_is_reused(tmp_path):
    pc = SSDPromptCache(kv_dir=str(tmp_path), prefetch_bytes=0)
    for i in range(4):
        volatile_request(pc, i)
    # the client continues a chat (a fixed id per session): its start is cached in RAM
    t = toks(4) + toks(20, 50_000 + 300) + toks(400, 1_000) + toks(50, 80_000)
    cache, rest = pc.fetch_nearest_cache(M, t)
    assert cache is not None and len(rest) == 50
    pc.insert_cache(M, t, chat(len(t), 99))
    assert pc.volatile[M] == 0 and any(s["saved"] == len(t) for s in pc.stores[M].sessions.values())


def test_new_conversations_are_always_saved(tmp_path):
    """Agents that each start their own conversation reuse nothing at first, but they don't
    repeat each other: every one is saved, so it comes back after an eviction or a restart."""
    pc = SSDPromptCache(max_size=1, kv_dir=str(tmp_path), prefetch_bytes=0)
    for i in range(5):
        t = toks(4) + toks(400, 100_000 * (i + 1))
        pc.fetch_nearest_cache(M, t)
        pc.insert_cache(M, t, chat(len(t), 100 + i))
    assert len(pc.stores[M].sessions) == 5 and pc.stats["volatile_skips"] == 0
