"""purgekv-server: mlx_lm.server with an SSD tier for its prompt cache.

  purgekv-server --model mlx-community/Llama-3.2-3B-Instruct-4bit \\
                 --prompt-cache-bytes 4GB [--kv-dir DIR] [--disk-gb 20] [--min-free 15]
                 [--prefetch-gb 2] [--kv-bits 8] [--spec]

Every flag of `mlx_lm.server` works; the OpenAI-compatible API is unchanged, so any
client (chat apps, coding agents) gets this with no code changes. What it adds:

  * SSD tier: after every reply the chat's KV cache is appended to disk (only the tokens
    that are new since the last save; chats that share a prefix share its files).
    Chats pushed out of RAM by --prompt-cache-bytes, or lost to a server restart, are
    reloaded from SSD instead of recomputed.
  * Disk limit: --disk-gb (default 20, 0 = no limit) caps the SSD tier. Past it, the
    chats used least recently are deleted first; the newest chat is always kept.
  * Gives RAM back: when less than --min-free percent (default 15) of the Mac's RAM is
    available, cached chats are dropped from RAM, least recently used first, until it
    is (all of them at critical pressure). They stay on the SSD, so nothing is lost and
    the Mac does not swap. 0 turns this off.
  * Think-time prefetch: a chat that just got a reply is waiting on its user or on a
    tool (agents). If it is pushed out of RAM, the server reads it back from SSD in the
    background, oldest-waiting first, up to --prefetch-gb, so the next request does
    not wait for the SSD.
  * Any model mlx_lm.server runs: full-attention layers are appended a turn at a time;
    sliding-window and recurrent layers (Gemma 3, Qwen3.5) are saved whole per turn.
  * --spec: speculative decoding with no draft model. Each step guesses the next tokens
    from where the chat's last tokens occurred before (in the chat, or in earlier
    replies saved on the SSD) and the model checks the guess in one pass, so replies are
    unchanged. Agents copy a lot (edits repeat the file, tool calls repeat arguments),
    and those runs come out several tokens per step. Requests are then served one at a
    time instead of batched; models with recurrent layers keep batching.
  * --kv-bits 8 (an mlx-lm flag) caches are stored as is: about half the bytes to write,
    store and read back. Outputs can differ slightly from full precision (mlx-lm's
    trade-off, not purgekv's).
"""
import argparse, json, logging, os, sys, time, uuid
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from mlx_lm.models.cache import (KVCache, LRUPromptCache, QuantizedKVCache, can_trim_prompt_cache,
                                  load_prompt_cache, save_prompt_cache)

from . import spec
from .segstore import SegmentKVStore, INDEX

CONFIG = {"kv_dir": os.path.expanduser("~/.cache/purgekv/server"), "prefetch_bytes": 2 << 30,
          "disk_bytes": 20 << 30, "ram_bytes": None, "min_free": 15}
log = logging.getLogger("purgekv")

# When is reading a saved chat back worth it? Reading one token's KV from SSD measured
# 20-60x faster than computing it on an M4 (Llama 3.2 1B and 3B), so a load pays off once
# the tokens it saves are more than 1/READ_RATIO of the tokens it reads. Below MIN_REUSE
# tokens, recomputing is about as fast as any read. Without these, a new chat that shares
# only a chat template's header (~20 tokens) with a saved one read all of that chat.
MIN_REUSE = 64
READ_RATIO = 16
TAIL = 8  # tokens of a chat's last reply that a continuation of it must repeat
RELIEVE_EVERY = 2.0  # seconds between memory checks that free RAM: let macOS catch up
VOLATILE_AFTER = 1  # prompts in a row that repeat an earlier one under a new start: stop saving
WINDOW = 32  # tokens compared to recognize a repeated prompt body


def memory():
    """(percent of RAM available, critical?) from macOS, or None elsewhere.
    kern.memorystatus_level is what `memory_pressure` prints as "memory free percentage".
    The pressure level alone is a poor signal: a 16 GB Mac sits at "warning" while idle."""
    try:
        import ctypes
        libc = ctypes.CDLL(None)
        out = []
        for name in (b"kern.memorystatus_level", b"kern.memorystatus_vm_pressure_level"):
            v, n = ctypes.c_int(), ctypes.c_size_t(4)
            if libc.sysctlbyname(name, ctypes.byref(v), ctypes.byref(n), None, 0) != 0:
                return None
            out.append(v.value)
        return out[0], out[1] >= 4
    except Exception:
        return None


def ram_total():
    try:
        import ctypes
        libc = ctypes.CDLL(None)
        v, n = ctypes.c_uint64(), ctypes.c_size_t(8)
        if libc.sysctlbyname(b"hw.memsize", ctypes.byref(v), ctypes.byref(n), None, 0) == 0:
            return v.value
    except Exception:
        pass
    return None


def _safe(name):
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(name))[:120]


class SSDPromptCache(LRUPromptCache):
    """Drop-in for mlx_lm.models.cache.LRUPromptCache: same RAM LRU, plus an SSD tier
    under it and background prefetch of chats that are waiting for their next turn."""

    def __init__(self, max_size=10, max_bytes=1 << 63, kv_dir=None, prefetch_bytes=None, disk_bytes=None,
                 min_free=None):
        super().__init__(max_size, CONFIG["ram_bytes"] or max_bytes)
        self.root = kv_dir or CONFIG["kv_dir"]
        self.prefetch_bytes = CONFIG["prefetch_bytes"] if prefetch_bytes is None else prefetch_bytes
        self.disk_bytes = CONFIG["disk_bytes"] if disk_bytes is None else disk_bytes  # <= 0: no limit
        self.min_free = CONFIG["min_free"] if min_free is None else min_free  # % of RAM; <= 0: off
        self._ram_total = ram_total()
        self._relieved = float("-inf")
        self.stores = {}      # model key -> SegmentKVStore
        self.tokens = {}      # (model key, session) -> np.int32 tokens covered by the saved cache
        self.waiting = OrderedDict()   # (model key, session) -> None, oldest reply first
        self.prefetched = {}  # (model key, session) -> (Future, nbytes)
        self.recent = {}      # model key -> the last few prompts' tokens, to spot volatile starts
        self.volatile = {}    # model key -> prompts in a row that reused nothing but repeat a recent one
        self._io = ThreadPoolExecutor(1, thread_name_prefix="purgekv-prefetch")
        self.stats = {"ram_hits": 0, "ssd_loads": 0, "prefetch_hits": 0, "prefetch_partial": 0,
                      "saves": 0, "bytes_written": 0, "bytes_read": 0, "save_s": 0.0, "load_s": 0.0,
                      "evicted": 0, "disk_bytes": 0, "pressure_trims": 0, "pressure_freed": 0,
                      "volatile_skips": 0}

    # ---- per-model stores, reopened after a restart ---------------------------
    def _store(self, model):
        if model not in self.stores:
            root = os.path.join(self.root, _safe(model))
            if os.path.exists(os.path.join(root, INDEX)):
                st = SegmentKVStore.open(root)
                for k, s in st.sessions.items():
                    tf = os.path.join(root, s["info"].get("tokens", ""))
                    if os.path.isfile(tf):
                        self.tokens[(model, k)] = np.fromfile(tf, np.int32)
                st.sessions = {k: s for k, s in st.sessions.items() if (model, k) in self.tokens}
                log.info(f"purgekv: reopened {len(st.sessions)} cached chats from {root}")
            else:
                st = SegmentKVStore(root)
            self.stores[model] = st
            self._evict()  # --disk-gb may be lower than when these chats were saved
        return self.stores[model]

    def _disk_match(self, model, tokens, limit, partial=False, load=False):
        """Saved session sharing the longest start with `tokens` (at most `limit` tokens).

        partial=False: the session must be a whole prefix of `tokens` (to fork from it).
        partial=True: it may run longer and be trimmed back, like mlx-lm's RAM cache does.
        Chat templates often rewrite earlier turns (Qwen3 drops the empty <think></think>
        block from past replies), so the saved chat is rarely an exact prefix of the next
        request. load=True: a session whose cache cannot be trimmed only counts if all of it
        is reused. Returns (session, number of tokens to reuse)."""
        store = self._store(model)
        best, best_n = None, 0
        if limit <= 0:
            return None, 0
        t = np.asarray(tokens[:limit], np.int64)
        for (m, k), tok in self.tokens.items():
            if m != model:
                continue
            n = min(len(tok), len(t))
            if not partial and len(tok) > len(t):
                continue
            eq = t[:n] == tok[:n]
            common = n if eq.all() else int(np.argmin(eq))
            if not partial and common < len(tok):
                continue
            if load and common < len(tok) and not store.sessions[k].get("info", {}).get("trim", True):
                continue
            if common > best_n:
                best, best_n = k, common
            elif common == best_n > 0 and self._shareable(store, k, common) > self._shareable(store, best, common):
                best = k  # same match: prefer the chat whose saved files split closest to it
        return best, best_n

    @staticmethod
    def _shareable(store, key, upto):
        """Tokens at the start of saved chat `key` held in whole segments ending by `upto`:
        what a new chat that matches it up to `upto` can share without writing them again."""
        n = 0
        for _, meta in store.sessions[key]["segs"]:
            t = meta["shapes"][0][2]
            if n + t > upto:
                break
            n += t
        return n

    def _in_ram(self, model, tok):
        r = self._trie.search(model, tok.tolist())
        return r.exact is not None or (r.longer is not None and r.common_prefix >= len(tok))

    # ---- LRUPromptCache interface ---------------------------------------------
    def fetch_nearest_cache(self, model, tokens):
        spec.CONTEXT.model, spec.CONTEXT.tokens = model, list(tokens)
        cache, rest = super().fetch_nearest_cache(model, tokens)
        ram_n = len(tokens) - len(rest)
        try:
            key, n = self._disk_match(model, tokens, len(tokens) - 1, partial=True, load=True)  # leave >= 1 token
        except Exception:
            log.exception("purgekv: SSD lookup failed")
            key, n = None, 0
        if key is not None and not self._worth_loading(model, key, n, n - ram_n):
            key = None
        if key is not None:
            self.waiting.pop((model, key), None)
        self._watch_volatile(model, tokens, max(ram_n, n if key is not None else 0))
        if key is None or n <= ram_n:
            if cache is not None:
                self.stats["ram_hits"] += 1
            self._schedule()
            return cache, rest
        try:
            loaded = self._load(model, key, upto=n)
            extra = self._length(loaded) - n
            if extra > 0:  # the saved chat runs past the shared start: drop the tail
                if not can_trim_prompt_cache(loaded):
                    raise RuntimeError("cannot trim this cache")  # _disk_match should prevent this
                for c in loaded:
                    c.trim(extra)
        except Exception:
            log.exception("purgekv: SSD load failed; recomputing instead")
            self._schedule()
            return cache, rest
        self._schedule()
        self._dump()
        return loaded, tokens[n:]

    # ---- prompts whose start changes on every request ---------------------------
    # Some clients put a timestamp or request id at the top of the system prompt. Each
    # request then shares only the chat template's header with every saved chat, so its KV
    # is never reused, by it or anyone else: saving it, or reading saved ones ahead, only
    # costs SSD traffic, time and RAM. Such a prompt reuses nothing and repeats a recent or
    # saved prompt further on. After VOLATILE_AFTER of those in a row, prompts that start
    # like no saved chat stay in RAM only (as in stock mlx-lm), and prefetch stops. The
    # first prompt that reuses a cached start, from RAM or SSD, turns both back on: a client
    # with a fixed id per session continues its chats (its first turn may stay RAM only).
    def _watch_volatile(self, model, tokens, reused):
        t = np.asarray(tokens, np.int32)
        recent = self.recent.setdefault(model, deque(maxlen=8))
        if reused >= MIN_REUSE:
            self.volatile[model] = 0
        elif self._repeats([*recent, *(v for (m, _), v in self.tokens.items() if m == model)], t, reused):
            self.volatile[model] = self.volatile.get(model, 0) + 1
            if self.volatile[model] == VOLATILE_AFTER:
                for k in [k for k in self.prefetched if k[0] == model]:
                    self.prefetched.pop(k)[0].cancel()
                log.info("purgekv: prompts repeat earlier ones under a new start; new chats stay "
                         "in RAM only until one reuses a cached start")
        else:
            self.volatile[model] = 0  # a new conversation: it will likely continue
        recent.append(t)

    def _volatile(self, model):
        return self.volatile.get(model, 0) >= VOLATILE_AFTER

    @staticmethod
    def _repeats(recent, t, start):
        """Does t, past its first `start` tokens, repeat one of the recent prompts?"""
        q = start + (len(t) - start) // 2  # the middle of the part that differs
        if len(t) - start < MIN_REUSE or q + WINDOW > len(t):
            return False
        w = t[q:q + WINDOW]
        for old in recent:
            for i in np.flatnonzero(old[:len(old) - WINDOW + 1] == w[0]):
                if np.array_equal(old[i:i + WINDOW], w):
                    return True
        return False

    def insert_cache(self, model, tokens, prompt_cache, *, cache_type="assistant"):
        super().insert_cache(model, tokens, prompt_cache, cache_type=cache_type)
        try:
            self._save(model, tokens, prompt_cache)
        except Exception:
            log.exception("purgekv: SSD save failed (the RAM cache is unaffected)")
        self._relieve()
        self._schedule()
        self._dump()

    # ---- memory pressure ------------------------------------------------------
    # Every chat in the RAM cache is also on the SSD, so dropping it from RAM loses
    # nothing: the next turn reads it back in about a second. So instead of holding RAM
    # until --prompt-cache-bytes, give it back when macOS runs short: below --min-free
    # percent of RAM available, drop the chats used least recently until that much is
    # free again (all of them at critical pressure), along with any prefetched reads,
    # and return MLX's freed buffers to the OS.
    def _tight(self, margin=0):
        if self.min_free <= 0 or not self._ram_total:
            return None
        m = memory()
        if m is None:
            return None
        free, critical = m
        return (free, critical) if critical or free < self.min_free + margin else None

    def _relieve(self):
        now = time.monotonic()
        if now - self._relieved < RELIEVE_EVERY:
            return
        tight = self._tight()
        if tight is None:
            return
        self._relieved = now
        free, critical = tight
        before = self._n_bytes
        short = int((self.min_free - free) / 100 * self._ram_total)
        target = 0 if critical else max(0, before - short)
        pf = sum(nb for _, nb in self.prefetched.values())
        for k in list(self.prefetched):
            self.prefetched.pop(k)[0].cancel()
        if target < before:
            LRUPromptCache.trim_to(self, n_bytes=target)
        try:
            import mlx.core as mx
            mx.clear_cache()  # freed arrays go back to MLX's buffer pool, not the OS, until this
        except Exception:
            pass
        freed = before - self._n_bytes
        self.stats["pressure_trims"] += 1
        self.stats["pressure_freed"] += freed + pf
        log.info(f"purgekv: {'critical memory pressure' if critical else f'{free}% of RAM free'}: "
                 f"dropped {freed / (1 << 30):.2f} GB of cached chats from RAM "
                 f"(still on SSD) and {pf / (1 << 30):.2f} GB of prefetched reads")

    def _dump(self):
        """Counters in <kv-dir>/stats.json, for benchmarks and curiosity."""
        try:
            os.makedirs(self.root, exist_ok=True)
            with open(os.path.join(self.root, "stats.json.tmp"), "w") as f:
                json.dump({**self.stats, **(spec.STATS if CONFIG.get("spec") else {})}, f)
            os.replace(os.path.join(self.root, "stats.json.tmp"), os.path.join(self.root, "stats.json"))
        except OSError:
            pass

    def trim_to(self, *, n_sequences=None, n_bytes=None):
        super().trim_to(n_sequences=n_sequences, n_bytes=n_bytes)
        self._schedule()

    # ---- SSD tier -------------------------------------------------------------
    # A chat's cache is a list of per-layer caches. Layers that grow with the chat
    # (KVCache, QuantizedKVCache) go to the segment store: only new tokens are written,
    # and chats with a common start share its files. Every other layer type (sliding
    # window, linear attention / recurrent state, anything mlx-lm adds later) is saved
    # whole with mlx-lm's own save_prompt_cache, one snapshot per saved chat. Those
    # layers have a fixed size, so the snapshot stays small however long the chat is.
    # A chat with layers that cannot be trimmed is only reused at exactly the length it
    # was saved, as in mlx-lm's RAM cache, which also checkpoints at the end of each prompt.

    @staticmethod
    def _length(cache):
        for c in cache:
            if isinstance(getattr(c, "offset", None), (int, np.integer)):
                return int(c.offset)
        return None  # e.g. a pure recurrent model: no token count to key the save on

    def _save(self, model, tokens, cache):
        n = self._length(cache) if cache else None
        if not n or len(tokens) < n or not all(isinstance(x, (int, np.integer)) for x in tokens[:n]):
            return
        layout = ["kv" if type(c) in (KVCache, QuantizedKVCache) else "snap" for c in cache]
        kv = [c for c, k in zip(cache, layout) if k == "kv"]
        snap = [c for c, k in zip(cache, layout) if k == "snap"]
        if len({type(c) for c in kv}) > 1:
            return  # mixed full-precision and quantized layers: leave it to RAM
        toks = np.asarray(tokens[:n], np.int32)
        store = self._store(model)
        trimmable = can_trim_prompt_cache(cache)
        # The saved chat sharing the longest start with this one. Often it is not a whole
        # prefix: chat templates rewrite earlier turns (Qwen3 drops the empty <think></think>
        # from past replies), so the chats diverge inside the previous turn.
        src, m = self._disk_match(model, toks, n, partial=True)
        quant = bool(kv) and isinstance(kv[0], QuantizedKVCache)
        if src is not None and (store.sessions[src]["info"].get("layout", layout) != layout or
                                any(("quant" in meta) != quant for _, meta in store.sessions[src]["segs"])):
            src, m = None, 0  # a different cache layout (mlx-lm switched to quantized): start fresh
        if m < MIN_REUSE and self._volatile(model):
            self.stats["volatile_skips"] += 1
            return  # starts like no saved chat while the client changes every start: RAM only
        src_n = len(self.tokens[(model, src)]) if src is not None else 0
        if src is not None and m == n == src_n:
            self.waiting.pop((model, src), None)
            self.waiting[(model, src)] = None
            store.sessions[src]["info"]["used"] = time.time()
            return
        t = time.perf_counter()
        key = uuid.uuid4().hex[:16]
        written, info = 0, {"tokens": f"{key}.tok", "layout": layout, "trim": trimmable, "used": time.time()}
        if snap:  # write it first: if a layer cannot be serialized, nothing is half-saved
            info["snap"] = f"{key}.snap.safetensors"
            path = os.path.join(store.root, info["snap"])
            save_prompt_cache(path, snap)
            written += os.path.getsize(path)
        shared = store.fork(src, key, upto=m) if src is not None else 0  # whole segments before the divergence
        if kv:
            # Write tokens shared..n, split at m: the next turn diverges after m (inside this
            # turn's reply), so it can keep the segment that ends at m.
            written += store.save(key, kv, upto=m) if shared < m else 0
            written += store.save(key, kv)
        else:
            store.sessions[key] = {"saved": n, "segs": []}
        toks.tofile(os.path.join(store.root, info["tokens"]))
        store.sessions[key]["info"] = info
        self.tokens[(model, key)] = toks
        segs = store.sessions[src]["segs"] if src is not None else []
        last = segs[-1][1]["shapes"][0][2] if segs else src_n
        if (src is not None and trimmable and n >= src_n and m >= src_n - last
                and self._continues(self.tokens[(model, src)], toks, m)):
            # The new chat is at least as long and repeats all of src but (at most) its last
            # saved segment, as rewritten by the template: src is superseded. Its shared files
            # live on in `key`. A chat that branches off earlier (an edited message, or a new
            # session with the same system prompt) keeps src. Untrimmable chats keep it: only
            # an exact-length checkpoint can be reused.
            self._forget(model, src)
        store.save_index()
        self.waiting[(model, key)] = None
        while len(self.waiting) > 256:
            self.waiting.popitem(last=False)
        self.stats["saves"] += 1
        self.stats["bytes_written"] += written
        self._evict(keep=(model, key))
        self.stats["save_s"] += time.perf_counter() - t

    @staticmethod
    def _continues(src, new, m):
        """Does `new` carry on chat `src` (which it matches up to token m), rather than branch
        off it? A template that rewrites src's last reply (Qwen3 drops the empty
        <think></think>) still repeats the end of that reply later on. A new session that
        only shares src's system prompt, or a regenerated reply, does not. The last few
        tokens are skipped: re-tokenizing a reply can change its final tokens."""
        rest = len(src) - m
        if rest <= TAIL + 4:
            return True  # src ends within a few tokens of where they part
        tail = np.asarray(src[len(src) - TAIL - 4:len(src) - 4])
        after = np.asarray(new[m:])
        if len(after) < TAIL:
            return False
        win = np.lib.stride_tricks.sliding_window_view(after, TAIL)
        return bool((win == tail).all(axis=1).any())

    def _disk_used(self):
        """Bytes on disk for every saved chat, counting files that chats share once."""
        seen, total = set(), 0
        for st in self.stores.values():
            for s in st.sessions.values():
                info = s.get("info", {})
                for p in [p for p, _ in s["segs"]] + [os.path.join(st.root, info[f]) for f in ("tokens", "snap")
                                                      if info.get(f)]:
                    if p not in seen:
                        seen.add(p)
                        try:
                            total += os.path.getsize(p)
                        except OSError:
                            pass
        return total

    def _evict(self, keep=None):
        """Delete the chats used least recently until the SSD tier fits in disk_bytes.
        `keep` (the chat just saved) is never deleted, so one chat may exceed the limit."""
        used = self._disk_used()
        if self.disk_bytes > 0 and used > self.disk_bytes:
            order = sorted((s.get("info", {}).get("used", 0.0), m, k)
                           for m, st in self.stores.items() for k, s in st.sessions.items() if (m, k) != keep)
            changed = set()
            for _, m, k in order:
                if used <= self.disk_bytes:
                    break
                self._forget(m, k)
                changed.add(m)
                self.stats["evicted"] += 1
                used = self._disk_used()
            for m in changed:
                self.stores[m].save_index()
            log.info(f"purgekv: SSD tier at {used / (1 << 30):.2f} GB after deleting old chats")
        self.stats["disk_bytes"] = used

    def _forget(self, model, key):
        store = self.stores[model]
        info = store.sessions.get(key, {}).get("info", {})
        store.delete(key)  # removes only segment files no other session uses
        for f in (info.get("tokens"), info.get("snap")):
            if f:
                try:
                    os.remove(os.path.join(store.root, f))
                except FileNotFoundError:
                    pass
        self.tokens.pop((model, key), None)
        self.waiting.pop((model, key), None)
        fut = self.prefetched.pop((model, key), None)
        if fut:
            fut[0].cancel()

    @staticmethod
    def _read(store, key, segs, snap):
        """File I/O only (no MLX): safe on the prefetch thread."""
        raw = store.read_raw(key, segs)
        if snap:  # read it once so the load below comes from the page cache
            with open(snap, "rb") as f:
                while f.read(1 << 24):
                    pass
        return raw

    def _files(self, model, key, upto=None):
        """Segment files and snapshot to rebuild the chat, or just its first `upto` tokens.
        A chat with a snapshot is always read whole: the snapshot is at its full length."""
        store = self.stores[model]
        s = store.sessions[key]
        snap = s["info"].get("snap")
        segs = list(s["segs"])
        if upto is not None and not snap:
            got, n = [], 0
            for seg in segs:
                if n >= upto:
                    break
                got.append(seg)
                n += seg[1]["shapes"][0][2]
            segs = got
        return segs, os.path.join(store.root, snap) if snap else None

    def _worth_loading(self, model, key, n, gain):
        """Reuse `n` tokens of saved chat `key`, saving `gain` tokens of compute over RAM?"""
        if gain < MIN_REUSE:
            return False
        pf = self.prefetched.get((model, key))
        if pf is not None and pf[0].done():
            return True  # already read
        segs, snap = self._files(model, key, upto=n)
        read = len(self.tokens[(model, key)]) if snap else sum(m["shapes"][0][2] for _, m in segs)
        return gain * READ_RATIO >= read

    def _load(self, model, key, upto=None):
        store = self._store(model)
        t = time.perf_counter()
        segs, snap = self._files(model, key, upto)
        pf = self.prefetched.pop((model, key), None)
        if pf is not None:
            segs = self._files(model, key)[0]  # the prefetch read them all
            self.stats["prefetch_hits" if pf[0].done() else "prefetch_partial"] += 1
            raw = pf[0].result()
        else:
            raw = self._read(store, key, segs, snap)
        layout = store.sessions[key]["info"].get("layout")
        kv = store.load(key, raw) if segs else []
        if layout is None:  # saved by 0.3: every layer is a KVCache
            cache = kv
        else:
            snaps = iter(load_prompt_cache(snap) if snap else [])
            kvs = iter(kv)
            cache = [next(kvs) if k == "kv" else next(snaps) for k in layout]
        store.sessions[key]["info"]["used"] = time.time()
        store.save_index()
        self.stats["ssd_loads"] += 1
        self.stats["bytes_read"] += sum(b.size for _, _, b in raw) + (os.path.getsize(snap) if snap else 0)
        self.stats["load_s"] += time.perf_counter() - t
        log.info(f"purgekv: loaded {self._length(cache)} tokens from SSD "
                 f"({'prefetched' if pf else 'cold'}) in {time.perf_counter() - t:.2f}s")
        return cache

    def _schedule(self):
        """Prefetch chats that are waiting for their next turn and are no longer in RAM.
        Runs on the generation thread; the I/O thread only reads files."""
        if self.prefetch_bytes <= 0:
            return
        if self._tight(margin=5) is not None:
            return  # reading ahead would take RAM that macOS is short of
        try:
            for k in [k for k in self.prefetched if k not in self.waiting or self._in_ram(k[0], self.tokens[k])
                      or self._volatile(k[0])]:
                self.prefetched.pop(k)[0].cancel()  # consumed elsewhere or back in RAM
            used = sum(nb for _, nb in self.prefetched.values())
            for k in self.waiting:  # oldest reply first: in an agent loop it comes back first
                if k in self.prefetched or self._volatile(k[0]) or self._in_ram(k[0], self.tokens[k]):
                    continue
                store = self.stores[k[0]]
                segs, snap = self._files(*k)
                nb = sum(os.path.getsize(p) for p, _ in segs) + (os.path.getsize(snap) if snap else 0)
                if used + nb > self.prefetch_bytes:
                    break
                self.prefetched[k] = (self._io.submit(self._read, store, k[1], segs, snap), nb)
                used += nb
        except Exception:
            log.exception("purgekv: prefetch scheduling failed")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--kv-dir", default=CONFIG["kv_dir"])
    ap.add_argument("--prefetch-gb", type=float, default=2.0)
    ap.add_argument("--disk-gb", type=float, default=20.0)
    ap.add_argument("--min-free", type=float, default=15.0)
    ap.add_argument("--prompt-cache-bytes", default=None)
    ap.add_argument("--spec", action="store_true")
    ours, rest = ap.parse_known_args(argv)
    if "-h" in rest or "--help" in rest:
        print(__doc__)
    CONFIG["kv_dir"] = os.path.expanduser(ours.kv_dir)
    CONFIG["min_free"] = ours.min_free
    CONFIG["prefetch_bytes"] = int(ours.prefetch_gb * (1 << 30))
    CONFIG["disk_bytes"] = int(ours.disk_gb * (1 << 30))
    if ours.prompt_cache_bytes is not None:
        from mlx_lm.server import _parse_size
        CONFIG["ram_bytes"] = _parse_size(ours.prompt_cache_bytes)
        rest += ["--prompt-cache-bytes", ours.prompt_cache_bytes]
    import mlx_lm.server as srv
    srv.LRUPromptCache = SSDPromptCache  # run() builds the server's prompt cache from this name
    if ours.spec:
        CONFIG["spec"] = True
        spec.install(srv, os.path.join(CONFIG["kv_dir"], "spec"))
    sys.argv = [sys.argv[0]] + rest
    srv.main()


if __name__ == "__main__":
    main()
