"""Speculative decoding from text the model has already seen: no draft model, same output.

Agents repeat themselves. An edit copies most of the file it read; a tool call repeats
the arguments of the last one; a test run echoes the test names. So at each step purgekv
looks up the last tokens of the chat in the chat itself (prompt and reply so far) and in
earlier replies (saved on the SSD, so they survive restarts). Where they occurred before,
the tokens that followed are a guess. The model checks the whole guess in one forward
pass and keeps the tokens it would have produced anyway, so the reply is the one it
would give without speculation (for any sampler: each kept token is the one sampled at
that position). This is the idea of SuffixDecoding (Oliaro et al., NeurIPS 2025) and
prompt-lookup decoding, run on mlx-lm.
"""
import os, threading, time
from collections import defaultdict

import mlx.core as mx
from mlx_lm.models.cache import can_trim_prompt_cache, trim_prompt_cache

MAX_DRAFT = 16   # most tokens guessed per step
MIN_MATCH = 3    # tokens a context must repeat before its continuation is guessed
SCAN = 16        # earlier occurrences of a bigram compared, most recent first
MAX_CORPUS = 1 << 18  # tokens of earlier replies kept per model
SEP = -1

CONTEXT = threading.local()  # the full prompt of the request this thread is serving
STATS = {"spec_steps": 0, "spec_drafted": 0, "spec_accepted": 0, "spec_tokens": 0}


class Lookup:
    """A token list and, for every bigram in it, the positions right after it."""

    def __init__(self, tokens=()):
        self.toks, self.at = [], defaultdict(list)
        self.extend(tokens)

    def extend(self, tokens):
        t, at = self.toks, self.at
        for x in tokens:
            t.append(x)
            if len(t) > 1:
                at[(t[-2], t[-1])].append(len(t))

    def guess(self, ctx, k):
        """(match length, up to k tokens that followed the longest earlier match of ctx's end)."""
        if len(ctx) < 2:
            return 0, []
        best, at = 0, None
        toks = self.toks
        for p in reversed(self.at.get((ctx[-2], ctx[-1]), [])[-SCAN:]):
            if p >= len(toks) or toks[p] == SEP:
                continue  # the end itself, or the end of a reply
            m = 2
            while m < 64 and m < len(ctx) and p - m - 1 >= 0 and toks[p - m - 1] == ctx[-m - 1]:
                m += 1
            if m > best:
                best, at = m, p
        if at is None:
            return 0, []
        out = toks[at:at + k]
        if SEP in out:
            out = out[:out.index(SEP)]
        return best, out


class Corpus(Lookup):
    """Earlier replies of one model, appended to a file so they outlive the server."""

    def __init__(self, path):
        super().__init__()
        self.path, self.lock = path, threading.Lock()
        try:
            import numpy as np
            a = np.fromfile(path, dtype=np.int32)[-MAX_CORPUS:].tolist()
            self.extend(a)
        except (OSError, ValueError):
            pass

    def add(self, reply):
        if len(reply) < MIN_MATCH:
            return
        with self.lock:
            self.extend(list(reply) + [SEP])
            try:
                import numpy as np
                os.makedirs(os.path.dirname(self.path), exist_ok=True)
                with open(self.path, "ab") as f:
                    np.asarray(list(reply) + [SEP], dtype=np.int32).tofile(f)
            except OSError:
                pass
            if len(self.toks) > 2 * MAX_CORPUS:  # rebuild from the newest half
                keep = self.toks[-MAX_CORPUS:]
                self.toks, self.at = [], defaultdict(list)
                self.extend(keep)


def guess(ctx_lookup, corpus, ctx):
    """(match length, guessed tokens) from the chat itself or, if better, earlier replies."""
    m, g = ctx_lookup.guess(ctx, MAX_DRAFT)
    if corpus is not None and m < 8:
        cm, cg = corpus.guess(ctx, MAX_DRAFT)
        if cm > m:
            m, g = cm, cg
    if m < MIN_MATCH:
        return m, []
    return m, g[:min(MAX_DRAFT, 2 * m)]


SIZES = (0, 1, 2, 3, 4, 6, 8, 12, 16)


class Tuner:
    """Picks how many guessed tokens to check. On a datacenter GPU checking 16 tokens costs
    about as much as generating one; on an M4 it does not (Llama 3.2 3B: 25 ms for 1 token,
    60 ms for 4, 185 ms for 16), so a long guess that is rejected early is slower than no
    guess. The tuner measures the time of each check size and how often guessed tokens are
    accepted (separately for short and long matches), and checks the number of tokens that
    gives the most expected tokens per second."""

    def __init__(self):
        self.cost = {}                     # check size -> seconds (moving average)
        self.acc = {False: [3.0, 1.0], True: [6.0, 1.0]}  # long match? -> [accepted, rejections]
        self.n = 0

    def _cost(self, k):
        if k in self.cost:
            return self.cost[k]
        known = sorted(self.cost)
        if not known:
            return 1 + 0.4 * k
        j = max((x for x in known if x < k), default=known[0])
        return self.cost[j] * (1 + 0.4 * k) / (1 + 0.4 * j)

    def pick(self, m, available):
        a, r = self.acc[m >= 8]
        p = a / (a + r)  # chance that the next guessed token is accepted
        best, best_rate = 0, 1 / self._cost(0)
        for k in SIZES[1:]:
            if k > available:
                break
            rate = (1 + sum(p ** i for i in range(1, k + 1))) / self._cost(k)
            if rate > best_rate:
                best, best_rate = k, rate
        self.n += 1
        if self.n % 16 == 0:  # now and then, try one size up: its cost may be lower than assumed
            bigger = [k for k in SIZES if best < k <= available]
            if bigger:
                best = bigger[0]
        return best

    def update(self, m, k, seconds, accepted):
        old = self.cost.get(k)
        self.cost[k] = seconds if old is None else 0.8 * old + 0.2 * seconds
        if k:
            st = self.acc[m >= 8]
            st[0] = 0.98 * st[0] + accepted
            st[1] = 0.98 * st[1] + (accepted < k)


TUNERS = {}


def lookup_generate_step(prompt, model, stream, *, context, corpus=None, max_tokens=256, sampler=None,
                         prompt_cache=None, prefill_step_size=512, kv_bits=None, kv_group_size=64,
                         quantized_kv_start=0, **_):
    """Like mlx_lm.generate.speculative_generate_step, with guesses from Lookup instead of a
    draft model. `prompt` is the part of the chat not in `prompt_cache`; `context` is the
    whole chat. Yields (token, logprobs, from_guess). When closed, the cache holds the
    prompt and every token yielded."""
    from mlx_lm.generate import maybe_quantize_kv_cache
    sampler = sampler or (lambda x: mx.argmax(x, axis=-1))
    cache = prompt_cache
    seen = Lookup(context)
    tuner = TUNERS.setdefault(id(model), Tuner())
    y = prompt.astype(mx.uint32)

    def quantize():
        maybe_quantize_kv_cache(cache, quantized_kv_start=quantized_kv_start, kv_group_size=kv_group_size,
                                kv_bits=kv_bits)

    with mx.stream(stream):
        while y.size > 1:
            n = min(prefill_step_size, y.size - 1)
            model(y[:n][None], cache=cache)
            quantize()
            mx.eval([c.state for c in cache])
            y = y[n:]
            mx.clear_cache()

        base = offset(cache)
        ntoks, reply = 0, []
        try:
            while True:
                m, draft = guess(seen, corpus, seen.toks)
                draft = draft[:tuner.pick(m, min(len(draft), max_tokens - ntoks - 1))]
                num_draft = len(draft)
                t0 = time.perf_counter()
                x = mx.concatenate([y, mx.array(draft, mx.uint32)]) if draft else y
                logits = model(x[None], cache=cache)[0]
                quantize()
                logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                toks = sampler(logprobs)
                mx.eval(toks)
                toks = toks.tolist()
                n = 0
                while n < num_draft and toks[n] == draft[n]:
                    n += 1
                tuner.update(m, num_draft, time.perf_counter() - t0, n)
                STATS["spec_steps"] += 1
                STATS["spec_drafted"] += num_draft
                STATS["spec_accepted"] += n
                out = toks[:n + 1]
                for i, t in enumerate(out):
                    ntoks += 1
                    reply.append(t)
                    yield t, logprobs[i], i < n
                    if ntoks == max_tokens:
                        break
                seen.extend(out)
                if ntoks == max_tokens:
                    break
                trim_prompt_cache(cache, num_draft - n)
                y = mx.array(out[-1:], mx.uint32)
        finally:
            # Leave the cache holding exactly the prompt and every token the caller took, as
            # plain decoding does (it feeds each token before yielding the next): the
            # server's prompt cache trims saved chats on that assumption.
            extra = offset(cache) - (base + 1 + ntoks)
            if extra > 0:
                trim_prompt_cache(cache, extra)
            elif extra == -1 and reply:
                model(mx.array(reply[-1:], mx.uint32)[None], cache=cache)
                quantize()
                mx.eval([c.state for c in cache])
            STATS["spec_tokens"] += len(reply)
            if corpus is not None:
                corpus.add(reply)


def offset(cache):
    return next(int(c.offset) for c in cache if isinstance(getattr(c, "offset", None), int))


def usable(prompt_cache, kwargs):
    return (getattr(CONTEXT, "tokens", None) is not None and prompt_cache is not None
            and not kwargs.get("logits_processors") and kwargs.get("input_embeddings") is None
            and can_trim_prompt_cache(prompt_cache))


LOOKUP = object()  # stands in for the draft model in stream_generate


def install(srv, corpus_dir):
    """Serve every request mlx_lm.server would batch one at a time with lookup speculation.
    Models whose cache cannot be rewound (recurrent layers) keep batching."""
    import importlib
    gen = importlib.import_module("mlx_lm.generate")  # the package exports a function of that name
    from mlx_lm.models.cache import make_prompt_cache

    corpora, trimmable = {}, {}
    original_step, original_stream = gen.speculative_generate_step, gen.stream_generate

    def speculative_generate_step(prompt, model, draft_model, stream=gen.generation_stream, **kw):
        if draft_model is not LOOKUP:
            return original_step(prompt, model, draft_model, stream, **kw)
        key = CONTEXT.model
        if key not in corpora:
            name = "".join(c if c.isalnum() else "_" for c in str(key))[-120:]
            corpora[key] = Corpus(os.path.join(corpus_dir, name + ".i32"))
        kw.pop("num_draft_tokens", None)
        kw.pop("logits_processors", None)
        return lookup_generate_step(prompt, model, stream, context=CONTEXT.tokens, corpus=corpora[key], **kw)

    def stream_generate(model, tokenizer, prompt, max_tokens=256, draft_model=None, **kw):
        try:
            if draft_model is None and usable(kw.get("prompt_cache"), kw):
                kw.pop("prompt_progress_callback", None)
                draft_model = LOOKUP
            yield from original_stream(model, tokenizer, prompt, max_tokens, draft_model=draft_model, **kw)
        finally:
            CONTEXT.tokens = None

    gen.speculative_generate_step = speculative_generate_step
    srv.stream_generate = stream_generate

    batchable = srv.ResponseGenerator._is_batchable

    def _is_batchable(self, args):
        mp = self.model_provider
        if mp.model is not None and mp.draft_model is None:
            if mp.model_key not in trimmable:
                trimmable[mp.model_key] = can_trim_prompt_cache(make_prompt_cache(mp.model))
            if trimmable[mp.model_key]:
                return False
        return batchable(self, args)

    srv.ResponseGenerator._is_batchable = _is_batchable
