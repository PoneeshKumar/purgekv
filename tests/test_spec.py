"""Lookup speculation (purgekv.spec): guesses, and replies identical to plain decoding."""
import mlx.core as mx
import pytest
from mlx_lm.generate import generate_step
from mlx_lm.models import llama
from mlx_lm.models.cache import make_prompt_cache

from purgekv import spec


@pytest.fixture(scope="module")
def model():
    mx.random.seed(0)
    m = llama.Model(llama.ModelArgs(model_type="llama", hidden_size=64, num_hidden_layers=2, intermediate_size=128,
                                    num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-5,
                                    vocab_size=50, tie_word_embeddings=True))
    mx.eval(m.parameters())
    return m


def test_guess_continues_the_longest_earlier_match():
    lk = spec.Lookup([1, 2, 3, 4, 5, 9, 9, 2, 3, 7, 8])
    assert lk.guess([0, 1, 2, 3], 4) == (3, [4, 5, 9, 9])  # [1,2,3] beats the later [9,2,3]
    assert lk.guess([5, 2, 3], 2) == (2, [7, 8])            # only a bigram: the most recent one
    assert lk.guess(lk.toks, 4) == (0, [])                    # its own end is not a match
    assert lk.guess([6, 6], 4) == (0, [])


def test_guesses_stop_at_the_end_of_a_reply(tmp_path):
    c = spec.Corpus(str(tmp_path / "c.i32"))
    c.add([1, 2, 3, 4])
    c.add([5, 6, 7])
    assert c.guess([1, 2, 3], 8) == (3, [4])
    assert spec.Corpus(str(tmp_path / "c.i32")).guess([5, 6], 8) == (2, [7])  # read back from disk


def plain(model, prompt, n):
    cache = make_prompt_cache(model)
    out = []
    for t, _ in generate_step(mx.array(prompt), model, max_tokens=n, prompt_cache=cache):
        out.append(t)
    return out


def speculative(model, prompt, n, corpus=None, stop_after=None):
    cache = make_prompt_cache(model)
    out = []
    g = spec.lookup_generate_step(mx.array(prompt), model, mx.default_stream(mx.default_device()),
                                  context=prompt, corpus=corpus, max_tokens=n, prompt_cache=cache)
    for t, _, _ in g:
        out.append(t)
        if len(out) == stop_after:
            break
    g.close()
    return out, cache


@pytest.mark.parametrize("seed", range(4))
def test_same_reply_as_plain_decoding(model, seed, tmp_path):
    import random
    r = random.Random(seed)
    body = [r.randrange(50) for _ in range(40)]
    prompt = body + body[:25]  # the prompt repeats itself, so there is something to guess
    before = dict(spec.STATS)
    corpus = spec.Corpus(str(tmp_path / "c.i32"))
    assert speculative(model, prompt, 60, corpus)[0] == plain(model, prompt, 60)
    assert spec.STATS["spec_accepted"] > before["spec_accepted"]
    # A second run guesses from the first reply too, and still gives the same reply.
    assert speculative(model, prompt, 60, corpus)[0] == plain(model, prompt, 60)


def test_cache_holds_what_was_taken(model):
    prompt = list(range(20)) * 3
    for stop in (1, 7, 30):
        out, cache = speculative(model, prompt, 60, stop_after=stop)
        assert len(out) == stop
        assert cache[0].offset == len(prompt) + stop  # as plain decoding leaves it


def test_install_hooks_into_the_server(tmp_path, monkeypatch):
    import importlib
    import mlx_lm.server as srv
    gen = importlib.import_module("mlx_lm.generate")
    for mod, name in [(srv, "stream_generate"), (gen, "speculative_generate_step")]:
        monkeypatch.setattr(mod, name, getattr(mod, name))  # restored after the test
    monkeypatch.setattr(srv.ResponseGenerator, "_is_batchable", srv.ResponseGenerator._is_batchable)
    spec.install(srv, str(tmp_path))
    assert srv.stream_generate.__module__ == "purgekv.spec"
    assert gen.speculative_generate_step.__module__ == "purgekv.spec"


def test_tuner_checks_long_guesses_only_when_they_pay():
    t = spec.Tuner()
    t.cost = {k: 0.025 * (1 + 0.4 * k) for k in spec.SIZES}  # an M4-like cost: each token adds 40%
    t.acc[True] = [100.0, 1.0]                                # long matches: nearly always right
    t.acc[False] = [1.0, 3.0]                                 # short ones: mostly wrong
    assert t.pick(20, 16) >= 8
    assert t.pick(3, 16) == 0
    t.cost = {k: 0.025 for k in spec.SIZES}                   # a GPU where checking is free
    t.acc[False] = [3.0, 1.0]
    assert t.pick(3, 16) == 16
