"""kvbench's workloads and report, without starting a server."""
import argparse

import pytest

from kvbench.__main__ import ENGINES, SCENARIOS, dir_bytes, markdown, replay, summarize


def args(**kw):
    a = dict(model="m", ctx=256, agents=2, rounds=2, sessions=2, think_s=0, max_tokens=8, ram_gb=0,
             reference="mlx-lm-nocache")
    a.update(kw)
    return argparse.Namespace(**a)


class FakeEngine:
    """Answers every request at once; records what it was sent."""
    name = "fake"

    def __init__(self, text=lambda msgs: f"reply {len(msgs)}"):
        self.text, self.sent, self.restarts = text, [], 0
        self.io = {"peak_bytes": 2e9, "read_bytes": 1e8, "written_bytes": 2e8}

    def start(self):
        pass

    def stop(self):
        pass

    def restart(self):
        self.restarts += 1

    def chat(self, messages):
        self.sent.append([dict(m) for m in messages])
        return {"ttft": 0.5, "text": self.text(messages), "prompt_tokens": 100, "cached_tokens": 80}


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_every_engine_gets_the_same_requests(scenario):
    a, b = FakeEngine(), FakeEngine(text=lambda msgs: "something else")
    ref = replay(a, scenario, args())
    rows = replay(b, scenario, args(), reference=ref)
    assert a.sent == b.sent  # histories are built from the reference's replies
    assert a.restarts == b.restarts == 1
    assert [r["key"] for r in rows] == [r["key"] for r in ref]
    assert not any(r["matches"] for r in rows) and all(r["first_diff"] == 0 for r in rows)


def test_volatile_prompts_differ_only_in_their_first_line():
    eng = FakeEngine()
    replay(eng, "volatile", args())
    systems = [m[0]["content"] for m in eng.sent]
    assert len(set(systems)) == len(systems)
    assert len({s.split("\n", 1)[1] for s in systems}) == 1


def test_agents_history_grows_by_a_tool_result_and_a_reply():
    eng = FakeEngine()
    rows = replay(eng, "agents", args())
    assert [r["key"] for r in rows][-2:] == ["r2/agent0/after-restart", "r2/agent1/after-restart"]
    first, second = eng.sent[0], eng.sent[2]  # agent 0, rounds 0 and 1
    assert second[:2] == first and second[2]["role"] == "assistant" and second[3]["role"] == "user"


def test_summary_and_report():
    ref_eng, eng = FakeEngine(), FakeEngine()
    ref = replay(ref_eng, "sessions", args())
    for r in ref:
        r["ttft"] = 2.0
    rows = replay(eng, "sessions", args(), reference=ref)
    s = summarize(rows, eng)
    assert s["speedup_vs_cold_median"] == 4.0 and s["reused_fraction_median"] == 0.8
    assert s["matches_reference"] == f"{len(rows)}/{len(rows)}" and s["peak_memory_gb"] == 2.0
    out = {"args": vars(args()), "machine": "test", "results": {"sessions": {
        "fake": {"rows": rows, "summary": s, "cache_dir_gb": 0.1}}}}
    md = markdown(out)
    assert "| fake | 0.5 s | 0.5 s | 4.0× | 80% |" in md and s["first_after_restart_ttft"] == 0.5


def test_builtin_engines_have_placeholders():
    for name, (cmd, ram, served) in ENGINES.items():
        assert "{port}" in cmd and ("{model}" in cmd or "{model_dir}" in cmd), name
        assert not ram or "{ram_bytes}" in ram or "{ram_mb}" in ram, name
        assert served in ("{model}", "{model_name}"), name


def test_cache_size_skips_the_linked_model(tmp_path):
    (tmp_path / "weights").write_bytes(b"w" * 1000)
    cache = tmp_path / "cache"
    (cache / "models").mkdir(parents=True)
    (cache / "models" / "weights").symlink_to(tmp_path / "weights")
    (cache / "kv").write_bytes(b"k" * 10)
    assert dir_bytes(cache) == 10
