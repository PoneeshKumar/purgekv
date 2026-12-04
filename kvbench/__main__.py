"""kvbench: replay agent-style workloads against local LLM servers and measure KV cache reuse.

  python -m kvbench --model mlx-community/Llama-3.2-1B-Instruct-4bit \\
                    --engines mlx-lm,purgekv --scenarios agents,sessions,volatile

  # any other OpenAI-compatible server: a launch command with placeholders
  python -m kvbench --model M --engines mlx-lm \\
      --engine 'my-server=my-server serve {model} --port {port} --cache-dir {cache_dir}'

What it answers, per engine and workload:
  * Speed: time to first token (TTFT) per request, and the speedup over computing the
    same prompt with no cache ("cold", measured on the reference engine).
  * Reuse: cached tokens per request, when the engine reports them (OpenAI usage field
    prompt_tokens_details.cached_tokens).
  * Correctness: does each reply match the reference engine's reply with no cache?
    Greedy decoding, same prompts for every engine. (A mismatch is not always a bug:
    some engines' cached and uncached paths differ slightly in floating point. The
    report shows where the first difference is.)
  * Cost: peak memory of the server process (macOS phys_footprint, GPU memory
    included), bytes it read from and wrote to disk after loading the model, and the
    size of its cache directory.

Every engine gets exactly the same requests: the conversation history is built from
the reference engine's replies, so an engine that answers differently does not change
what the next request looks like.

Workloads (sizes scale with --ctx):
  agents    N agents, each with its own long context, take turns; each turn adds a
            tool result. Then the server restarts and every agent takes one more turn.
  sessions  New sessions that share one long system prompt (as coding agents send).
            Then a restart and more new sessions.
  edits     Like agents, but each turn asks for one function of the file in context,
            rewritten in full: long replies that copy the prompt, as real edits do.
  volatile  Like sessions, but the system prompt starts with a line that changes on
            every request (a session id and a timestamp), as some agent harnesses do.
            Prefix caching cannot reuse anything here; it measures the cost of that.
"""
import argparse, ctypes, datetime, json, os, platform, shlex, shutil, signal, statistics as st
import subprocess, sys, tempfile, threading, time, urllib.request, uuid

PY = sys.executable

ENGINES = {
    # name: (command, flags added when --ram-gb is given, model id to send in requests)
    # Placeholders: {model} (Hugging Face id), {model_path} (its local copy), {model_name}
    # (last part of the id), {model_dir} (a folder holding the model as {model_name}/),
    # {port}, {cache_dir} (empty, per engine and workload), {ram_bytes}, {ram_mb}, {py}.
    "mlx-lm-nocache": ("{py} -m mlx_lm server --model {model} --port {port} --prompt-cache-size 0", "", "{model}"),
    "mlx-lm": ("{py} -m mlx_lm server --model {model} --port {port}", "--prompt-cache-bytes {ram_bytes}", "{model}"),
    "purgekv": ("{py} -m purgekv.server --model {model} --port {port} --kv-dir {cache_dir}",
                "--prompt-cache-bytes {ram_bytes}", "{model}"),
    "purgekv-spec": ("{py} -m purgekv.server --model {model} --port {port} --kv-dir {cache_dir} --spec",
                     "--prompt-cache-bytes {ram_bytes}", "{model}"),
    # Other servers: their executables must be on PATH. HOME is pointed at the cache
    # folder so oMLX does not write its settings into ~/.omlx.
    "omlx": ("env HOME={cache_dir}/home omlx serve --model-dir {model_dir} --port {port} "
             "--paged-ssd-cache-dir {cache_dir}/ssd", "--hot-cache-max-size {ram_mb}MB", "{model_name}"),
    "vllm-mlx": ("vllm-mlx serve {model} --port {port} --continuous-batching --ssd-cache-dir {cache_dir}/ssd",
                 "--cache-memory-mb {ram_mb}", "{model}"),
}


def memory_free():
    """Percent of RAM available (macOS kern.memorystatus_level), or None."""
    if _libc is None:
        return None
    v, n = ctypes.c_int(), ctypes.c_size_t(4)
    if _libc.sysctlbyname(b"kern.memorystatus_level", ctypes.byref(v), ctypes.byref(n), None, 0) != 0:
        return None
    return v.value


class OutOfMemory(RuntimeError):
    pass


_libc = ctypes.CDLL(None) if sys.platform == "darwin" else None


# ---- process metrics (macOS) --------------------------------------------------------

def rusage(pid):
    """Peak memory and disk I/O of a process, from proc_pid_rusage(RUSAGE_INFO_V4).
    phys_footprint is what Activity Monitor shows as Memory; on Apple Silicon it
    includes the GPU's (Metal) allocations."""
    if _libc is None:
        return None
    b = (ctypes.c_uint64 * 64)()
    if _libc.proc_pid_rusage(pid, 4, b) != 0:
        return None
    return {"peak_bytes": b[30], "read_bytes": b[18], "written_bytes": b[19]}


def dir_bytes(path):
    """Bytes of the real files under path; links (the model folder kvbench builds) don't count."""
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs
               if os.path.isfile(os.path.join(d, f)) and not os.path.islink(os.path.join(d, f)))


# ---- an engine under test -----------------------------------------------------------
class Engine:
    def __init__(self, name, cmd, args, log_dir):
        self.name, self.cmd, self.args = name, cmd, args
        self.url = f"http://127.0.0.1:{args.port}"
        self.cache_dir = tempfile.mkdtemp(prefix=f"kvbench-{name}-")
        self.log = open(os.path.join(log_dir, f"{name}.log"), "a")
        self.p, self.io = None, {"read_bytes": 0, "written_bytes": 0, "peak_bytes": 0}
        self.oom = None
        name = self.args.model.rstrip("/").split("/")[-1]
        path = self.args.model
        if not os.path.isdir(path):
            try:  # the local copy's folder, found through its config.json (mlx-lm downloads skip
                # README.md, so a whole-snapshot lookup calls the copy incomplete)
                from huggingface_hub import try_to_load_from_cache
                cfg = try_to_load_from_cache(self.args.model, "config.json")
                path = os.path.dirname(cfg) if isinstance(cfg, str) else self.args.model
            except Exception:
                path = self.args.model  # not downloaded yet: engines that need a path will say so
        model_dir = os.path.join(self.cache_dir, "models")
        os.makedirs(model_dir)
        if os.path.isdir(path):  # a real folder of links: some servers don't follow a linked folder
            os.makedirs(os.path.join(model_dir, name))
            for f in os.listdir(path):
                os.symlink(os.path.realpath(os.path.join(path, f)), os.path.join(model_dir, name, f))
        os.makedirs(os.path.join(self.cache_dir, "home"))
        os.makedirs(os.path.join(self.cache_dir, "ssd"))
        q = shlex.quote
        self.fmt = {"py": q(PY), "model": q(self.args.model), "model_path": q(path), "model_name": q(name),
                    "model_dir": q(model_dir), "port": self.args.port, "cache_dir": q(self.cache_dir),
                    "ram_bytes": int(self.args.ram_gb * 1e9), "ram_mb": int(self.args.ram_gb * 1000)}
        self.request_model = (self.cmd[2] if len(self.cmd) > 2 else "{model}").format(
            **{**self.fmt, "model": self.args.model, "model_name": name})

    def _watch(self, p):
        """Kill the server if the Mac runs short of memory, before macOS does worse."""
        while p.poll() is None:
            free = memory_free()
            if free is not None and free < self.args.stop_below_free:
                self.oom = free
                print(f"  !! only {free}% of RAM free (limit {self.args.stop_below_free}%): stopping {self.name}",
                      flush=True)
                p.kill()
                return
            time.sleep(0.5)

    def start(self):
        cmd, ram_flags = self.cmd[0], self.cmd[1]
        line = cmd.format(**self.fmt) + (" " + ram_flags.format(**self.fmt) if self.args.ram_gb and ram_flags else "")
        free = memory_free()
        if free is not None and free < self.args.stop_below_free + 10:
            raise OutOfMemory(f"only {free}% of RAM free; not starting {self.name}")
        env = dict(os.environ, HF_HUB_OFFLINE="1")  # never download a model in the middle of a benchmark
        self.p = subprocess.Popen(shlex.split(line), stdout=self.log, stderr=subprocess.STDOUT, env=env)
        threading.Thread(target=self._watch, args=(self.p,), daemon=True).start()
        t = time.time()
        while time.time() - t < self.args.start_timeout:
            if self.oom is not None:
                raise OutOfMemory(f"{self.name} stopped: {self.oom}% of RAM free")
            if self.p.poll() is not None:
                raise RuntimeError(f"{self.name} exited while starting; see {self.log.name}")
            try:
                urllib.request.urlopen(self.url + "/v1/models", timeout=2)
                break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError(f"{self.name} did not answer on {self.url} within {self.args.start_timeout}s")
        self.base = rusage(self.p.pid) or {}  # I/O so far is loading the model: not counted

    def stop(self):
        if self.p is None:
            return
        u = rusage(self.p.pid)
        if u:
            self.io["peak_bytes"] = max(self.io["peak_bytes"], u["peak_bytes"])
            for k in ("read_bytes", "written_bytes"):
                self.io[k] += u[k] - self.base.get(k, 0)
        self.p.send_signal(signal.SIGINT)
        try:
            self.p.wait(30)
        except subprocess.TimeoutExpired:
            self.p.kill(); self.p.wait()
        self.p = None

    def restart(self):
        self.stop(); self.start()

    def close(self):
        self.stop()
        disk = dir_bytes(self.cache_dir)
        shutil.rmtree(self.cache_dir, ignore_errors=True)
        self.log.close()
        return disk

    def chat(self, messages):
        try:
            return self._chat(messages)
        except Exception:
            if self.oom is not None:
                raise OutOfMemory(f"{self.name} stopped: {self.oom}% of RAM free")
            raise

    def _chat(self, messages):
        body = json.dumps({"model": self.request_model, "messages": messages, "max_tokens": self.args.max_tokens,
                           "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True},
                           "chat_template_kwargs": {"enable_thinking": False}}).encode()
        req = urllib.request.Request(self.url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
        t0 = time.perf_counter()
        ttft, text, usage = None, [], {}
        with urllib.request.urlopen(req, timeout=self.args.request_timeout) as r:
            for line in r:
                line = line.decode().strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                d = json.loads(line[5:])
                if d.get("usage"):
                    usage = d["usage"]
                for ch in d.get("choices", []):
                    c = ch.get("delta", {}).get("content")
                    if c:
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                        text.append(c)
        total = time.perf_counter() - t0
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        return {"ttft": round(ttft if ttft is not None else total, 3), "total_s": round(total, 3), "text": "".join(text),
                "prompt_tokens": usage.get("prompt_tokens"), "cached_tokens": cached,
                "completion_tokens": usage.get("completion_tokens")}


# ---- workloads ----------------------------------------------------------------------
def source_text(n_tokens, seed):
    """~n_tokens of real Python source from the standard library, different per seed."""
    import random, sysconfig
    lib = sysconfig.get_paths()["stdlib"]
    files = sorted(f for f in os.listdir(lib) if f.endswith(".py"))
    random.Random(seed).shuffle(files)
    out, n = [], 0
    for f in files:
        try:
            s = open(os.path.join(lib, f), encoding="utf-8").read()
        except (OSError, UnicodeDecodeError):
            continue
        out.append(f"# file: {f}\n{s}")
        n += len(s) / 3.4
        if n >= n_tokens:
            break
    return "\n".join(out)[: int(n_tokens * 3.4)]


TOOLS = "\n".join(json.dumps({"type": "function", "function": {"name": n, "description": d, "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path"]}}})
    for n, d in [("read_file", "Read a file"), ("write_file", "Write a file"), ("edit", "Replace text in a file"),
                 ("bash", "Run a shell command"), ("grep", "Search files"), ("run_tests", "Run the test suite")])
TASKS = ["Add a --verbose flag to the CLI.", "Why does test_parse_dates fail on Windows?",
         "Rename the Config class to Settings.", "Write a docstring for load_index().",
         "Make the HTTP client retry on 503.", "Remove the unused imports in utils.py.",
         "Explain the scheduler in two lines.", "Add type hints to cache.py."]


def system_prompt(n_tokens):
    head = ("You are a coding agent working in the user's repository. Be brief. Use the tools to read and "
            "change files.\n\n# Tools\n" + TOOLS + "\n\n# Project files\n")
    return head + source_text(n_tokens, 7)


def tool_result(agent, rnd):
    return (f"Tool result (run_tests, round {rnd}): " + ", ".join(f"test_{agent}_{rnd}_{i} PASSED" for i in range(18))
            + ". 0 failed. What next? One line.")


def scenario_agents(args):
    """Yields ("chat", key, messages) or ("restart",). `key` names a request; the caller
    sends the reply for it back with .send(), and the history uses the reference's reply."""
    hist = {a: [{"role": "system", "content": "You are a coding agent. Be brief."},
                {"role": "user", "content": "Here is the repository:\n" + source_text(args.ctx, 100 + a)}]
            for a in range(args.agents)}
    for rnd in range(args.rounds + 1):
        if rnd == args.rounds:
            yield ("restart",)
        for a in range(args.agents):
            if rnd > 0:
                hist[a].append({"role": "user", "content": tool_result(a, rnd)})
            reply = yield ("chat", f"r{rnd}/agent{a}" + ("/after-restart" if rnd == args.rounds else ""), hist[a])
            hist[a].append({"role": "assistant", "content": reply})
            yield ("think", args.think_s)


def scenario_sessions(args, volatile=False):
    system = system_prompt(2 * args.ctx)
    for i in range(args.sessions * 2):
        if i == args.sessions:
            yield ("restart",)
        sp = system
        if volatile:
            stamp = datetime.datetime(2026, 1, 1) + datetime.timedelta(minutes=17 * i)
            sp = f"Session {uuid.UUID(int=i + 1)} started {stamp.isoformat()}.\n" + system
        tag = f"session{i}" + ("/after-restart" if i >= args.sessions else "")
        yield ("chat", tag, [{"role": "system", "content": sp}, {"role": "user", "content": TASKS[i % len(TASKS)]}])
        yield ("think", args.think_s)


def scenario_edits(args):
    """Coding agents that edit files: each turn asks for one function of a file in the
    context, rewritten in full. Replies copy long runs of the prompt, as real edits do."""
    import ast, random, sysconfig
    lib = sysconfig.get_paths()["stdlib"]
    files = sorted(f for f in os.listdir(lib) if f.endswith(".py"))
    random.Random(3).shuffle(files)
    work = []
    for f in files:
        try:
            src = open(os.path.join(lib, f), encoding="utf-8").read()
            fns = [n.name for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef)
                   and 8 <= n.end_lineno - n.lineno <= 30 and not n.name.startswith("_")]
        except (OSError, UnicodeDecodeError, SyntaxError):
            continue
        if len(src) / 3.4 <= args.ctx and len(fns) >= args.rounds + 1:
            work.append((f, src, fns))
        if len(work) == args.agents:
            break
    hist = {a: [{"role": "system", "content": "You are a coding agent. Reply with code only."},
                {"role": "user", "content": f"Here is {f}:\n```python\n{src}\n```"}] for a, (f, src, _) in enumerate(work)}
    for rnd in range(args.rounds + 1):
        if rnd == args.rounds:
            yield ("restart",)
        for a, (f, _, fns) in enumerate(work):
            if rnd > 0:
                hist[a].append({"role": "user", "content": "Tests pass."})
                hist[a].append({"role": "assistant", "content": "OK."})
            hist[a].append({"role": "user", "content": f"Add type hints to {fns[rnd]}() in {f}. "
                            "Reply with the whole updated function and nothing else."})
            reply = yield ("chat", f"r{rnd}/agent{a}" + ("/after-restart" if rnd == args.rounds else ""), hist[a])
            hist[a].append({"role": "assistant", "content": reply})
            yield ("think", args.think_s)


SCENARIOS = {"agents": scenario_agents, "edits": scenario_edits, "sessions": scenario_sessions,
             "volatile": lambda a: scenario_sessions(a, volatile=True)}


def replay(engine, scenario, args, reference=None):
    """Run one workload on one engine. With `reference` (the reference engine's rows),
    histories use its replies so every engine sees identical requests."""
    rows, gen = [], SCENARIOS[scenario](args)
    engine.start()
    try:
        step, send = next(gen), None
        while True:
            if step[0] == "restart":
                engine.restart()
            elif step[0] == "think":
                time.sleep(step[1])
            else:
                _, key, messages = step
                row = engine.chat(messages)
                row["key"] = key
                if reference is not None:
                    ref = reference[len(rows)]
                    assert ref["key"] == key, "workloads must be deterministic"
                    row["matches"] = row["text"] == ref["text"]
                    if not row["matches"]:
                        a, b = row["text"], ref["text"]
                        row["first_diff"] = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
                    row["cold_ttft"] = ref["ttft"]
                rows.append(row)
                print(f"  {engine.name:>14} {scenario:<9} {key:<28} ttft {row['ttft']:7.3f}s  "
                      f"cached {row['cached_tokens']}/{row['prompt_tokens']}"
                      + ("" if reference is None else "  same" if row["matches"] else "  DIFFERENT"), flush=True)
                send = (reference[len(rows) - 1]["text"] if reference is not None else row["text"])
            step = gen.send(send) if step[0] == "chat" else next(gen)
    except StopIteration:
        pass
    finally:
        engine.stop()
    return rows


def summarize(rows, engine):
    def med(xs):
        xs = [x for x in xs if x is not None]
        return round(st.median(xs), 3) if xs else None
    warm = [r for r in rows if "after-restart" not in r["key"]][1:]  # the first request is always cold
    after = [r for r in rows if "after-restart" in r["key"]]
    speed = [r["cold_ttft"] / r["ttft"] for r in rows if r.get("cold_ttft") and r["ttft"] > 0]
    reuse = [r["cached_tokens"] / r["prompt_tokens"] for r in rows
             if r.get("cached_tokens") is not None and r.get("prompt_tokens")]
    return {"ttft_median": med(r["ttft"] for r in warm), "after_restart_ttft_median": med(r["ttft"] for r in after),
            "first_after_restart_ttft": after[0]["ttft"] if after else None,
            "speedup_vs_cold_median": med(speed), "reused_fraction_median": med(reuse),
            "decode_share": (lambda t, d: round(d / t, 3) if t else None)(
                sum(r.get("total_s", 0) for r in rows), sum(r.get("total_s", r["ttft"]) - r["ttft"] for r in rows)),
            "decode_tok_s": (lambda n, d: round(n / d, 1) if d > 0 else None)(
                sum((r.get("completion_tokens") or 1) - 1 for r in rows),
                sum(r.get("total_s", r["ttft"]) - r["ttft"] for r in rows)),
            "matches_reference": f"{sum(r.get('matches', False) for r in rows)}/{len(rows)}",
            "peak_memory_gb": round(engine.io["peak_bytes"] / 1e9, 2),
            "disk_read_gb": round(engine.io["read_bytes"] / 1e9, 3),
            "disk_written_gb": round(engine.io["written_bytes"] / 1e9, 3)}


def markdown(out):
    lines = [f"# kvbench: {out['args']['model']}", "",
             f"{out['machine']} · ctx {out['args']['ctx']} · RAM budget "
             f"{out['args']['ram_gb'] or 'engine default'} GB · reference: {out['args']['reference']}", ""]
    for sc, engines in out["results"].items():
        lines += [f"## {sc}", "", "| engine | TTFT median | first request after restart | speedup vs no cache | "
                  "reused | decode share | decode tok/s | same reply as no cache | peak memory | SSD read / written | "
                  "cache on disk |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for name, r in engines.items():
            if "error" in r:
                lines.append(f"| {name} | failed: {r['error'][:80]} |||||||||| ")
                continue
            s = r["summary"]
            f = (lambda v, u="": "—" if v is None else f"{v}{u}")
            reused = "—" if s["reused_fraction_median"] is None else f"{s['reused_fraction_median']:.0%}"
            lines.append(f"| {name} | {f(s['ttft_median'], ' s')} | {f(s['first_after_restart_ttft'], ' s')} | "
                         f"{f(s['speedup_vs_cold_median'], '×')} | {reused} | "
                         f"{'—' if s.get('decode_share') is None else format(s['decode_share'], '.0%')} | "
                         f"{f(s.get('decode_tok_s'))} | "
                         f"{s['matches_reference']} | {s['peak_memory_gb']} GB | "
                         f"{s['disk_read_gb']} / {s['disk_written_gb']} GB | {r['cache_dir_gb']} GB |")
        lines.append("")
    if out.get("stopped"):
        lines += [f"**Stopped early:** {out['stopped']}", ""]
    lines += ["“Same reply as no cache” compares greedy replies with the reference engine computing each prompt "
              "from scratch. A cache hit can legitimately change a reply: the cached keys and values of a reply were "
              "computed one token at a time while it was generated, and the reference computes them all at once, so "
              "the floating-point results differ slightly. (On mlx-lm, stock's own RAM cache shows such differences "
              "too.) Treat a mismatch as a lead to check, not as proof of a bug. The JSON file has every reply and the "
              "character where it first differs.", "",
              "Speedup is the reference's time to first token for the same request divided by the engine's. Peak "
              "memory is the server process's phys_footprint (GPU memory included). SSD read and written count only "
              "what the server did after it loaded the model. Reused is cached_tokens / prompt_tokens, for engines "
              "that report it. Decode share is the time after the first token over the whole request time, summed over the "
              "workload; decode tok/s is the tokens after the first over that time. Cache on disk is what the server left in its cache directory, model excluded.", ""]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="model every engine serves (required unless --report)")
    ap.add_argument("--engines", default="mlx-lm,purgekv", help=f"comma list of {', '.join(ENGINES)} or --engine names")
    ap.add_argument("--engine", action="append", default=[], metavar="NAME=COMMAND",
                    help="add an engine: a command with {model} {port} {cache_dir} {py} placeholders")
    ap.add_argument("--reference", default="mlx-lm-nocache", help="engine that computes every prompt from scratch")
    ap.add_argument("--scenarios", default="agents,sessions,volatile")
    ap.add_argument("--ctx", type=int, default=4096, help="tokens of context per agent (sessions: 2x for the system prompt)")
    ap.add_argument("--agents", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--sessions", type=int, default=3, help="new sessions before and after the restart")
    ap.add_argument("--think-s", type=float, default=1.0, help="pause after each reply (tool time / user think time)")
    ap.add_argument("--ram-gb", type=float, default=0, help="RAM budget for cached prompts, for engines that take one")
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--stop-below-free", type=float, default=20,
                    help="kill the server under test and stop if less than this %% of RAM is free")
    ap.add_argument("--start-timeout", type=float, default=600)
    ap.add_argument("--request-timeout", type=float, default=1800)
    ap.add_argument("--out", default="kvbench-results")
    ap.add_argument("--report", metavar="JSON", help="only re-render the Markdown report of an earlier run")
    args = ap.parse_args(argv)
    if not args.report and not args.model:
        ap.error("--model is required")
    if args.report:
        out = json.load(open(args.report))
        for engines in out["results"].values():
            for r in engines.values():
                after = [x for x in r["rows"] if "after-restart" in x["key"]]
                r["summary"].setdefault("first_after_restart_ttft", after[0]["ttft"] if after else None)
        path = args.report[:-5] + ".md"
        open(path, "w").write(markdown(out))
        print(markdown(out) + f"\nwrote {path}")
        return

    engines = dict(ENGINES)
    for spec in args.engine:
        name, _, cmd = spec.partition("=")
        if not cmd:
            ap.error(f"--engine {spec!r}: expected NAME=COMMAND")
        name, _, served = name.partition("@")  # NAME@MODEL_ID: the model id it expects in requests
        engines[name.strip()] = (cmd.strip(), "", served.strip() or "{model}")
    names = [e.strip() for e in args.engines.split(",") if e.strip()]
    for n in names + [args.reference]:
        if n not in engines:
            ap.error(f"unknown engine {n!r}")
    os.makedirs(args.out, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    log_dir = os.path.join(args.out, f"logs-{stamp}")
    os.makedirs(log_dir)
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    mem = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout.strip()
    out = {"args": vars(args), "machine": f"{chip}, {int(mem or 0) // 2**30} GB, macOS {platform.mac_ver()[0]}",
           "results": {}}
    path = os.path.join(args.out, f"kvbench-{args.model.split('/')[-1]}-{stamp}")
    try:
        for sc in args.scenarios.split(","):
            sc = sc.strip()
            if sc not in SCENARIOS:
                ap.error(f"unknown scenario {sc!r}; one of {', '.join(SCENARIOS)}")
            print(f"[{sc}] reference: {args.reference}", flush=True)
            ref_engine = Engine(args.reference, engines[args.reference], args, log_dir)
            try:
                ref = replay(ref_engine, sc, args)
            finally:
                ref_engine.close()
            out["results"][sc] = {}
            for n in names:
                print(f"[{sc}] {n}", flush=True)
                e = Engine(n, engines[n], args, log_dir)
                try:
                    rows = replay(e, sc, args, reference=ref)
                except OutOfMemory:
                    e.close()
                    raise
                except Exception as err:  # one engine failing should not lose the others' results
                    e.close()
                    print(f"  {n} failed: {err!r}; see {e.log.name}", flush=True)
                    out["results"][sc][n] = {"error": repr(err)}
                    continue
                disk = e.close()
                out["results"][sc][n] = {"rows": rows, "summary": summarize(rows, e),
                                         "cache_dir_gb": round(disk / 1e9, 3)}
                json.dump(out, open(path + ".json", "w"), indent=1)
    except OutOfMemory as err:
        print(f"stopped early: {err}", flush=True)
        out["stopped"] = str(err)
    json.dump(out, open(path + ".json", "w"), indent=1)
    open(path + ".md", "w").write(markdown(out))
    print("\n" + markdown(out))
    print(f"wrote {path}.json and {path}.md")


if __name__ == "__main__":
    main()
