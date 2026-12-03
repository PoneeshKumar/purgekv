"""Exp N: new coding-agent sessions that share one long system prompt.

  python research/bench_sessions.py [--model M] [--system 16384] [--sessions 3] [--configs stock,purgekv]

Coding agents (Claude Code, Cline, OpenCode, aider) send the same long system prompt,
instructions plus tool definitions, at the start of every new session. On a Mac its
prefill is the wait before the first token. mlx_lm.server reuses it from RAM while it is
cached there; after a restart, or once it is pushed out of RAM, every new session
recomputes it.

Per config (fresh server and cache directory): `--sessions` new sessions, each with the
same system prompt and a different first task; then the server restarts and
`--sessions` more new sessions start. Measured client-side: time to first token.
"""
import argparse, json, os, shutil, signal, subprocess, sys, tempfile, time, urllib.request
import statistics as st

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="mlx-community/Qwen3-8B-4bit")
ap.add_argument("--system", type=int, default=16384, help="system prompt length, tokens (approx.)")
ap.add_argument("--sessions", type=int, default=3)
ap.add_argument("--ram-gb", type=float, default=0, help="--prompt-cache-bytes; 0 = mlx-lm's default")
ap.add_argument("--max-tokens", type=int, default=24)
ap.add_argument("--configs", default="stock,purgekv")
ap.add_argument("--purgekv-args", default="", help="extra flags for purgekv-server, e.g. '--min-free 90'")
ap.add_argument("--port", type=int, default=8766)
ap.add_argument("--out", default=None)
args = ap.parse_args()
PY = sys.executable
URL = f"http://127.0.0.1:{args.port}"

TASKS = ["Add a --verbose flag to the CLI.", "Why does test_parse_dates fail on Windows?",
         "Rename the Config class to Settings everywhere.", "Write a docstring for load_index().",
         "Make the HTTP client retry on 503.", "Remove the unused imports in utils.py.",
         "Explain what the scheduler does in two lines.", "Add type hints to cache.py.",
         ]


def system_prompt(n_tokens):
    """A coding agent's system prompt: instructions, then tool definitions, then project
    context (real Python source from the standard library), ~n_tokens long."""
    import sysconfig
    tools = []
    for name, desc in [("read_file", "Read a file"), ("write_file", "Write a file"), ("edit", "Replace text in a file"),
                       ("bash", "Run a shell command"), ("grep", "Search files"), ("glob", "List files"),
                       ("run_tests", "Run the test suite"), ("web_fetch", "Fetch a URL")]:
        tools.append(json.dumps({"type": "function", "function": {"name": name, "description": desc, "parameters": {
            "type": "object", "properties": {"path": {"type": "string", "description": "Absolute path"},
                                             "content": {"type": "string"}, "timeout": {"type": "integer"}},
            "required": ["path"]}}}))
    head = ("You are a coding agent working in the user's repository. Be brief. Use the tools to read "
            "and change files; never guess file contents.\n\n# Tools\n" + "\n".join(tools) + "\n\n# Project files\n")
    lib = sysconfig.get_paths()["stdlib"]
    out, n = [head], len(head) / 3.4
    for f in sorted(os.listdir(lib)):
        if not f.endswith(".py"):
            continue
        try:
            s = open(os.path.join(lib, f), encoding="utf-8").read()
        except (OSError, UnicodeDecodeError):
            continue
        out.append(f"## {f}\n{s}")
        n += len(s) / 3.4
        if n >= n_tokens:
            break
    return "\n".join(out)[: int(n_tokens * 3.4)]


CONFIGS = {"stock": ["-m", "mlx_lm", "server"], "purgekv": ["-m", "purgekv.server"]}


def start(cfg, kv_dir, log):
    cmd = [PY, *CONFIGS[cfg], "--model", args.model, "--port", str(args.port)]
    if args.ram_gb:
        cmd += ["--prompt-cache-bytes", str(int(args.ram_gb * 1e9))]
    if cfg == "purgekv":
        cmd += ["--kv-dir", kv_dir, *args.purgekv_args.split()]
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(600):
        try:
            urllib.request.urlopen(URL + "/health", timeout=1)
            return p
        except Exception:
            if p.poll() is not None:
                raise RuntimeError(f"{cfg} server exited; see {log.name}")
            time.sleep(0.5)
    raise RuntimeError("server did not start")


def stop(p):
    p.send_signal(signal.SIGINT)
    try:
        p.wait(20)
    except subprocess.TimeoutExpired:
        p.kill(); p.wait()


def turn(messages):
    body = json.dumps({"model": args.model, "messages": messages, "max_tokens": args.max_tokens,
                       "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True},
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(URL + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft, text, usage = None, [], {}
    with urllib.request.urlopen(req, timeout=1800) as r:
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
    return ttft or (time.perf_counter() - t0), "".join(text), usage


def run(cfg, system):
    kv_dir = tempfile.mkdtemp(prefix=f"purgekv-sessions-{cfg}-", dir=os.environ.get("SPILL_DIR"))
    log = open(f"results/sessions_{cfg}.log", "w")
    rows, p = [], start(cfg, kv_dir, log)
    try:
        for phase in ("first start", "after restart"):
            if phase == "after restart":
                stop(p); p = start(cfg, kv_dir, log)
            for i in range(args.sessions):
                task = TASKS[(i + (args.sessions if phase == "after restart" else 0)) % len(TASKS)]
                msgs = [{"role": "system", "content": system}, {"role": "user", "content": task}]
                ttft, text, usage = turn(msgs)
                row = {"phase": phase, "session": i, "ttft": round(ttft, 3), "text": text,
                       "prompt_tokens": usage.get("prompt_tokens"),
                       "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens")}
                rows.append(row)
                print(cfg, json.dumps({k: v for k, v in row.items() if k != "text"}), flush=True)
    finally:
        stop(p)
        log.close()
    stats = {}
    sp = os.path.join(kv_dir, "stats.json")
    if os.path.exists(sp):
        stats = json.load(open(sp))
    disk = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(kv_dir) for f in fs)
    shutil.rmtree(kv_dir, ignore_errors=True)
    first = [r["ttft"] for r in rows if r["phase"] == "first start"]
    after = [r["ttft"] for r in rows if r["phase"] == "after restart"]
    return {"rows": rows, "stats_after_restart": stats, "disk_gb": round(disk / 1e9, 3),
            "very_first_ttft": first[0], "new_session_ttft_median": round(st.median(first[1:]), 3),
            "after_restart_first_ttft": after[0], "after_restart_ttft_median": round(st.median(after), 3)}


os.makedirs("results", exist_ok=True)
system = system_prompt(args.system)
out = {"args": vars(args), "chip": os.popen("sysctl -n machdep.cpu.brand_string").read().strip(),
       "ram_gb": int(os.popen("sysctl -n hw.memsize").read()) // 2**30, "configs": {}}
path = args.out or f"results/sessions_{args.model.split('/')[-1]}.json"
for cfg in args.configs.split(","):
    out["configs"][cfg] = run(cfg, system)
    json.dump(out, open(path, "w"), indent=1)
    print(cfg, {k: v for k, v in out["configs"][cfg].items() if k != "rows"}, flush=True)
if all(c in out["configs"] for c in ("stock", "purgekv")):
    a = [r["text"] for r in out["configs"]["purgekv"]["rows"]]
    b = [r["text"] for r in out["configs"]["stock"]["rows"]]
    out["identical_replies"] = f"{sum(x == y for x, y in zip(a, b))}/{len(a)}"
    json.dump(out, open(path, "w"), indent=1)
    print("identical", out["identical_replies"])
print("wrote", path)
