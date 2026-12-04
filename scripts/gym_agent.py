#!/usr/bin/env python
"""Minimal agent harness for the gym — Pi's design (badlogic/pi-mono, packages/agent),
mirrored in Python and scoped to one episode workspace. No Hermes.

Pi's essence, kept exactly:
  * four tools: read, write, edit (exact unique-text replacement), bash
  * one loop: assistant turn -> tool calls -> results appended -> repeat while
    the model calls tools; a 'length' stop fails the tool calls instead of
    executing truncated arguments; unknown tool -> error result
  * the session is in memory and ephemeral; the caller supplies the system prompt
    (ours is ~600 characters, not 45,000 tokens)

Gym additions (the "adapter"):
  * the workspace IS the judge's canvas-holdout workspace (full gold applied,
    canvas reverted to base); every path is resolved inside it
  * tests are read-only for the agent: edits to test files are refused and a
    bash-side rewrite of a test file is detected by hash -> episode invalid
  * when the model stops, the harness runs the episode's F2P FILE tests itself
    and records pass/fail — the judge, not the model, decides
  * the task message names the file and the line range to fix, and shows the
    failing tests' source when the issue text is only a title

Usage:
  uv run python scripts/gym_agent.py --model gemma4:31b --limit 5 --out results/agent_gemma4.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import arena  # noqa: E402
from src.miner import TEST_RE  # noqa: E402
from src.audit import _pytest  # noqa: E402
from scripts.bench_base import hunk_split, _base_file_text, WORKROOT  # noqa: E402
from scripts.bench_one import find_episode, parse_ok  # noqa: E402

SYSTEM = (
    "You are a coding agent inside a Python repository. Procedure, in order: "
    "(1) run the tests with bash to see which test fails and how; "
    "(2) read the failing test; (3) read the source region named in the task; "
    "(4) edit the source with exact oldText -> newText (oldText copied verbatim from `read`, unique); "
    "(5) run the tests again; if still failing, change the edit based on the new failure and repeat. "
    "Rules: never edit test files; read in ranges of at most 120 lines; one edit at a time. "
    "Stop when the tests pass or nothing is left to try, then reply DONE."
)

TOOLS = [
    {"type": "function", "function": {
        "name": "read", "description": "Read a file with line numbers. Optional start/end line range.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "start": {"type": "integer"}, "end": {"type": "integer"}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write", "description": "Create or overwrite a file with the given content.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                       "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "edit", "description": "Edit a file by exact text replacement. Each edits[].oldText must match a unique, "
                                       "non-overlapping region of the original file. Copy oldText exactly, including indentation.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"},
            "edits": {"type": "array", "items": {"type": "object", "properties": {
                "oldText": {"type": "string"}, "newText": {"type": "string"}}, "required": ["oldText", "newText"]}}},
            "required": ["path", "edits"]}}},
    {"type": "function", "function": {
        "name": "bash", "description": "Run a shell command in the repository root (e.g. the tests). Output is the last 60 lines.",
        "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}}},
]


# ---------------------------------------------------------------- provider
def ollama_warm(model: str, num_ctx: int | None, timeout: int = 1200) -> float:
    """Load the model BEFORE asking anything. Ollama answers a request that arrives while the
    runner is loading (or reloading for a different num_ctx) with `done_reason: load` and EMPTY
    content; that is not model output (Dec 3: four probe answers were lost this way)."""
    t0 = time.time()
    req = urllib.request.Request("http://127.0.0.1:11434/api/generate",
                                 data=json.dumps({"model": model, "prompt": "", "keep_alive": "30m",
                                                  **({"options": {"num_ctx": num_ctx}} if num_ctx else {})}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        r.read()          # returns when the load is SCHEDULED, not finished (server log 15:50:47 vs 15:50:50)
    ping = urllib.request.Request("http://127.0.0.1:11434/api/chat",
                                  data=json.dumps({"model": model, "stream": False, "messages": [{"role": "user", "content": "ping"}],
                                                   "keep_alive": "30m", "options": {"num_predict": 1, **({"num_ctx": num_ctx} if num_ctx else {})}}).encode(),
                                  headers={"Content-Type": "application/json"})
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(ping, timeout=timeout) as r:
                # any completed answer proves the runner is serving: num_predict=1 ends with
                # done_reason 'length', a normal answer with 'stop'; only 'load' means "not yet"
                if json.loads(r.read()).get("done_reason") in ("stop", "length"):
                    return round(time.time() - t0, 1)
        except Exception:                                     # noqa: BLE001  (connection refused while swapping)
            pass
        time.sleep(5)
    raise RuntimeError(f"{model}: not ready after {timeout} s")


class OllamaProvider:
    def __init__(self, model: str, num_ctx: int | None = None, num_predict: int = 512, timeout: int = 1200, think: bool | None = None):
        self.model, self.num_ctx, self.num_predict, self.timeout, self.think = model, num_ctx, num_predict, timeout, think

    def chat(self, system: str, messages: list[dict]) -> dict:
        payload = {"model": self.model, "stream": False, "messages": [{"role": "system", "content": system}, *messages], "tools": TOOLS,
                   **({"think": self.think} if self.think is not None else {}),   # absent = the model's native default
                   "options": {"num_predict": self.num_predict, "temperature": 0, **({"num_ctx": self.num_ctx} if self.num_ctx else {})}}
        req = urllib.request.Request("http://127.0.0.1:11434/api/chat", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            d = json.loads(r.read())
        for _ in range(20):                                      # reload race: wait, do not read empty as output
            if d.get("done_reason") != "load":
                break
            time.sleep(15)
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                d = json.loads(r.read())
        if d.get("done_reason") == "load":
            raise RuntimeError(f"{self.model}: still reloading after 300 s; no answer was produced")
        m = d["message"]
        calls = [{"id": c.get("id") or f"call_{i}", "name": c["function"]["name"],
                  "args": c["function"].get("arguments", {})}
                 for i, c in enumerate(m.get("tool_calls") or [])]
        return {"text": m.get("content") or "", "tool_calls": calls,
                "stop_reason": "length" if d.get("done_reason") == "length" else "stop",
                "secs": round(time.time() - t0, 1), "eval_count": d.get("eval_count")}


# ---------------------------------------------------------------- tools (scoped to wd)
def resolve_old(file_text: str, old: str) -> str | None:
    """Tolerant edit: the agent's oldText is a DESCRIPTION of the span; return the file's real text for it, or
    None. (1) exact (returned unchanged, the caller keeps its own uniqueness check); (2) the same lines ignoring
    indentation and trailing spaces, if the match is unique; (3) the same with empty lines trimmed at both ends
    of oldText. Never guesses: an ambiguous block returns None and the caller reports the usual error."""
    if old and old in file_text:
        return old
    tail = "\n" if old.endswith("\n") else ""                  # keep the block's own line ending
    ol = old[:-1].split("\n") if tail else old.split("\n")
    fl = file_text.split("\n")
    fls = [x.strip() for x in fl]
    for trim in (False, True):
        o = list(ol)
        if trim:
            while o and not o[0].strip():
                o = o[1:]
            while o and not o[-1].strip():
                o = o[:-1]
        want = [x.strip() for x in o]
        if not want or not any(want):
            continue
        hits = [i for i in range(0, len(fls) - len(want) + 1) if fls[i:i + len(want)] == want]
        if len(hits) == 1:
            blk = "\n".join(fl[hits[0]:hits[0] + len(want)])
            if tail and hits[0] + len(want) - 1 < len(fl) - 1:  # a line ending follows the block in the file
                blk += "\n"
            return blk
    return None


class Workspace:
    def __init__(self, wd: Path, venv: Path):
        self.wd, self.venv = wd.resolve(), venv
        self.test_hashes = {p: hashlib.sha1(p.read_bytes()).hexdigest() for p in wd.rglob("*.py") if TEST_RE.search(str(p))}

    def resolve(self, path: str) -> Path:
        p = (self.wd / path).resolve()
        if self.wd not in p.parents and p != self.wd:
            raise ValueError(f"path outside the workspace: {path}")
        return p

    def guard_tests(self, p: Path) -> None:
        if TEST_RE.search(str(p.relative_to(self.wd))):
            raise ValueError("editing test files is not allowed: the tests are the judge")

    def read(self, a: dict) -> str:
        p = self.resolve(a["path"])
        lines = p.read_text(errors="replace").splitlines()
        s, e = a.get("start") or 1, min(a.get("end") or (s0 := (a.get("start") or 1) + 119), len(lines))
        s = max(1, s)
        if e - s > 199:                                           # hard cap: 200 lines per read
            e = s + 199
        out = [f"{i:5d} {l}" for i, l in enumerate(lines, 1) if s <= i <= e]
        return "\n".join(out) or "(empty)"

    def write(self, a: dict) -> str:
        p = self.resolve(a["path"])
        self.guard_tests(p)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(a["content"])
        return f"wrote {len(a['content'].splitlines())} lines to {a['path']}"

    def edit(self, a: dict) -> str:
        p = self.resolve(a["path"])
        self.guard_tests(p)
        content = p.read_text()
        new = content
        edits = a["edits"]
        if isinstance(edits, str):
            edits = json.loads(edits)
        if a.get("oldText") is not None or a.get("newText") is not None:
            edits = [*edits, {"oldText": a.get("oldText") or "", "newText": a.get("newText") or ""}]
        if not edits:
            return "edit failed: no edits given. Pass oldText (the exact text to replace) and newText."
        for i, e in enumerate(edits):
            old = e.get("oldText") or ""
            if not old.strip():                                   # an empty anchor matches everywhere; never insert
                return (f"edit {i} failed: oldText is empty. Copy the exact text to replace from `read` "
                        f"(including indentation).")
            n = new.count(old)
            if n == 0:                                           # tolerant edit ("copy", 2026-12-04): snap to the file
                snap = resolve_old(new, old)
                if snap is not None:
                    old, n = snap, 1
            if n == 0:
                return (f"edit {i} failed: oldText not found in {a['path']}. Copy the exact text from `read` "
                        f"(including indentation). oldText started with: {e['oldText'][:80]!r}")
            if n > 1:
                return f"edit {i} failed: oldText matches {n} places in {a['path']}; include more surrounding lines to make it unique."
            new = new.replace(old, e["newText"], 1)
        p.write_text(new)
        return f"replaced {len(edits)} block(s) in {a['path']}"

    def bash(self, a: dict) -> str:
        env = {**os.environ, "PATH": f"{self.venv.parent}:{os.environ['PATH']}", "PYTHONDONTWRITEBYTECODE": "1"}
        r = arena.run(["bash", "-c", a["cmd"]], cwd=self.wd, timeout=180, env_extra=env)
        tail = lambda s: "\n".join(s.strip().splitlines()[-60:])  # noqa: E731
        return f"exit={r['exit']}\n{tail(r['out'])}\n{tail(r['err'])}".strip()

    def run(self, name: str, args: dict) -> str:
        table = {"read": self.read, "write": self.write, "edit": self.edit, "bash": self.bash}
        if name not in table:                                    # Pi: unknown tool -> error result
            return f"Tool {name} not found. Available: read, write, edit, bash"
        if not isinstance(args, dict):
            args = {}
        args = {**args}
        if "cmd" not in args and "command" in args:
            args["cmd"] = args["command"]
        try:
            return table[name](args)
        except KeyError as e:                                    # a missing argument, named for the model
            return f"error: missing argument {e} for tool {name}. See the tool's parameter list."
        except Exception as e:                                   # noqa: BLE001
            return f"error: {type(e).__name__}: {e}"


# ---------------------------------------------------------------- the loop (Pi's runLoop)
def run_episode(prov, ws: Workspace, task: str, max_turns: int = 16, log=None) -> dict:
    messages: list[dict] = [{"role": "user", "content": task}]
    transcript: list[dict] = []
    turns = 0
    for _ in range(max_turns):
        turns += 1
        r = prov.chat(SYSTEM, messages)
        msg = {"role": "assistant", "content": r["text"]}
        messages.append(msg)
        transcript.append({"turn": turns, "assistant": r["text"][:600], "tool_calls": [c["name"] for c in r["tool_calls"]],
                           "secs": r["secs"], "stop": r["stop_reason"]})
        if not r["tool_calls"]:
            break
        if r["stop_reason"] == "length":
            # Pi: a 'length' stop means every tool call may carry truncated arguments — fail them all
            results = [{"role": "tool", "content": f"Tool call '{c['name']}' was not executed: the response hit the output "
                                                   f"token limit, so its arguments may be truncated. Re-issue it with complete arguments."}
                       for c in r["tool_calls"]]
        else:
            results = []
            for c in r["tool_calls"]:
                try:
                    cargs = c["args"] if isinstance(c["args"], dict) else json.loads(c["args"] or "{}")
                except Exception:                                # noqa: BLE001
                    cargs = {}
                out = ws.run(c["name"], cargs)
                results.append({"role": "tool", "content": out})
                shown = cargs
                if c["name"] == "edit" and isinstance(cargs.get("edits"), list):
                    shown = {"edits": [{"oldText": e.get("oldText", "")[:160], "newText": e.get("newText", "")[:160]} for e in cargs["edits"]][:4]}
                elif c["name"] == "write":
                    shown = {"path": cargs.get("path"), "content": str(cargs.get("content", ""))[:160]}
                transcript[-1].setdefault("results", []).append(f"{c['name']}: {out[:200]}")
                transcript[-1].setdefault("args", []).append(shown)
        messages.extend(results)
    return {"turns": turns, "transcript": transcript, "messages": messages}


# ---------------------------------------------------------------- gym glue
def build_task(ep, path: str, hunk, wd: Path, python: str = "python", base_text: str | None = None) -> str:
    issue = ep.task_text.strip()
    lines = [f"Fix this issue in the repository.", "", "Issue:", issue if len(issue) > 80 or not re.match(
        r"(?i)^merge (pull request|branch|remote)", issue) else f"(no description was given beyond the title: {issue})", "",
        f"The code to fix is in `{path}`, around lines {hunk.old_start}-{hunk.old_start + len(hunk.old_lines) - 1}:", "",
        "```", *((base_text if base_text is not None else _base_file_text(ep, path)).splitlines()[hunk.old_start - 1:hunk.old_start - 1 + len(hunk.old_lines)]), "```", ""]
    # the failing tests ARE the specification: show their source (they are in the workspace at gold)
    shown = 0
    for tf in ep.f2p_files or []:
        tfp = wd / tf
        if tfp.exists() and shown < 120:
            src = tfp.read_text(errors="replace").splitlines()
            lines += [f"Tests that must pass (`{tf}`), current source:", "```", *src[:120], "```", ""]
            shown += len(src[:120])
    test_cmd = " ".join(ep.f2p_files or [])
    lines += [f"Run the tests with: {python} -m pytest {test_cmd} -x -q",
              "Use `edit` (exact oldText -> newText) on the source file. Never edit tests. Reply DONE when finished."]
    return "\n".join(lines)


def judge_episode(ws: Workspace, ep, path: str, venv: Path, wd: Path) -> dict:
    touched = [str(p.relative_to(ws.wd)) for p, h in ws.test_hashes.items() if hashlib.sha1(p.read_bytes()).hexdigest() != h]
    res = _pytest(venv, wd, ep.f2p_files) if venv else {"exit": -1}
    return {"f2p_pass": res["exit"] == 0 and not touched, "parse_ok": parse_ok(wd / path, path),
            "tests_exit": res["exit"], "test_files_modified": touched,
            "tail": "\n".join(((res.get("out") or "") + (res.get("err") or "")).strip().splitlines()[-4:])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemma4:31b")
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--max-turns", type=int, default=16)
    ap.add_argument("--num-ctx", type=int, default=0, help="0 = Ollama default (Ollama decides the GPU/CPU split)")
    ap.add_argument("--load-bearing", default="results/load_bearing.json")
    ap.add_argument("--only-described", action="store_true", help="episodes with a real problem statement")
    ap.add_argument("--think", dest="think", action="store_true", default=None, help="force thinking on (default: model's native)")
    ap.add_argument("--no-think", dest="think", action="store_false", help="force thinking off")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    lb = json.loads((ROOT / args.load_bearing).read_text())
    keys = [(r["repo"], int(r["pr"]), r["path"]) for r in lb["results"] if r["whole"]]
    prov = OllamaProvider(args.model, num_ctx=args.num_ctx, think=args.think)
    prov.num_ctx = args.num_ctx or None
    print(f"warming {args.model} (num_ctx={args.num_ctx or 'ollama default'}): {ollama_warm(args.model, args.num_ctx or None)} s", flush=True)
    out_path = ROOT / args.out
    done = set()
    if out_path.exists():
        done = {(json.loads(l)["repo"], json.loads(l)["pr"]) for l in out_path.read_text().splitlines() if l.strip()}
    n = 0
    with out_path.open("a") as fh:
        for repo, pr, path in keys:
            if (repo, pr) in done:
                continue
            ep = find_episode(repo, pr)
            if args.only_described and (len(ep.task_text.strip()) < 80 or re.match(r"(?i)^merge (pull request|branch|remote)", ep.task_text.strip())):
                continue
            if n >= args.limit:
                break
            n += 1
            from scripts.bench_base import prepare_workspace
            rec = json.loads((ROOT / "runs" / "overnight" / "audit" / f"{repo}_{pr}.json").read_text())
            venv = Path(rec.get("venv") or "")
            split = hunk_split(ep)
            if split is None or not venv.is_file():
                continue
            _, prefix, gold, suffix = split
            per_file = {}
            for hh in ep.hunks:
                per_file[hh.path] = per_file.get(hh.path, 0) + 1
            hunk = next(x for x in ep.hunks if x.path == path and not TEST_RE.search(x.path) and per_file[x.path] == 1)
            bl = _base_file_text(ep, path).splitlines()
            base_mid = "\n".join(bl[hunk.old_start - 1:hunk.old_start - 1 + len(hunk.old_lines)])
            wd = WORKROOT / f"agent_{repo}_{pr}"
            try:
                arena.cleanup(ROOT / "data" / "repos" / repo, wd)
            except Exception:                                      # noqa: BLE001
                pass
            t0 = time.time()
            p = prepare_workspace(ep, base_mid, wd, venv, whole=False)
            if p is None:
                continue
            ws = Workspace(wd, venv)
            task = build_task(ep, path, hunk, wd)
            run = run_episode(prov, ws, task, max_turns=args.max_turns)
            verdict = judge_episode(ws, ep, path, venv, wd)
            row = {"repo": repo, "pr": pr, "path": path, "model": args.model, "turns": run["turns"],
                   "secs": round(time.time() - t0, 1), **verdict, "transcript": run["transcript"],
                   "task_chars": len(task), "described": not re.match(r"(?i)^merge (pull request|branch|remote)", ep.task_text.strip())}
            json.dump(row, fh)
            fh.write("\n")
            fh.flush()
            print(f"{repo}#{pr}: {'PASS' if verdict['f2p_pass'] else 'fail'} turns={run['turns']} parse={verdict['parse_ok']} "
                  f"exit={verdict['tests_exit']} {row['secs']}s", flush=True)
            try:
                arena.cleanup(ROOT / "data" / "repos" / repo, wd)
            except Exception:                                      # noqa: BLE001
                pass
    print("GYM_AGENT_DONE", flush=True)


if __name__ == "__main__":
    main()
