#!/usr/bin/env python
"""Corpus mode of the gym: run the Pi durable harness over VERIFIED corpus episodes.

An episode is eligible when its verifier receipt says pass (gold green at merge, red at base under
the load-bearing rules). For each episode we rebuild exactly the verifier's environment: the base
worktree from the bare cache (read-tree + checkout-index, no clone), the cached era venv re-pointed
with build_env, then the harness works in that worktree and the judge is the verifier's own
pytest call on the fail-to-pass nodes/files. One fresh Pi session per episode.

    uv run python scripts/gym_corpus_run.py --model glm-5.3-flash --base-url ... --limit 50 \
        --slice 0/4 --rps 1 --out results/corpus_traj_w0.jsonl --usage-file runs/api_usage_c0.json
Slices are over REPOS (a repo's era venv is shared, so one worker per repo at a time).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.miner import TEST_RE  # noqa: E402
from src.episodes import load_mined  # noqa: E402
from src.audit import era_venv  # noqa: E402
from scripts.bench_one import parse_ok  # noqa: E402
from scripts.gym_agent import SYSTEM, build_task  # noqa: E402
from scripts.gym_pi_run import run_pi, test_hashes, file_sha, SESSIONS, PI_DIR  # noqa: E402
from scripts.fetch_base_files import owner_map  # noqa: E402
from scripts.verify_functional_labels import (WORK, PRETEND, build_env, pip, pytest_nodes,  # noqa: E402
                                               pytest_files)

RECEIPTS = ROOT / "runs" / "func" / "verify"
CORPUS = ROOT / "data" / "nib_sft" / "episodes.jsonl"


def checkout_base(cache: Path, sha: str, wd: Path) -> str | None:
    """Transient worktree of the base tree (same recipe as the verifier; no .git in the tree)."""
    shutil.rmtree(wd, ignore_errors=True)
    wd.mkdir(parents=True, exist_ok=True)        # rmtree/mkdir raced with the verifier's work dir (2026-12-04)
    idx = wd / ".gitindex"
    genv = {**os.environ, "GIT_INDEX_FILE": str(idx)}
    for cmd in (["read-tree", sha], ["checkout-index", "-a", "-f"]):
        r = subprocess.run(["git", "--git-dir", str(cache), "--work-tree", str(wd), *cmd],
                           env=genv, capture_output=True, timeout=600)
        if r.returncode != 0:
            idx.unlink(missing_ok=True)
            return r.stderr.decode()[-200:]
    idx.unlink(missing_ok=True)
    # The work tree sits INSIDE the Chintak repo. With no .git of its own, any `git stash` / `git reset`
    # an AGENT runs in cwd walks up and rewrites the MAIN repo (2026-12-04: 13 exam ledger rows were
    # written to an orphaned inode this way, and uncommitted work was one command away from being wiped).
    # Own repo per episode: agent git commands stay inside the work tree, and `git diff` works for it.
    g = ["git", "-c", "user.name=chintak", "-c", "user.email=chintak@local", "-c", "commit.gpgsign=false",
         "-C", str(wd)]
    subprocess.run(g + ["init", "-q"], capture_output=True, timeout=60)
    subprocess.run(g + ["add", "-A"], capture_output=True, timeout=600)
    subprocess.run(g + ["commit", "-q", "-m", "base", "--no-verify"], capture_output=True, timeout=600)
    return None


def eligible() -> list[dict]:
    out = []
    for f in sorted(RECEIPTS.glob("*.json")):
        try:
            d = json.loads(f.read_text())
        except Exception:                                        # noqa: BLE001
            continue
        if d.get("g1v_status") == "pass" and d.get("venv") and d.get("era"):
            out.append(d)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--only-described", action="store_true")
    ap.add_argument("--slice", default="0/1")
    ap.add_argument("--rps", type=float, default=1.0)
    ap.add_argument("--timeout-ms", type=int, default=900_000)
    ap.add_argument("--context-window", type=int, default=32768)
    ap.add_argument("--usage-file", default="runs/api_usage_corpus.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only-list", default=None, help="jsonl of {repo, pr}: run ONLY these episodes (held-out exam)")
    args = ap.parse_args()
    si, sn = (int(x) for x in args.slice.split("/"))
    usage_file = ROOT / args.usage_file
    usage_tot = json.loads(usage_file.read_text()) if usage_file.exists() else {"input": 0, "output": 0, "reasoning": 0, "cacheRead": 0, "requests": 0, "episodes": 0}

    eps = {}
    for e in load_mined(str(CORPUS)):
        eps[(e.repo, int(getattr(e, "pr_number", getattr(e, "pr", 0))))] = e
    owners = owner_map(ROOT / "data" / "gh_cache")
    recs = eligible()
    by_repo: dict[str, list[dict]] = {}
    for r in recs:
        by_repo.setdefault(r["repo"], []).append(r)
    my_repos = sorted(by_repo)[si::sn]
    out_path = ROOT / args.out
    done = {(json.loads(l)["repo"], json.loads(l)["pr"]) for l in out_path.read_text().splitlines() if l.strip()} if out_path.exists() else set()
    only = {(json.loads(l)["repo"], int(json.loads(l)["pr"])) for l in (ROOT / args.only_list).read_text().splitlines() if l.strip()} if args.only_list else None
    n = 0
    print(f"eligible receipts {len(recs)} | repos {len(by_repo)} | mine {len(my_repos)}" + (f" | only-list {len(only)}" if only else ""), flush=True)
    with out_path.open("a") as fh:
        for repo in my_repos:
            if only is not None and not any(r == repo for r, _ in only):
                continue
            ow = owners.get(repo, set())
            if len(ow) != 1:
                continue
            owner = next(iter(ow))
            cache = ROOT / "runs" / "func" / "cache" / f"{owner}__{repo}.git"
            if not cache.is_dir():
                continue
            for rec in sorted(by_repo[repo], key=lambda r: r["pr"]):
                if n >= args.limit:
                    break
                pr = int(rec["pr"])
                if (repo, pr) in done or (only is not None and (repo, pr) not in only):
                    continue
                ep = eps.get((repo, pr))
                if ep is None:
                    continue
                if args.only_described and (len(ep.task_text.strip()) < 80 or re.match(r"(?i)^merge (pull request|branch|remote)", ep.task_text.strip())):
                    continue
                try:                                          # skip-not-crash: one episode's OSError must not kill a worker
                    per_file: dict[str, int] = {}
                    for hh in ep.hunks:
                        per_file[hh.path] = per_file.get(hh.path, 0) + 1
                    cand = [x for x in ep.hunks if not TEST_RE.search(x.path)]
                    if not cand:
                        continue
                    hunk = next((x for x in cand if per_file[x.path] == 1), cand[0])
                    path = hunk.path
                    venv = Path(rec["venv"])
                    if not venv.is_file():
                        continue
                    wd = WORK.with_name("work_traj") / f"{repo}__{pr}"     # never the verifier's tree
                    t0 = time.time()
                    PRETEND.clear()
                    PRETEND.update({"SETUPTOOLS_SCM_PRETEND_VERSION": rec["sha_base"][:7], "POETRY_DYNAMIC_VERSIONING_BYPASS": rec["sha_base"][:7]})
                    err = checkout_base(cache, rec["sha_base"], wd)
                    if err or not (wd / path).exists():
                        print(f"{repo}#{pr}: skip checkout {err or 'no file'}", flush=True)
                        shutil.rmtree(wd, ignore_errors=True)
                        continue
                    # the PR's tests ARE the specification: put the merge-commit versions of every test
                    # file the PR touched into the base worktree (they are absent at base otherwise)
                    for tp in sorted({x.path for x in ep.hunks if TEST_RE.search(x.path)} | set(ep.f2p_files or [])):
                        r = subprocess.run(["git", "--git-dir", str(cache), "show", f"{rec['sha_merge']}:{tp}"],
                                           capture_output=True, timeout=120)
                        if r.returncode == 0:
                            (wd / tp).parent.mkdir(parents=True, exist_ok=True)
                            (wd / tp).write_bytes(r.stdout)
                    log: list[str] = []
                    mode = build_env(venv, rec["era"], wd, log, cutoff=rec.get("cutoff") or "")
                    if not mode and log and "Failed to build" in log[-1]:
                        time.sleep(20)                                # uv cache-lock contention with the verifier
                        log = []
                        mode = build_env(venv, rec["era"], wd, log, cutoff=rec.get("cutoff") or "")
                    if not mode:
                        print(f"{repo}#{pr}: skip install {log[-1:] if log else ''}", flush=True)
                        shutil.rmtree(wd, ignore_errors=True)
                        continue
                    tr = wd / "tests" / "requirements.txt"
                    if tr.exists():
                        pip(venv, "-r", str(tr), cwd=wd, timeout=300, cutoff=rec.get("cutoff") or "")
                    nodes = ep.f2p_nodes or []
                    files = ep.f2p_files or []
                    red = pytest_nodes(venv, wd, nodes) if nodes else pytest_files(venv, wd, files)
                    if red["exit"] == 0:
                        print(f"{repo}#{pr}: skip base_green", flush=True)
                        shutil.rmtree(wd, ignore_errors=True)
                        continue
                    n += 1
                    before = test_hashes(wd)
                    task = build_task(ep, path, hunk, wd, python=str(venv), base_text=(wd / path).read_text(errors="replace"))
                    sid = f"{repo}_{pr}_{args.model.replace(':', '_')}"
                    sess_dir = SESSIONS / sid
                    sess_dir.mkdir(parents=True, exist_ok=True)
                    job = {"sessionDir": str(sess_dir), "sessionId": sid, "cwd": str(wd), "model": args.model,
                           "baseUrl": args.base_url, "systemPrompt": SYSTEM, "task": task,
                           "timeoutMs": args.timeout_ms, "contextWindow": args.context_window, "rps": args.rps}
                    result, events = run_pi(job, venv.parent, timeout=args.timeout_ms // 1000 + 120)
                    usage = {"input": 0, "output": 0, "reasoning": 0, "cacheRead": 0, "requests": 0}
                    for e in events:
                        if e.get("kind") == "usage":
                            usage["requests"] += 1
                            for k in ("input", "output", "reasoning", "cacheRead"):
                                usage[k] += int(e.get(k) or 0)
                    for k in usage:
                        usage_tot[k] += usage[k]
                    usage_tot["episodes"] += 1
                    usage_file.write_text(json.dumps(usage_tot))
                    touched = [str(p.relative_to(wd)) for p, h in before.items() if file_sha(p) != h]
                    # doctrine (verifier): F2P FILES decide green; NODE ids only prove red-at-base
                    res = pytest_files(venv, wd, files)
                    row = {"repo": repo, "pr": pr, "path": path, "model": args.model, "harness": "pi-durable 0.99.2", "mode": "corpus",
                           "f2p_pass": res["exit"] == 0 and not touched, "parse_ok": parse_ok(wd / path, path),
                           "tests_exit": res["exit"], "test_files_modified": touched, "turns": result.get("turns"),
                           "tool_calls": result.get("toolCalls"), "pi_ok": result.get("ok"), "pi_error": result.get("error"),
                           "secs": round(time.time() - t0, 1), "pi_secs": result.get("secs"), "usage": usage, "era": rec["era"],
                           "events": [{k: v for k, v in e.items() if k != "text"} | ({"text": e["text"][:600]} if "text" in e else {}) for e in events],
                           "tail": "\n".join(((res.get("out") or "") + (res.get("err") or "")).strip().splitlines()[-4:])}
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                    print(f"{repo}#{pr}: {'PASS' if row['f2p_pass'] else 'fail'} turns={row['turns']} tools={row['tool_calls']} parse={row['parse_ok']} exit={row['tests_exit']} pi_ok={row['pi_ok']} {row['secs']}s | api in={usage['input']} out={usage['output']} | TOTAL eps={usage_tot['episodes']} in={usage_tot['input']} out={usage_tot['output']}", flush=True)
                    shutil.rmtree(wd, ignore_errors=True)
                except Exception as e:                           # noqa: BLE001
                    print(f"{repo}#{pr}: skip runner-error {type(e).__name__}: {str(e)[-160:]}", flush=True)
                    shutil.rmtree(wd, ignore_errors=True)
                    continue
            if n >= args.limit:
                break
    print("CORPUS_DONE", flush=True)


if __name__ == "__main__":
    main()
