"""Verify FUNCTIONAL labels for episodes from ANY repo, without clones.

Why (2026-12-03): trustworthy fail-to-pass labels exist for 160 of 17,934
episodes. Under token CE that never mattered; under "does the edit pass the
tests" the environments ARE the data. The arena audit needed a full clone
under data/repos; 581 repos are not on disk and must not be cloned whole
(storage law). This verifier keeps a per-repo BARE OBJECT CACHE and fetches
only the two commits an episode needs, by sha, depth 1 — no history.

Protocol per episode (serial within a repo; repos in parallel — the shared
per-repo venv + `pip install -e <worktree>` races under same-repo parallelism):
  owner   from the miner's gh_cache owner map
  fetch   sha_base and sha_merge into runs/func/cache/<owner>__<repo>.git
  diff    gold_diff = git diff sha_base sha_merge (materialised here)
  tree    git archive sha_base | tar -x  -> transient worktree
  era     python_requires -> era python -> era venv (uv, per repo+era, cached)
  install uv pip install -e worktree (+ tests/requirements.txt), era ladder
  F2P     FILE level (the judge's protocol): red at base (any non-zero exit,
          including "file not found" for newly added tests), green at gold.
  P2P     recorded, never excluding (286 of 465 arena exclusions were P2P
          noise; F2P is the reward, P2P is a filter to apply later).

Receipt per episode: runs/func/verify/<repo>_<pr>.json (atomic, resumable).
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import arena                                   # noqa: E402
from src.audit import era_venv, era_from_spec, ERA_PYTEST  # noqa: E402
from src.probe import python_requires                   # noqa: E402
from scripts.fetch_base_files import owner_map          # noqa: E402

CACHE = ROOT / "runs" / "func" / "cache"
WORK = ROOT / "runs" / "func" / "work"
OUT = ROOT / "runs" / "func" / "verify"
ALLOW_HEAVY = False
MIN_FREE_GB = 80.0
# Bump when the protocol or environment building changes: receipts written
# by an older verifier are re-run (a pass stays a pass; an exclusion does
# not — the pilot's 15 "gold fails" predate the git-apply fix).
VERSION = 6

# Era tooling. The arena only ever needed click/pytest (no dependencies);
# the corpus at large needs build-time imports, dev requirements and test
# plugins. setuptools is pinned BELOW 61 on old eras: auto-discovery
# (PEP 621) rejects old flat layouts with "package discovery" errors
# (integration#2416, 10:40). Plugins are pinned to versions that accept
# the era's pytest so uv never upgrades the pytest pin.
ERA_TOOLS = {
    "3.8": ["setuptools==57.5.0", "wheel", "pytest-mock==3.6.1", "pytest-asyncio==0.16.0",
            "hypothesis==4.59.3", "freezegun==1.2.2", "six", "mock", "pytest-cov==3.0.0",
            "pytest-xdist==2.5.0", "pytest-rerunfailures==10.2"],
    "3.9": ["setuptools==62.6.0", "wheel", "pytest-mock==3.11.1", "pytest-asyncio==0.21.1",
            "hypothesis==6.82.6", "freezegun==1.4.0", "six", "mock", "pytest-cov==4.1.0",
            "pytest-xdist==3.3.1", "pytest-rerunfailures==11.1.2"],
    "3.10": ["setuptools==68.2.2", "wheel", "pytest-mock==3.12.0", "pytest-asyncio==0.21.1",
             "hypothesis==6.98.9", "freezegun==1.4.0", "six", "mock", "pytest-cov==4.1.0",
             "pytest-xdist==3.3.1", "pytest-rerunfailures==11.1.2"],
    "3.11": ["setuptools==69.5.1", "wheel", "pytest-mock==3.14.0", "pytest-asyncio==0.21.1",
             "hypothesis==6.100.1", "freezegun==1.4.0", "six", "mock", "pytest-cov==5.0.0",
             "pytest-xdist==3.5.0", "pytest-rerunfailures==12.0.0"],
}
# pytest-cov: 35 of the first 49 "gold fails" were `unrecognized arguments:
# --cov=...` from the repo's own setup.cfg addopts (httpx, poetry, 10:50).
# pytest-rerunfailures: urllib3's suite imports it in conftest.
BUILD_HELPERS = ["setuptools", "wheel", "Cython", "numpy", "pkg_resources"]
OLD_PYTEST = {"3.8": ["pytest==4.6.11", "pytest-timeout==1.3.4", "pytest-cov==2.12.1"],
              "3.9": ["pytest==4.6.11", "pytest-timeout==1.3.4", "pytest-cov==2.12.1"]}
# Multi-gigabyte dependency trees (torch alone is ~2 GB per venv, and the
# GPU is not theirs to test on). vllm#1059 and litgpt#843 were both still
# installing at 10:42 under the first pilot. Policy: skip, counted, unless
# --allow-heavy. jax is NOT heavy (CPU jaxlib ~100 MB).
HEAVY = ("torch", "tensorflow", "tensorboard", "cupy", "mxnet", "paddlepaddle")


def is_heavy(wd: Path) -> str | None:
    texts = []
    for n in ("setup.py", "setup.cfg", "pyproject.toml", "requirements.txt",
              "requirements-dev.txt", "requirements_dev.txt", "test-requirements.txt"):
        p = wd / n
        if p.exists() and p.stat().st_size < 200_000:
            texts.append(p.read_text(errors="ignore").lower())
    blob = "\n".join(texts)
    for h in HEAVY:
        if h in blob:
            return h
    return None


def sh(cmd: list[str], cwd: Path | None = None, timeout: int = 600,
       stdin: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd, input=stdin, capture_output=True,
                          text=True, timeout=timeout)


def dir_bytes(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0


def ensure_cache(owner: str, repo: str) -> Path:
    cache = CACHE / f"{owner}__{repo}.git"
    if not (cache / "HEAD").exists():
        cache.mkdir(parents=True, exist_ok=True)
        sh(["git", "init", "--bare", "--quiet", str(cache)])
        sh(["git", "--git-dir", str(cache), "remote", "add", "origin",
            f"https://github.com/{owner}/{repo}.git"])
    return cache


def fetch_sha(cache: Path, sha: str) -> dict:
    t0 = time.time()
    before = dir_bytes(cache)
    p = sh(["git", "--git-dir", str(cache), "fetch", "--depth", "1", "--quiet",
            "origin", sha], timeout=900)
    return {"exit": p.returncode, "err": p.stderr[-400:], "secs": round(time.time() - t0, 1),
            "bytes": dir_bytes(cache) - before}


def pip(venv: Path, *args: str, cwd: Path, timeout: int = 600, cutoff: str = "") -> dict:
    # --exclude-newer <merge date>: resolve only distributions that existed
    # when the PR merged. Dependency drift (graphene#1036 got a graphql-core
    # that no longer exports INVALID, 10:45) is an environment fault, not a
    # label defect; the episode's merged_at is the era's own timestamp.
    cmd = ["uv", "pip", "install", "--python", str(venv)]
    if cutoff and "--exclude-newer" not in args:
        cmd += ["--exclude-newer", cutoff]
    return arena.run([*cmd, *args], cwd=cwd, timeout=timeout)


def ensure_tools(venv: Path, era: str) -> None:
    """Era tooling once per venv (setuptools pin, test plugins)."""
    marker = venv.parent.parent / f".tools_{era}"
    if marker.exists():
        return
    for tool in ERA_TOOLS[era]:
        pip(venv, tool, cwd=venv.parent.parent, timeout=300)   # best effort, one by one
    marker.touch()


def req_files(wd: Path) -> list[Path]:
    """Root/tests requirement files, dev/test first, docs/bench skipped."""
    seen: list[Path] = []
    for d in (wd, wd / "tests"):
        for pat in ("requirements*.txt", "*requirements*.txt", "requirements*.pip",
                    "test-requirements*.txt", "dev-requirements*.txt"):
            for p in d.glob(pat):
                n = p.name.lower()
                if any(b in n for b in ("doc", "bench", "example")):
                    continue
                if p not in seen:
                    seen.append(p)
    seen.sort(key=lambda p: (0 if any(k in p.name.lower() for k in ("test", "dev")) else 1, len(p.name)))
    return seen


def build_env(venv: Path, era: str, wd: Path, log: list[str], cutoff: str = "") -> str:
    """Returns the install mode ('' = failed). 'noneditable' means the
    package was COPIED into site-packages (setuptools <64 has no PEP 660
    build_editable): the caller must re-install after applying the diff or
    the gold tests would run against the base copy (false failures)."""
    ensure_tools(venv, era)
    for r in req_files(wd):
        pip(venv, "-r", str(r), cwd=wd, timeout=600, cutoff=cutoff)   # best effort
    inst = pip(venv, "-e", str(wd), cwd=wd, cutoff=cutoff)
    if inst["exit"] == 0:
        return "editable"
    log.append(f"-e: {(inst['err'] or inst['out']).strip()[-200:]}")
    # build isolation lacks build-time imports (numpy, pkg_resources, Cython)
    pip(venv, *BUILD_HELPERS, cwd=wd, timeout=600, cutoff=cutoff)
    inst = pip(venv, "-e", str(wd), "--no-build-isolation", cwd=wd, cutoff=cutoff)
    if inst["exit"] == 0:
        log.append("installed with --no-build-isolation")
        return "no-build-isolation"
    log.append(f"-e nbi: {(inst['err'] or inst['out']).strip()[-200:]}")
    if "build_editable" in (inst["err"] or "") + (inst["out"] or ""):
        inst = pip(venv, str(wd), "--no-build-isolation", cwd=wd, cutoff=cutoff)
        if inst["exit"] == 0:
            log.append("installed NON-EDITABLE (legacy setuptools): re-install after apply")
            return "noneditable"
        log.append(f"noneditable: {(inst['err'] or inst['out']).strip()[-200:]}")
    for extra in ("test", "dev", "testing", "tests"):
        r = pip(venv, "-e", f"{wd}[{extra}]", cwd=wd, cutoff=cutoff)
        if r["exit"] == 0:
            log.append(f"installed via extras[{extra}]")
            return "editable"
    return ""


def plugin_names_for(venv: Path, module: str) -> list[str]:
    """pytest11 entry points whose module is `module` (the plugin's registered
    NAME differs from its module: pytest_memray registers as 'memray')."""
    code = ("import importlib.metadata as m; eps = m.entry_points(); "
            "eps = eps.get('pytest11', []) if isinstance(eps, dict) else eps.select(group='pytest11'); "
            "print(' '.join(ep.name for ep in eps if ep.value.split(':')[0].split('.')[0] == %r))" % module)
    try:
        r = sh([str(venv), "-c", code], timeout=60)
        return r.stdout.split()
    except Exception:                                  # noqa: BLE001
        return []


def pytest_files(venv: Path, wd: Path, files: list[str], extra: tuple = ()) -> dict:
    cmd = [str(venv), "-m", "pytest", "-x", "-q", "--timeout=60",
           "-p", "no:cacheprovider", *extra, *files]
    return arena.run(cmd, cwd=wd, timeout=300)


def pytest_nodes(venv: Path, wd: Path, nodes: list[str], extra: tuple = ()) -> dict:
    cmd = [str(venv), "-m", "pytest", "-q", "--timeout=60",
           "-p", "no:cacheprovider", *extra, *nodes]
    return arena.run(cmd, cwd=wd, timeout=300)


def missing_module(res: dict) -> str | None:
    import re
    m = re.search(r"No module named '([A-Za-z0-9_\.]+)'", (res.get("out") or "") + (res.get("err") or ""))
    return m.group(1).split(".")[0] if m else None


def fail_kind(res: dict) -> str:
    o = (res.get("out") or "") + (res.get("err") or "")
    if "error during collection" in o or "errors during collection" in o:
        return "collection"
    mm = missing_module(res)
    if mm:
        return f"missing_module:{mm}"
    if "Timeout" in o or "timed out" in o:
        return "timeout"
    if "failed" in o:
        return "assertions"
    return "other"


def pr_of(ep: dict) -> int:
    return int(ep.get("pr") or ep.get("pr_number"))


def verify_episode(owner: str, ep: dict, force: bool = False) -> dict:
    repo, pr = ep["repo"], pr_of(ep)
    dst = OUT / f"{repo}_{pr}.json"
    if dst.exists() and not force:
        prev = json.loads(dst.read_text())
        if prev.get("verifier") == VERSION or prev.get("g1v_status") == "pass":
            return prev
    out = {"repo": repo, "pr": pr, "sha_base": ep["sha_base"], "sha_merge": ep.get("sha_merge"),
           "f2p_files": ep.get("f2p_files"), "verifier": VERSION, "started": time.time()}
    t = {}
    verdict: tuple[str, object] | None = None
    wd = WORK / f"{repo}__{pr}"
    try:
        cache = ensure_cache(owner, repo)
        f1 = fetch_sha(cache, ep["sha_base"])
        f2 = fetch_sha(cache, ep["sha_merge"]) if ep.get("sha_merge") else {"exit": 0, "err": "", "secs": 0, "bytes": 0}
        t["fetch"] = f1["secs"] + f2.get("secs", 0)
        out["fetch_bytes"] = f1["bytes"] + f2.get("bytes", 0)
        if f1["exit"] != 0 or f2["exit"] != 0:
            verdict = ("fetch", (f1["err"] or f2.get("err", ""))[-300:])
            raise StopIteration
        d = sh(["git", "--git-dir", str(cache), "diff", ep["sha_base"], ep["sha_merge"]])
        gold_diff = d.stdout
        if d.returncode != 0 or not gold_diff.strip():
            verdict = ("empty_diff", d.stderr[-200:])
            raise StopIteration
        out["gold_diff_chars"] = len(gold_diff)
        # transient worktree from the base tree (no clone, no index games)
        shutil.rmtree(wd, ignore_errors=True)
        wd.mkdir(parents=True)
        arc = subprocess.run(["git", "--git-dir", str(cache), "archive", ep["sha_base"]],
                             capture_output=True, timeout=600)
        if arc.returncode != 0:
            verdict = ("archive", arc.stderr.decode()[-200:])
            raise StopIteration
        subprocess.run(["tar", "-x", "-C", str(wd)], input=arc.stdout, check=True, timeout=600)
        out["tree_bytes"] = dir_bytes(wd)
        if not ALLOW_HEAVY:
            hv = is_heavy(wd)
            if hv:
                verdict = ("heavy_deps", hv)
                raise StopIteration
        free_gb = shutil.disk_usage(wd).free / 2**30
        out["free_gb"] = round(free_gb, 1)
        if free_gb < MIN_FREE_GB:
            raise RuntimeError(f"disk low: {free_gb:.0f} GB free < {MIN_FREE_GB}")
        spec = python_requires(wd)
        out["spec"] = spec
        # Resolve as of the MERGE date: the PR's own CI ran with packages
        # available then. The base commit can predate the dev era by months
        # (starlette#1908: trio 0.22 landed 2 days after base; anyio needed it).
        cutoff = (ep.get("merged_at") or "")[:10]
        if not cutoff:
            cd = sh(["git", "--git-dir", str(cache), "log", "-1", "--format=%cs",
                     ep["sha_merge"] or ep["sha_base"]]).stdout.strip()
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", cd):
                cutoff = cd
        out["cutoff"] = cutoff
        candidates = []
        for era in [era_from_spec(spec), "3.8", "3.9", "3.10", "3.11"]:
            if era not in candidates:
                candidates.append(era)
        installed = None
        for era in candidates:
            t0 = time.time()
            try:
                venv = era_venv(repo, era)
                gen = venv.parent.parent / f".gen_{VERSION}"
                if not gen.exists():
                    # Environments built by an older verifier are polluted by
                    # design (starlette_3.8 held anyio 4.0.0 from the cutoff-
                    # less first pilot; uv never downgrades what is installed).
                    # A builder change rebuilds every venv once.
                    from src import audit as _audit
                    _audit._venv_cache.pop(f"{repo}_{era}", None)
                    shutil.rmtree(venv.parent.parent, ignore_errors=True)
                    venv = era_venv(repo, era)
                    gen.touch()
                    out["venv_rebuilt"] = True
            except Exception as e:                      # venv build failed for this era
                out.setdefault("venv_fail", []).append(f"{era}:{type(e).__name__}")
                continue
            log: list[str] = []
            mode = build_env(venv, era, wd, log, cutoff=cutoff)
            if mode:
                installed = (era, venv, mode)
                t["install"] = round(time.time() - t0, 1)
                if log:
                    out["install_log"] = log
                break
            out.setdefault("install_fail", []).append(f"{era}: {log[-1] if log else '?'}")
        if installed is None:
            verdict = ("install", (out.get("install_fail") or out.get("venv_fail") or ["?"])[-1:])
            raise StopIteration
        era, venv, mode = installed
        out["era"], out["venv"], out["install_mode"] = era, str(venv), mode
        tr = wd / "tests" / "requirements.txt"
        if tr.exists():
            pip(venv, "-r", str(tr), cwd=wd, timeout=300, cutoff=cutoff)
        # the repo's own requirements may have moved pytest; the era pin stays
        for tool in ERA_PYTEST[era]:
            pip(venv, tool, cwd=wd, timeout=300)
        files = ep.get("f2p_files") or []
        nodes = ep.get("f2p_nodes") or []
        if not files:
            verdict = ("no_f2p", None)
            raise StopIteration
        t0 = time.time()
        # RED at base on the NODE ids: a PR that adds tests to an existing
        # file leaves the old file green at base (rich#3180, 10:36) — the
        # new tests are simply absent (exit 4 "not found"), which is red.
        base = pytest_nodes(venv, wd, nodes) if nodes else pytest_files(venv, wd, files)
        out["base_exit"] = base["exit"]
        base_files_exit = pytest_files(venv, wd, files)["exit"]
        out["base_files_exit"] = base_files_exit
        if base["exit"] == 0 and base_files_exit != 0:
            base = {"exit": base_files_exit}       # file red, nodes green: still red
        if base["exit"] == 0:
            verdict = ("no_f2p", None)                  # already green at base
            raise StopIteration
        # vacuous guard: if the nodes were absent at base, the diff must be
        # what adds them — otherwise the ids are bogus and "red" is fake
        if base["exit"] == 4 and not any(f in gold_diff for f in files):
            verdict = ("nodes_not_in_diff", None)
            raise StopIteration
        applied = arena.apply_diff(wd, gold_diff)
        if applied["exit"] != 0:
            verdict = ("gold_apply", applied["err"][-300:])
            raise StopIteration
        if mode == "noneditable":
            # the installed copy is the BASE code; rebuild it from the gold tree
            ri = pip(venv, str(wd), "--no-build-isolation", cwd=wd, cutoff=cutoff)
            if ri["exit"] != 0:
                verdict = ("gold_reinstall", (ri["err"] or ri["out"])[-300:])
                raise StopIteration
        # GREEN at gold: the whole FILE (robust to mined node names), or —
        # when the mined nodes are real and pass at gold — the nodes alone
        # (SWE-bench protocol). An unrelated flaky test in the file must not
        # veto the PR's own tests (anyio#597: 140 passed, 1 failed, 10:50).
        out.setdefault("auto_installed", [])
        extra: tuple = ()
        gold = {"exit": -1, "out": "", "err": "not run"}
        gold_nodes = {"exit": None, "out": ""}
        protocol = "files"
        for _attempt in range(6):
            gold = pytest_files(venv, wd, files, extra)
            gold_nodes = pytest_nodes(venv, wd, nodes, extra) if nodes else {"exit": None, "out": ""}
            if gold["exit"] == 0:
                break
            if nodes and gold_nodes["exit"] == 0 and "passed" in (gold_nodes["out"] or ""):
                protocol = "nodes"
                break
            o = (gold["out"] or "") + (gold["err"] or "")
            if "unrecognized arguments" in o and "-o" not in extra:
                extra = (*extra, "-o", "addopts=")  # repo addopts want plugins we lack
                out["gold_retry"] = "addopts-reset"
                continue
            mm = missing_module(gold)
            if mm and not (wd / mm).exists() and not (wd / (mm.replace("_", "-"))).exists():
                r = pip(venv, mm, cwd=wd, timeout=300, cutoff=cutoff)
                out["auto_installed"].append(f"{mm}{'' if r['exit'] == 0 else ' (FAILED)'}")
                if r["exit"] != 0:
                    break
                continue
            # a PLUGIN the repo's requirements pulled in cannot load under
            # the era pytest (urllib3: pytest_memray imports CallInfo) —
            # disable that plugin, never the repo's own conftest
            m3 = re.search(r"site-packages/([A-Za-z0-9_]+)/[^\n]*\.py\", line \d+, in <module>", o)
            names = plugin_names_for(venv, m3.group(1)) if m3 else []
            names = [n for n in names if f"no:{n}" not in extra]
            if names:
                for n in names:
                    extra = (*extra, "-p", f"no:{n}")
                out.setdefault("plugins_disabled", []).extend(names)
                continue
            m2 = re.search(r"cannot import name '(\w+)' from 'pytest", o)
            if m2 and era in OLD_PYTEST and "old_pytest" not in out:
                pip(venv, *OLD_PYTEST[era], cwd=wd, timeout=300)   # pre-6 pytest API in conftest
                out["old_pytest"] = m2.group(1)
                continue
            break
        out["gold_exit"] = gold["exit"]
        out["gold_nodes_exit"] = gold_nodes["exit"]
        out["gold_protocol"] = protocol
        t["tests"] = round(time.time() - t0, 1)
        if protocol == "files" and gold["exit"] != 0:
            lines = ((gold["out"] or "") + (gold["err"] or "")).strip().splitlines()
            key = [l for l in lines if ("Error" in l or "error" in l or "No module" in l
                                        or l.startswith(("FAILED", "ERROR", "E ")))][-8:]
            tail = key + lines[-4:]
            out["gold_fail_kind"] = fail_kind(gold)
            verdict = ("gold_fails_f2p", tail)
            raise StopIteration
        # informational only: P2P at gold (never excludes here)
        p2p = ep.get("p2p_files") or []
        out["p2p_exit"] = pytest_files(venv, wd, p2p[:3])["exit"] if p2p else None
        out["g1v_status"] = "pass"
        verdict = ("pass", None)
    except StopIteration:
        pass
    except subprocess.TimeoutExpired as e:
        verdict = ("timeout", f"{type(e).__name__}")
    except RuntimeError:
        raise                                            # disk low: stop the run
    except Exception as e:                              # noqa: BLE001
        verdict = ("exception", f"{type(e).__name__}: {str(e)[:200]}")
    finally:
        shutil.rmtree(wd, ignore_errors=True)
    if verdict and verdict[0] != "pass":
        reason, ev = verdict
        out.update(g1v_status="excluded", reason=reason)
        if ev:
            out["err" if isinstance(ev, str) else "evidence"] = ev
    out["timings"] = t
    out["seconds"] = round(time.time() - out.pop("started"), 1)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, default=str))
    tmp.replace(dst)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default="data/nib_sft/episodes.jsonl")
    ap.add_argument("--sample", type=int, default=0, help="random N episodes (seed 0)")
    ap.add_argument("--one-per-repo", action="store_true",
                    help="with --sample: spread across distinct repos (breadth pilot)")
    ap.add_argument("--repos", default="", help="comma list to restrict")
    ap.add_argument("--prs", default="", help="comma list repo:pr to restrict (debug)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4, help="parallel REPOS (never episodes)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--allow-heavy", action="store_true",
                    help="do not skip repos whose deps include torch/tensorflow")
    ap.add_argument("--min-free-gb", type=float, default=80.0,
                    help="abort the run when free disk drops below this")
    args = ap.parse_args()
    global ALLOW_HEAVY, MIN_FREE_GB
    ALLOW_HEAVY, MIN_FREE_GB = args.allow_heavy, args.min_free_gb

    eps = []
    files = sorted(glob.glob(str(ROOT / args.episodes))) if any(c in args.episodes for c in "*?[") \
        else [str(ROOT / args.episodes)]
    for f in files:
        eps += [json.loads(l) for l in open(f) if l.strip()]
    owners = owner_map(ROOT / "data" / "gh_cache")
    if args.repos:
        keep = set(args.repos.split(","))
        eps = [e for e in eps if e["repo"] in keep]
    if args.prs:
        keep = {tuple(x.split(":")) for x in args.prs.split(",")}
        eps = [e for e in eps if (e["repo"], str(e.get("pr") or e.get("pr_number"))) in keep]
    if args.sample:
        rng = random.Random(0)
        if args.one_per_repo:
            by_repo = defaultdict(list)
            for e in eps:
                by_repo[e["repo"]].append(e)
            repos = sorted(by_repo)
            rng.shuffle(repos)
            eps = [by_repo[r][0] for r in repos[:args.sample]]
        else:
            eps = rng.sample(eps, min(args.sample, len(eps)))
    if args.limit:
        eps = eps[:args.limit]
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"episodes: {len(eps)} across {len({e['repo'] for e in eps})} repos", flush=True)

    by_repo = defaultdict(list)
    no_owner = []
    for e in eps:
        ow = owners.get(e["repo"], set())
        if len(ow) != 1:
            rec = {"repo": e["repo"], "pr": pr_of(e), "g1v_status": "excluded",
                   "reason": "owner_ambiguous" if len(ow) > 1 else "no_owner",
                   "owners": sorted(ow), "seconds": 0}
            dst = OUT / f"{e['repo']}_{int(e.get('pr') or e.get('pr_number'))}.json"
            if not dst.exists():
                dst.write_text(json.dumps(rec))
            no_owner.append(rec)
            continue
        by_repo[(next(iter(ow)), e["repo"])].append(e)
    print(f"no/ambiguous owner: {len(no_owner)}", flush=True)

    results = list(no_owner)
    t0 = time.time()
    done = [0]

    def run_repo(key):
        owner, repo = key
        res = []
        for e in by_repo[key]:
            r = verify_episode(owner, e, args.force)
            res.append(r)
            done[0] += 1
            print(f"  [{done[0]}/{len(eps)}] {repo}#{pr_of(e)}: {r['g1v_status']}"
                  f"{'' if r['g1v_status']=='pass' else ' (' + str(r.get('reason')) + ')'}"
                  f" {r.get('seconds', 0)}s era={r.get('era', '-')}", flush=True)
        return res

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for batch in ex.map(run_repo, list(by_repo)):
            results.extend(batch)

    wall = time.time() - t0
    st = Counter(r["g1v_status"] for r in results)
    reasons = Counter(r.get("reason") for r in results if r["g1v_status"] != "pass")
    kinds = Counter(r.get("gold_fail_kind", "?").split(":")[0] for r in results
                    if r.get("reason") == "gold_fails_f2p")
    passes = [r for r in results if r["g1v_status"] == "pass"]
    eras = Counter(r.get("era") for r in passes)
    secs = sorted(r.get("seconds", 0) for r in results if r.get("seconds"))
    q = lambda p: secs[min(len(secs) - 1, int(p * (len(secs) - 1)))] if secs else 0
    summary = {
        "episodes": len(results), "repos": len({r["repo"] for r in results}),
        "status": dict(st), "reasons": dict(reasons), "gold_fail_kinds": dict(kinds),
        "pass_by_repo": dict(Counter(r["repo"] for r in passes)),
        "eras_of_pass": dict(eras),
        "per_episode_seconds": {"median": q(0.5), "p90": q(0.9), "max": secs[-1] if secs else 0},
        "wall_seconds": round(wall, 1), "workers": args.workers,
        "fetch_bytes_total": sum(r.get("fetch_bytes", 0) for r in results),
        "tree_bytes_median": sorted(r["tree_bytes"] for r in results if "tree_bytes" in r)[len(passes) // 2] if passes else 0,
        "cache_bytes": dir_bytes(CACHE),
        "p2p_green_at_gold": f"{sum(1 for r in passes if r.get('p2p_exit') in (0, None))}/{len(passes)}",
    }
    (OUT / f"summary_{int(time.time())}.json").write_text(json.dumps(summary, indent=2))
    print("SUMMARY " + json.dumps(summary), flush=True)
    print("VERIFY_DONE", flush=True)


if __name__ == "__main__":
    main()
