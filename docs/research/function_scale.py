"""Read-only measurement for the owner (2026-12-04). Trains nothing, writes nothing but stdout.

Q: how big is a Python function (in the codebook's own tokens, GPT-2) against our 48-token window,
   and how big are the texts our teacher actually wrote?
Sources: the 39 bare repos still on disk under runs/func/cache (git objects, sampled), and
   runs/nib_night/code_targets.pt (symbol sequence of every training turn; its header carries the
   exact token length of each text level, so no decoding is needed)."""
import ast
import collections
import glob
import io
import json
import keyword
import os
import random
import subprocess
import tokenize

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = os.path.expanduser("~/Documents/code/Chintak")
PER_REPO = 400
random.seed(0)


def repo_files(repo):
    """These bare repos were fetched by commit hash for SWE-rebench: no branch, no HEAD.
    So list the tree of each commit object that is present and keep the one with most .py files."""
    objs = subprocess.run(["git", "-C", repo, "cat-file", "--batch-all-objects", "--batch-check"],
                          capture_output=True, text=True).stdout
    commits = [ln.split()[0] for ln in objs.splitlines() if ln.split()[1] == "commit"][:4]
    best = []
    for sha in commits:
        out = subprocess.run(["git", "-C", repo, "ls-tree", "-r", "-l", sha], capture_output=True, text=True).stdout
        rows = []
        for ln in out.splitlines():
            meta, path = ln.split("\t", 1)
            parts = meta.split()
            if len(parts) == 4 and parts[1] == "blob" and path.endswith(".py"):
                rows.append((parts[2], int(parts[3]), path))
        if len(rows) > len(best):
            best = rows
    return best


def read_blobs(repo, shas):
    p = subprocess.Popen(["git", "-C", repo, "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    out = []
    for sha in shas:
        p.stdin.write((sha + "\n").encode())
        p.stdin.flush()
        hdr = p.stdout.readline().split()
        size = int(hdr[2])
        out.append(p.stdout.read(size))
        p.stdout.read(1)
    p.kill()
    return out


funcs = []          # (chars, repo, is_test, is_method, text)
total_py_bytes = 0
total_py_files = 0
file_chars = []
repos = sorted(glob.glob(f"{ROOT}/runs/func/cache/*.git"))
skip = ("vendor/", "third_party/", "node_modules/", "/.tox/", "/migrations/")
for repo in repos:
    files = repo_files(repo)
    total_py_bytes += sum(s for _, s, _ in files)
    total_py_files += len(files)
    cand = [f for f in files if not any(k in f[2] for k in skip)]
    pick = random.sample(cand, min(PER_REPO, len(cand)))
    blobs = read_blobs(repo, [f[0] for f in pick])
    for (sha, size, path), blob in zip(pick, blobs):
        try:
            src = blob.decode("utf-8")
        except UnicodeDecodeError:
            continue
        file_chars.append(len(src))
        try:
            tree = ast.parse(src)
        except (SyntaxError, ValueError, RecursionError):
            continue
        lines = src.splitlines(keepends=True)
        parents = {}
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                parents[child] = node
        is_test = ("test" in os.path.basename(path).lower()) or "/tests/" in path or "/testing/" in path
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                try:
                    seg = "".join(lines[node.lineno - 1:node.end_lineno])
                except Exception:
                    continue
                if seg.strip():
                    funcs.append((len(seg), os.path.basename(repo)[:-4], is_test,
                                  isinstance(parents.get(node), ast.ClassDef), seg))

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-1.5B")   # the project's final tokenizer
texts = [f[4] for f in funcs]
counts = []
for i in range(0, len(texts), 1000):
    counts += [len(x) for x in tok(texts[i:i + 1000], add_special_tokens=False)["input_ids"]]
c = np.array(counts, dtype=float)
ch = np.array([f[0] for f in funcs], dtype=float)
is_test = np.array([f[2] for f in funcs])
is_meth = np.array([f[3] for f in funcs])


def q(a, p):
    return int(np.percentile(a, p))


def dist(a, name):
    print(f"{name}: n={len(a):,} mean={a.mean():.0f} median={int(np.median(a))} p75={q(a, 75)} p90={q(a, 90)} "
          f"p95={q(a, 95)} p99={q(a, 99)} max={int(a.max())}")


print(f"PYTHON FUNCTIONS, counted in the project's own tokens (Qwen2.5-Coder tokenizer)")
print(f"{len(repos)} repos with objects on disk, {total_py_files:,} .py files in their trees = {total_py_bytes / 1e9:.3f} GB, "
      f"sampled {len(set((f[1] for f in funcs)))} repos")
print(f"functions parsed: {len(c):,}   methods {np.nanmean(is_meth) * 100:.0f}%   in test files {np.nanmean(is_test) * 100:.0f}%")
print(f"tokens per character of function text: {c.sum() / ch.sum():.3f}  (chars per token {ch.sum() / c.sum():.2f})")
dist(c, "ALL functions      ")
dist(c[~is_test], "library functions  ")
dist(c[is_test], "test functions     ")
lib = c[~is_test]
print("share of LIBRARY functions at or under a size (tokens of the project's tokenizer):")
for t in (24, 48, 96, 128, 192, 256, 384, 512, 768):
    print(f"   <= {t:4d}: {(lib <= t).mean() * 100:5.1f}%")
w = np.ceil(lib / 48)
print(f"48-token windows needed per library function: median {int(np.median(w))}, p75 {q(w, 75)}, p90 {q(w, 90)}, p99 {q(w, 99)}; "
      f"> 16 windows (our codebook cap, 768 tokens): {(w > 16).mean() * 100:.1f}%")
fc = np.array(file_chars, dtype=float)
print(f"whole .py file: median {int(np.median(fc)):,} chars ~ {int(np.median(fc) / (ch.sum() / c.sum())):,} tokens; "
      f"p90 {q(fc, 90):,.0f} chars ~ {int(q(fc, 90) / (ch.sum() / c.sum())):,} tokens")

# structural share of function text, on a subsample (stdlib tokenize)
sub = random.sample(texts, min(12000, len(texts)))
tc = collections.Counter()
names_per = []
for s in sub:
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(s).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        continue
    names = set()
    for t in toks:
        if t.type == tokenize.NAME:
            if keyword.iskeyword(t.string) or t.string in ("True", "False", "None"):
                tc["keyword"] += 1
            else:
                tc["name"] += 1
                names.add(t.string)
        elif t.type == tokenize.NUMBER:
            tc["number"] += 1
        elif t.type == tokenize.STRING or t.type == getattr(tokenize, "FSTRING_START", -1):
            tc["string"] += 1
        elif t.type == tokenize.OP:
            tc["operator/bracket"] += 1
        elif t.type == tokenize.COMMENT:
            tc["comment"] += 1
        elif t.type == tokenize.INDENT:
            tc["indent"] += 1
    names_per.append(len(names))
tot = sum(tc.values())
print("what a function is made of (Python tokens, not GPT-2):")
for k, v in tc.most_common():
    print(f"   {k:18s} {v / tot * 100:5.1f}%")
print(f"distinct identifiers per function: median {int(np.median(names_per))}, p90 {q(np.array(names_per), 90)}")

print("=" * 78)
print("WHAT THE TEACHER WROTE  (code_targets.pt: header of every text level = exact length in tokens of the")
print("v1 codebook's tokenizer, GPT-2; a different tokenizer from the function table above, so compare sizes only roughly)")
d = torch.load(f"{ROOT}/runs/nib_night/code_targets.pt", map_location="cpu", weights_only=False)
NW0, TAIL0, END_C, CTX, MAX_WIN = 36864, 36880, 36928, 48, 16
old, new, neww, per_repo = [], [], [], collections.Counter()
for key, e in d.items():
    sym, lvl = e["sym"].tolist(), e["lvl"].tolist()
    for level, store in ((3, old), (4, new)):
        idx = [i for i, l in enumerate(lvl) if l == level]
        if not idx:
            continue
        block = [sym[i] for i in idx]
        if len(block) == 1 and block[0] == END_C:
            continue
        W, tail = block[0] - NW0 + 1, block[1] - TAIL0 + 1
        n = CTX * (W - 1) + tail
        store.append(n)
        if level == 4:
            neww.append(W)
            per_repo[key.rsplit("_", 2)[0]] += 1
old, new, neww = np.array(old), np.array(new), np.array(neww)
print(f"turns {len(d):,}; with old text {len(old):,}; with new text / command {len(new):,}")
if len(old):
    dist(old, "old text (to match)")
    print(f"   old text > 48 tokens: {(old > 48).mean() * 100:.0f}%   > 768 (cap): {(old >= 768).mean() * 100:.1f}%")
if len(new):
    dist(new, "new text / command")
    print(f"   windows per new text: 1 window {(neww == 1).mean() * 100:.0f}%, 2 {(neww == 2).mean() * 100:.0f}%, "
          f"3-4 {((neww >= 3) & (neww <= 4)).mean() * 100:.0f}%, 5-16 {(neww >= 5).mean() * 100:.0f}%, "
          f"at the 16-window cap {(neww >= MAX_WIN).mean() * 100:.1f}%")
    print(f"   new text > 48 tokens: {(new > 48).mean() * 100:.0f}%   median function-sized (>=256): {(new >= 256).mean() * 100:.0f}%")

print("=" * 78)
print("ECONOMICS for writing one block (symbols = what the writer must decide; steps = sequential passes)")
for T in (128, 256, 350, 512):
    wins = int(np.ceil(T / 48))
    line = f"  {T:4d}-token function: AR {T} symbols / {T} steps"
    line += f" | ours 48-token x 9 levels: {200 * wins:,} symbols, {200 * wins if True else 0} steps one-by-one, {9 * wins} steps paper-style"
    for K in (16, 32):
        codes = K * (T + 1) // 2
        line += f" | paper-style block K={K}: {codes:,} symbols / {K} steps"
    print(line)
print("done")
