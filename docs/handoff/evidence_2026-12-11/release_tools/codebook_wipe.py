"""Old checkpoints of the codebook days: one table, then the wipe the owner ordered (12 December 2026, 00:03:
"if codebook has backups wipe this too"). The backup was read back first: all four files of v2.0 on the Hub
equal the local release, and the three files of v1 are there too.

    python codebook_wipe.py plan     the table (folder, file, bytes, sha256, saved, action); deletes nothing
    python codebook_wipe.py delete   removes the rows whose action is wipe; a row whose size changed is skipped and said

Kept: the release v2.0 itself (runs/exports/codebook/v2.0, the trainer reads it), the first head's night
(runs/nib_night: the owner's law says nib-night is never deleted; asked, not assumed), and the nib task
caches (data a cache can rebuild, not a version of a model; asked). Only files named *.pt go. Logs stay.
"""
import hashlib
import os
import sys
import time

REPO = os.path.expanduser("~/Documents/code/Chintak/runs")
TABLE = os.path.expanduser("~/Documents/code/Chintak/docs/handoff/evidence_2026-12-11/codebook_checkpoints_2026-12-12.tsv")
FOLDERS = ("codec", "codec_v2", "codec_v2_ab", "nib", "nib_pl003", "nib_pl004", "nib_pl006", "nib_probe",
           "exports/codebook/hf")
SMALL = 200_000_000


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def files():
    for d in FOLDERS:
        base = os.path.join(REPO, d)
        for r, _, fs in os.walk(base):
            for f in sorted(fs):
                if f.endswith(".pt"):
                    yield os.path.join(r, f)


def action_of(rel):
    if os.path.basename(rel).startswith("task_cache"):
        return "keep", "a task cache: data, not a version of a model"
    return "wipe", "an old checkpoint of the codebook days; the release v2.0 is kept and is on the Hub"


def plan():
    rows = ["file\taction\twhy\tbytes\tsha256\tsaved"]
    wipe = keep = 0
    wb = kb = 0
    for p in sorted(files()):
        rel = os.path.relpath(p, REPO)
        st = os.stat(p)
        action, why = action_of(rel) if st.st_size >= SMALL else ("keep", "under 0.2 GB")
        if action == "wipe":
            wipe += 1
            wb += st.st_size
        else:
            keep += 1
            kb += st.st_size
        rows.append(f"{rel}\t{action}\t{why}\t{st.st_size}\t{sha(p)}\t"
                    f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(st.st_mtime))}")
        print(f"{action:<4} {st.st_size / 1e9:6.3f} GB  {rel}", flush=True)
    os.makedirs(os.path.dirname(TABLE), exist_ok=True)
    open(TABLE, "w").write("\n".join(rows) + "\n")
    print(f"\ntable: {TABLE}")
    print(f"wipe: {wipe} files, {wb / 1e9:.2f} GB | keep: {keep} files, {kb / 1e9:.2f} GB")
    return 0


def delete():
    freed = n = 0
    for line in open(TABLE).read().splitlines()[1:]:
        rel, action, _why, size, _sha, _saved = line.split("\t")
        if action != "wipe":
            continue
        p = os.path.join(REPO, rel)
        if not os.path.exists(p):
            print(f"gone already  {rel}")
            continue
        if os.stat(p).st_size != int(size):
            print(f"SKIPPED, size changed  {rel}")
            continue
        os.remove(p)
        freed += int(size)
        n += 1
        print(f"removed  {int(size) / 1e9:.3f} GB  {rel}")
    print(f"\nDELETED {n} files, {freed / 1e9:.2f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(plan() if sys.argv[1] == "plan" else delete())
