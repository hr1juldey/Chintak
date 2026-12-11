"""The writer's checkpoints: one table of them all, then the wipe the owner ordered (11 December 2026).

    python writer_wipe.py plan     writes the table (path, bytes, sha256, step, saved, action); deletes nothing
    python writer_wipe.py delete   removes the rows whose action is wipe; a row whose size changed is skipped and said

Kept, by the owner's words: the latest state (kinds1100), the base every check is measured from (writer_v1),
and the two folders his hold law named (control, onepass). The logs of every folder stay; only the file
ckpt/state.pt goes.
"""
import hashlib
import json
import os
import sys
import time

REPO = os.path.expanduser("~/Documents/code/Chintak/runs")
TABLE = os.path.expanduser("~/Documents/code/Chintak/docs/handoff/evidence_2026-12-11/writer_checkpoints_2026-12-11.tsv")
KEEP = {
    "checks/kinds1100": "the latest state",
    "writer_v1": "the base every check is measured from",
    "checks/control": "held by the owner's word (evidence)",
    "checks/onepass": "held by the owner's word (evidence)",
}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def folders():
    found = []
    for d in sorted(os.listdir(REPO)):
        p = os.path.join(REPO, d, "ckpt", "state.pt")
        if d.startswith("writer_") and os.path.exists(p):
            found.append(d)
    for d in sorted(os.listdir(os.path.join(REPO, "checks"))):
        p = os.path.join(REPO, "checks", d, "ckpt", "state.pt")
        if os.path.exists(p):
            found.append(f"checks/{d}")
    return found


def plan():
    rows = ["folder\taction\twhy\tbytes\tsha256\tstep\tsaved"]
    wipe = keep = 0
    wipe_bytes = keep_bytes = 0
    for d in folders():
        p = os.path.join(REPO, d, "ckpt", "state.pt")
        st = os.stat(p)
        try:
            status = json.load(open(os.path.join(REPO, d, "status.json")))
        except Exception:                                   # noqa: BLE001 - a folder without a status is still listed
            status = {}
        if d in KEEP:
            action, why = "keep", KEEP[d]
            keep += 1
            keep_bytes += st.st_size
        else:
            action, why = "wipe", "an older state of the writer"
            wipe += 1
            wipe_bytes += st.st_size
        rows.append(f"{d}\t{action}\t{why}\t{st.st_size}\t{sha(p)}\t{status.get('step', '')}\t"
                    f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(st.st_mtime))}")
        print(f"{action}  {d:<28} {st.st_size:>12,}  step {status.get('step', '?'):>6}  {rows[-1].split(chr(9))[-1]}", flush=True)
    os.makedirs(os.path.dirname(TABLE), exist_ok=True)
    open(TABLE, "w").write("\n".join(rows) + "\n")
    print(f"\ntable: {TABLE}")
    print(f"wipe: {wipe} files, {wipe_bytes / 1e9:.2f} GB | keep: {keep} files, {keep_bytes / 1e9:.2f} GB")
    return 0


def delete():
    freed = 0
    n = 0
    for line in open(TABLE).read().splitlines()[1:]:
        folder, action, _why, size, _sha, _step, _saved = line.split("\t")
        if action != "wipe":
            continue
        p = os.path.join(REPO, folder, "ckpt", "state.pt")
        if not os.path.exists(p):
            print(f"gone already  {folder}")
            continue
        if os.stat(p).st_size != int(size):
            print(f"SKIPPED, size changed  {folder}")
            continue
        os.remove(p)
        freed += int(size)
        n += 1
        print(f"removed  {int(size) / 1e9:.3f} GB  {folder}/ckpt/state.pt")
    print(f"\nDELETED {n} files, {freed / 1e9:.2f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(plan() if sys.argv[1] == "plan" else delete())
