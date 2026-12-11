"""The Hugging Face cache, class A by hand (the owner, 11 Dec 23:30: "A class you delete").

  incomplete   delete every half-finished download (*.incomplete) under hub/
  orphans      delete every chunk of hub/blobs that no repository points at, with its .lock and .refs
  check        the repository that must stay whole: broken symlinks, bytes it resolves to

A chunk is kept whenever any symlink under hub/ (outside hub/blobs) resolves to it, so a chunk shared
with a repository that stays is never touched. Nothing else is removed. Every path removed is printed.
"""
import os
import sys

HUB = os.path.expanduser("~/.cache/huggingface/hub")
TOP = os.path.join(HUB, "blobs")
KEEP = os.path.join(HUB, "models--Qwen--Qwen2.5-Coder-1.5B")


def chunk_store():
    out = {}
    for r, _, fs in os.walk(TOP):
        for f in fs:
            if not f.endswith((".lock", ".refs")):
                out[os.path.join(r, f)] = os.lstat(os.path.join(r, f)).st_size
    return out


def referenced_chunks():
    ref = set()
    for r, _, fs in os.walk(HUB):
        for f in fs:
            p = os.path.join(r, f)
            if not p.startswith(TOP) and os.path.islink(p):
                ref.add(os.path.realpath(p))
    return ref


def remove(paths, label):
    freed = 0
    for p in paths:
        size = os.lstat(p).st_size
        os.remove(p)
        freed += size
        print(f"removed {size / 1e9:7.3f} GB  {p.replace(os.path.expanduser('~'), '~')}")
    print(f"{label}: {len(paths)} files, {freed / 1e9:.2f} GB")


def main(mode):
    if mode == "incomplete":
        found = []
        for r, _, fs in os.walk(HUB):
            found += [os.path.join(r, f) for f in fs if f.endswith(".incomplete")]
        remove(found, "half-finished downloads")
    elif mode == "orphans":
        ref = referenced_chunks()
        gone = [p for p in chunk_store() if os.path.realpath(p) not in ref]
        names = gone
        for p in gone:
            names += [q for q in (p + ".lock", p + ".refs") if os.path.exists(q)]   # only their own companions
        remove(names, "orphan chunks, with their own locks and refs")
    elif mode == "check":
        broken = []
        for r, _, fs in os.walk(KEEP):
            broken += [os.path.join(r, f) for f in fs if os.path.islink(os.path.join(r, f))
                       and not os.path.exists(os.path.join(r, f))]
        real = chunk_store()
        mine = {os.path.realpath(os.path.join(r, f)) for r, _, fs in os.walk(KEEP) for f in fs
                if os.path.islink(os.path.join(r, f))}
        mine = {c for c in mine if c in real}                      # only what lives in the chunk store
        res = real.keys() - mine
        print(f"the repository that must stay: {os.path.basename(KEEP)}")
        print(f"  broken symlinks: {len(broken)}")
        print(f"  chunks it resolves to: {len(mine)}, {sum(real[c] for c in mine) / 1e9:.2f} GB")
        print(f"  chunk store left: {len(res)} chunks, {sum(real[c] for c in res) / 1e9:.2f} GB")
    else:
        raise SystemExit("mode: incomplete | orphans | check")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
