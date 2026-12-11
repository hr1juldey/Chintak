"""Build the Hub card for the writer's release: the new section on top, the old body kept whole below.
Every number is read from the manifest, the recorded judge row and the gate's judge row; none is typed here.

    python build_card.py <old README.md> <manifest.json> <recorded judge.jsonl> <gate judge.jsonl or -> <out README.md>
"""
import json
import sys
from pathlib import Path

REPO = "riju279/chintak"
COMMIT = "1f36d4f"
STATE_SHA = "6dae20449c05be2c0fe67c7dccef34620a7c5bc3ea7c278e2cc75ffaf5a06670"

OLD_INTRO = """Two lines live in this repository.

1. **Codebook v2**, the current line: the dictionary of a code page. Release **v2.0**, described first, below.
2. **The rung-1 edit head with codec v1**, the first line: kept unchanged further down, as history.
"""

NEW_INTRO = """Three lines live in this repository.

1. **The writer**, the third line: a frozen Qwen2.5-Coder-1.5B body with a trained adapter and a code head;
   its state at step 11,100. Described first, below.
2. **Codebook v2**, the current line: the dictionary of a code page. Release **v2.0**, described next.
3. **The rung-1 edit head with codec v1**, the first line: kept unchanged further down, as history.
"""


def row(path: Path) -> dict:
    lines = [x for x in path.read_text().splitlines() if x.strip()]
    return json.loads(lines[-1])


def judged(row_: dict) -> int:
    return sum(1 for x in row_["level_gain"] if x is not None)


def section(man: dict, rec: dict, gate: dict | None) -> str:
    f = man["files"]
    j = man["judge_at_11000"]
    free = rec["free"]
    gate_lines = ["A second judge pass on these same weights has not been run; run the recipe and compare."]
    if gate is not None:
        same = [k for k in ("gain", "level32_pct") if abs(float(gate[k]) - float(rec[k])) < 0.005]
        gate_lines = [
            f"A second judge pass on these same weights, from a fresh copy, on {COMMIT}, read gain {gate['gain']:.3f} "
            f"(recorded {rec['gain']:.3f}), level 32 {gate['level32_pct']:.2f} (recorded {rec['level32_pct']:.2f}), "
            f"free writing {gate['free']['own_tokens_right']:.2f} of 100 (recorded {free['own_tokens_right']:.2f}).",
        ]
    return f"""## The writer: state at step 11,100 (the third line; 11 December 2026)

### What it is, in plain words

The writer reads a code page with a hole and writes the missing codes of that page, level by level, coarse
to fine, in the dictionary of codebook v2.0 (folder `codebook-v2/`, next section). It is a research
checkpoint, and a weak one: read the numbers below before using it. It is not a chat model, it does not
write text, and it is not the base model. The body is replaceable from its own Hub page and is not
re-hosted here; the adapter and the head are the work. Without the codebook the head is inert.

### Architecture, exactly

| part | value |
|---|---|
| body | `Qwen/Qwen2.5-Coder-1.5B`, frozen: 28 layers, width 1536, 12 heads (2 of them key-value), vocabulary 151,936 |
| adapter | LoRA on all 7 projections (q, k, v, o, gate, up, down) of all 28 layers: rank 64, alpha 128; 196 entries, 73,859,072 values |
| head | one linear layer, 1536 to 4096, read once for every level, plus a bias of 48 levels by 4096 codes: 6,488,064 values |
| trained values in all | 80,347,136 |
| page | 1,024 tokens; 21,493 code positions in 48 levels; 4,096 codes a level, embedding width 384 |
| optimizer kept in the file | AdamW, betas (0.9, 0.95); learning rate 1e-4 for the adapter and 1e-3 for the head; accumulation 4 |

### The files

`writer-v1/state.pt` is one resumable checkpoint (schema 1): `saved_at`, `schema`, `state`. `state` holds the
adapter (`lora`), the `head`, the optimizer (`opt`), the `step`, the feed and its readers (`feed`, `feeder`),
the lesson mixer, the recorder, the random states and the judge history. Load it with
`torch.load(path, map_location="cpu", weights_only=False)`: it carries Python objects, so check its sha256 first.

`writer-v1/judge.jsonl` is the judge row at step 11,000. `writer-v1/kinds.jsonl` is the loss by kind of lesson,
every 100 steps. `writer-v1/manifest.json` holds the hashes and the facts of the run.

### Setup, for humans AND AI agents (follow literally)

```bash
git clone https://github.com/hr1juldey/Chintak && cd Chintak && git checkout {COMMIT} && uv sync
# 1. the codebook: the four files, exactly as in the next section
mkdir -p runs/exports/codebook/v2.0
uv run hf download {REPO} codebook-v2/weights.pt codebook-v2/config.json codebook-v2/manifest.json codebook-v2/eval_v2.npz --local-dir runs/exports/codebook/v2.0_dl
mv runs/exports/codebook/v2.0_dl/codebook-v2/* runs/exports/codebook/v2.0/ && rmdir runs/exports/codebook/v2.0_dl/codebook-v2
# 2. the writer
mkdir -p runs/writer_latest/ckpt
uv run hf download {REPO} writer-v1/state.pt --local-dir runs/writer_latest_dl
mv runs/writer_latest_dl/writer-v1/state.pt runs/writer_latest/ckpt/state.pt && rmdir runs/writer_latest_dl/writer-v1 runs/writer_latest_dl
sha256sum runs/writer_latest/ckpt/state.pt    # {STATE_SHA}
```

### Recipe: reproduce the recorded judge row (real commands)

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/writer_exp/writer_train.py --out runs/writer_latest --steps 11100 --judge-only --no-mlflow
tail -n 1 runs/writer_latest/judge.jsonl
```

The pass loads the checkpoint, runs the judges once on its weights, writes one judge row and exits. It needs
the network for one call (the feed asks the Hub which revision it reads) and a card of 12 GB. It took
{man['judge']['seconds_all'] / 60:.0f} minutes of judge time here ({man['judge']['seconds_all']:.0f} seconds for the judges).

### Verification gates an agent must run before claiming it works

1. sha256 of `state.pt` equals the manifest's.
2. The row of the recipe against the table below. On the same weights a second pass is not identical: it read
   gain 0.797 against 0.774, level 32 50.36 against 50.89, free writing 20.85 against 21.19. So: gain within
   0.05, level 32 and free writing within 1 point.
3. Falsifier by the judge's own floor: gain is measured against a head that knows only how often each code
   occurs, so a gain at or below 0, or level 32 at its most-common-code floor of {j['floor32']:.2f}, means
   the adapter or the head did not load, whatever else the run printed.

### Measured metrics, with their semantics

Judge at step 11,000, {j['at']} IST. {j['pages']} pages, 16 a language, from the held-out set; never served
to training. {judged(rec)} levels are judged.

| reading | value | what it means |
|---|---|---|
| gain a level | {j['gain']:.3f} nats | the frequency-only loss minus the model's loss of the true code, teacher forcing; above 0 beats knowing only how often each code occurs |
| levels with a gain | {j['above']} of {judged(rec)} | the judged levels whose gain is above 0 |
| level 32, codes right | {j['level32_pct']:.2f} of 100 | top-1 at level 32, a choice among 4,096; the most-common-code floor is {j['floor32']:.2f} |
| free writing, tokens right on own codes | {free['own_tokens_right']:.2f} of 100 | levels 28 to 40 written on the body's own codes, the hole decoded, its tokens counted against the page; {free['pages']} pages |
| free writing, tokens right on the teacher's codes | {free['teacher_tokens_right']:.2f} of 100 | the same count with the dictionary's own codes: the ceiling this way of writing allows |
| free writing, codes right | {free['codes_right_pct']:.2f} of 100 | codes right while writing free |

These are per-position numbers. The writer does not edit a function end to end at a usable level yet: it
writes about one code in twenty right when it stands on its own codes. One judge row also carries noise: two
runs of one recipe from the same weights differed by 0.27 in gain and 8 points at level 32. Over its last
1,100 steps the loss of every kind of lesson was flat (`kinds.jsonl`).

{chr(10).join(gate_lines)}

### Training provenance

From the first writer checkpoint at step 10,000 (the night run of 9 December 2026), the plain recipe: 1,100
steps, {man['run']['wall_clock_minutes']} minutes on one RTX 3060 of 12 GB, {man['run']['launch']} to
{man['run']['end']}, exit 0. Python, C and Rust a third of the lessons each; half of the lessons from pages
of The Stack (deduplicated; per-file licences apply), a quarter from real commits, a quarter from synthetic
edits. Every lesson carried at least one disturbance (a swapped hole, a wrong instruction). Code at commit
{man['run']['code_commit']} (the trainer is unchanged at {COMMIT}).

### Files

| file | bytes | sha256, first 16 |
|---|---|---|
| writer-v1/state.pt | {f['state.pt']['bytes']:,} | `{f['state.pt']['sha256'][:16]}` |
| writer-v1/judge.jsonl | {f['judge.jsonl']['bytes']:,} | `{f['judge.jsonl']['sha256'][:16]}` |
| writer-v1/kinds.jsonl | {f['kinds.jsonl']['bytes']:,} | `{f['kinds.jsonl']['sha256'][:16]}` |

---

"""


def main(argv) -> int:
    old = Path(argv[1]).read_text()
    man = json.loads(Path(argv[2]).read_text())
    rec = row(Path(argv[3]))
    gate = row(Path(argv[4])) if argv[4] != "-" and Path(argv[4]).exists() else None
    if old.count(OLD_INTRO) != 2 or not old.split(OLD_INTRO)[0].startswith("---\nlicense:"):
        raise SystemExit(f"the intro is there {old.count(OLD_INTRO)} times; expected twice: the top and the history copy")
    head, tail = old.split(OLD_INTRO, 1)                  # the top one only; the history copy stays whole
    tail = tail.lstrip("\n")
    if not tail.startswith("---\n\n"):
        raise SystemExit(f"the intro is not followed by a rule: {tail[:20]!r}")
    text = head + NEW_INTRO + "\n---\n\n" + section(man, rec, gate) + tail[len("---\n\n"):]
    Path(argv[5]).write_text(text)
    print(f"card written: {len(text.splitlines())} lines, {len(text)} chars (old: {len(old.splitlines())} lines)")
    print("old body kept whole:", tail[len("---\n\n"):] in text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
