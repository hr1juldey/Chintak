# Morning runbook, Tuesday 2026-12-08: the stop, then the ladder without the dictionary

Written Monday 2026-12-07 17:50 IST. Owner: "We will start tomorrow morning. Before that, you plan the
sequence of actions which won't be needing the codebook or the GPU. You prepare those things and the
moment I tell you, you start executing those things." Training runs untouched until his word.

Rule for tonight: nothing here touches the trainer, the GPU, or the reserve. CPU work runs under
`nice -n 19` with `CUDA_VISIBLE_DEVICES=""`, bounded by a timeout, and writes only under
`runs/prep/` and `data/writer_v3/`.

## A. Tonight: what is prepared (no codebook, no GPU)

| # | item | for stage | needs | state |
|---|---|---|---|---|
| P0 | this runbook; every command below checked to exist | all | nothing | done |
| P1 | a preview release built from the rolling checkpoint on the processor (step 253,792, sha 5ac6875f, verified), and the writer path run on it on the processor (dryrun.py, 12.5 min, 48 levels read 16 held-out pages a language at 99.57 / 99.87 / 99.72) | 2, 3 | CPU, 8 GB cap | done; cost the trainer 23 percent for 12 min |
| P2 | span pages: not a dataset. data.py cuts them from the parquet at training time (sample_span 10 to 25 percent of a page, FIM markers), as the V2 trainer does | 5, 6, 7 | nothing | covered |
| P3 | the writer trainer of the proposal: scripts/writer_exp/body_writer.py (tied code head 0.86M, one body pass a level, context K/V reused, 4D mask, checkpointing) and train_body.py; 10 tests on a tiny Qwen2, 3 mutations caught | 5 | CPU | done, commit 2067137 |
| P4 | the plan head: scripts/writer_exp/plan_head.py (tool 6,148 over the last context state; one bilinear pointer 2,359,296 shared by file, span start, span end) and the adapter over data/episodes (v1 definitions, 214 of 214 click turns verified against the base files); 10 tests, 10 mutations caught | 4 | CPU | done, commit b325f08; two findings below (B11) |
| P5 | imperfect codes: the design (rate falling with the level, swap on input codes, wrong-name codes from the measured anatomy) in STAGES_8_TO_10_OPERATIONAL.md section 2; the `--corrupt` flag of train_body.py is a one-line change tomorrow | 8 | the final anatomy | designed |
| P6 | verification cost per 1,000 episodes: `scripts/functional_judge.py --gens <gold edits> --cond gold --limit 50 --workers 8 --out runs/prep/judge_cost.json` (positive control first: gold must pass); the per-episode wall time in its output is the number | 9, 10 | CPU runners, pytest | command ready; runs after the stop (it loads the processor) |
| P7 | the reward and GRPO sheet: docs/research/STAGES_8_TO_10_OPERATIONAL.md (graded reward, canaries, GRPO with a KL lock to stage 9, the budget with runners) | 8, 9, 10 | research | done |
| P8 | the latency sheet: docs/research/SERVING_LATENCY_SHEET.md (2.5 to 3.5 s an edit on the 3060, 1.2 to 1.6 on the XTX; the 16 full levels carry 76 percent; custom engine only under a 1.5 s target) | serving | research | done |
| P9 | the room post for Kolkata (exams after 06:54, append status, which files their exam set was built from) | compare | owner's word | waiting |
| P10 | stage 3's rule: g0_loop measures both doubts (the body's, the dictionary's). The dry run on 2 pages read false-fix 0.18 under the body's doubt and 0.001 under the dictionary's. Tomorrow's 768 pages decide which rule the gate uses; the owner picks | 3 | the frozen release | flagged for the morning |
| P11 | the Hugging Face ship: scripts/codebook_hf.py (pack against the manifest, card with the release's own numbers and hashes and the old card kept whole as history, upload small files then weights.pt then the card last, verify by read-back of sizes and the Hub's LFS sha256) and 8 tests, 5 mutations caught; the card rendered on the real preview manifest and the real Hub card (426 lines) | HF | CPU, then the network | done; the repository is riju279/chintak, public, codebook-v2/ already holds the 32-level release and is replaced in place |
| P12 | the cooldown: scripts/gpu_cool.sh waits for 600 s or more since the trainer went inactive AND 50 C or less, refuses while the trainer runs; both paths tested (the trainer-active refusal for real, the wait loop with a 12 s minimum) | all GPU stages | nothing | done |

## B. The stop and the ladder, in this order (each step after the owner's word for that step)

1. Record the last line before touching anything: `uv run python scripts/codec_v2_progress.py --exams 3`
   (NOW block, last EXAMS row). Note the time, step, tokens, update, VRAM.
2. Stop at a safe point, right after an hourly exam has landed: `bash scripts/codec_v2_ctl.sh stop`.
   It writes runs/codec_v2/STOP, the trainer saves its checkpoint and exits within seconds, and the
   nurse holds while STOP exists. No crontab edit. Confirm with `bash scripts/codec_v2_ctl.sh status`.
3. Keep the evidence: copy results.jsonl, config.json, overrides.json, LATEST.json to
   `runs/prep/stop_2026-12-08/`; sha256 of ckpt_a.pt and ckpt_b.pt into the stop note.
   `runs/codec_v2_ab/append48/` stays (rollback ckpt_32levels_152740.pt).
4. MLflow: close the run with the total (total-run law). One line in the chronicle, push.
5. Final reading from the final checkpoint, on the processor, DURING the cooldown:
   `scripts/codec_v2_error_anatomy.py <ckpt> --limit 64` under a systemd user unit (CPU, MemoryMax 12G,
   CPUQuota 250%, Nice 19, RuntimeMaxSec 1500). Score the registered prediction in
   CURVE_FIT_TO_TUESDAY_NIGHT.md (floor 4/8/5, judgment 62/26/72).
5b. THE COOLDOWN (owner, 7 Dec: "at least 10 minutes for the GPU to cool down before starting the next
   phase"): `bash scripts/gpu_cool.sh` prints COOL only when 600 s or more have passed since the trainer went
   inactive and the GPU reads 50 C or less (70 C while training). No GPU command before that line.
6. Stage 2, freeze and reproduce (about 1 h, GPU under 2 GB):
   `uv run python scripts/codebook_freeze.py --name v2.0 --run runs/codec_v2 --out runs/exports/codebook/v2.0`
   then the reproduction check on 256 held-out pages a language against the last exam row. Gate: the
   release reproduces the exam numbers (same pages, same accuracy within noise).
6b. The Hugging Face upload (processor and network; runs while stage 3 holds the GPU):
   - the old card: `unset HF_HUB_OFFLINE; uv run hf download riju279/chintak README.md --local-dir runs/exports/codebook/hf_old`
   - provenance: write runs/exports/codebook/hf/provenance.json by hand from the stop note (a `text` field:
     hours, steps, tokens, MLflow run id, the append48 history, the cooldown-and-freeze line)
   - `uv run python scripts/codebook_hf.py pack runs/exports/codebook/v2.0 --out runs/exports/codebook/hf`
     (refuses a preview and any weights.pt that differs from the manifest)
   - `uv run python scripts/codebook_hf.py card runs/exports/codebook/hf --old runs/exports/codebook/hf_old/README.md --provenance runs/exports/codebook/hf/provenance.json`
   - `uv run python scripts/codebook_hf.py upload runs/exports/codebook/hf` as a background process: the three
     small files, then weights.pt (1.2 GB, about 7 min at 2.6 MB/s), then the card LAST. Wait for the
     sentinel lines ALL UPLOADED a file; a FAILED line is a failure.
   - `uv run python scripts/codebook_hf.py verify runs/exports/codebook/hf`: sizes and the Hub's LFS sha256
     for every file, the card's size; zero mismatches is the landing. The token is never printed.
7. Stage 3, the loop's two rates (0.3 h, GPU): `scripts/writer_exp/g0_loop.py --release <v2.0> --data data/stack_v2
   --pages 256 --out runs/prep/g0.json`, plus the ceiling `g1_ceiling.py --pages 34`.
   Gate: fix rate 0.5 or more with false-fix 0.001 or less, at the threshold the owner picks.
8. The branch:
   - gate passes: stage 4 (plan head, hours) then stage 5 (writer, 13 h) on the frozen release:
     `HF_HUB_OFFLINE=1 uv run python scripts/writer_exp/train_body.py --release runs/exports/codebook/v2.0
     --out runs/writer_v3/stage5 --steps 10000 --batch 16 --train-pages 20000 --span-seeds 4 --eval-pages 16
     --eval-every 1000` under a systemd user unit (MemoryMax 11G, Nice 5). First a 2-minute plumbing run:
     the same with `--steps 2 --train-source eval --eval-pages 1 --dry-run-label`, reading pages a second and
     VRAM; the 13 hours is the proposal's number until that run measures the real one.
   - gate fails on false-fix only: raise the threshold (0.1, 0.3, 0.5 are all measured); rerun is 0.3 h.
   - gate fails on fix rate (the body cannot propose the right token at the wrong positions): stop and
     fix the loop's design before any writer hour. Same critical path.
9. Hold stage 5 until Kolkata's post-append exam is read: if their cleaner 48-level run keeps the lead
   it had at equal tokens (Python +4.8, C +10.1 at 0.93B), the product's dictionary is theirs and our
   13 writer hours would be spent on a dictionary that gets replaced. Stages 2, 3 and 4 transfer either way.
10. Room: post the stop, the final numbers and the gate result (owner's word).
11. Stage 4, the span-end pointer (found while coding it, b325f08; FIXED on the owner's word, section 10
    of the proposal): as first written, span start and span end shared one query, so their logits were the
    same function. Now the end's query is the body's state at the start position (the teacher's in
    training, the predicted at inference); no weight added; tests prove it, the original flaw fails two.
    Stage 4's data: tool labels from the session turns (runs/nib_night/turns.jsonl, the v1 source of 9,323
    turns, read / write / edit / bash), file and span pointers from the mined episodes (they carry edits
    only: 418 turns from 111 click episodes).

## C. What each later stage needs from tonight

- Stage 4 (plan, 2.4M new weights, hours): teacher turns from the mined episodes (P4). GPU under 4 GB.
- Stage 5 (writer, 0.86M tied, 13 h): the span pages (P2) and the trainer (P3). 7 to 9 GiB.
- Stage 6 (controls, 0.9 h + 1.8 h): the same data; A from scratch and G top-4.
- Stage 7 (LoRA 31.7M on the top 12 layers, 13 h): the same data; wiring per NEXT_ARCHITECTURE_DIMENSIONS.txt.
- Stage 8 (imperfect codes, 13 h): the corruption sampler (P5).
- Stage 9 (tests as teacher, 1 to 2 days): the executable-test episodes and their measured cost (P6).
- Stage 10 (GRPO on the XTX, 1 to 2 days): the reward sheet (P7), rollouts of thousands.
- Serving: the latency sheet (P8) decides whether a custom engine is worth it.
