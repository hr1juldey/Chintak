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
| P0 | this runbook; every command below checked to exist | all | nothing | written |
| P1 | a preview release built from the rolling checkpoint on CPU, and the loop script run on 2 pages a language on CPU | 2, 3 | CPU, 4 GB | open |
| P2 | span pages for the writer: 20,000 pages x 4 spans, FIM markers 151659/151660/151661, built from the dedup parquet with the tokenizer only | 5, 6, 7 | CPU, 1 h | open |
| P3 | the writer trainer of the proposal (tied code head 0.86M, body frozen, gradient checkpointing on the units, bf16 body), tests with fakes | 5 | CPU | open |
| P4 | the plan head's teacher turns (tool and three pointers) builder and its tests | 4 | CPU | open |
| P5 | the corruption sampler for imperfect codes, driven by the measured error anatomy (names 77 to 87 percent of what is left) | 8 | CPU | open |
| P6 | verification cost per 1,000 episodes on a sample of executable-test episodes (the data-plan rule) | 9, 10 | CPU runners | open |
| P7 | the reward and GRPO sheet: graded reward, page log-probability, rollouts on the XTX | 10 | research | open |
| P8 | the inference sheet: page-wise parallel decoding plus the loop, latency model for 3060 and XTX, llama.cpp or transformers first, custom engine only if the numbers demand it | serving | research | open |
| P9 | the room post for Kolkata (exams after 06:54, append status, which files their exam set was built from) | compare | owner's word | waiting |

## B. Tomorrow morning, in this order (each step after the owner's word for that step)

1. Record the last line before touching anything: `uv run python scripts/codec_v2_progress.py --exams 3`
   (NOW block, last EXAMS row). Note the time, step, tokens, update, VRAM.
2. Stop at a safe point, right after an hourly exam has landed: `bash scripts/codec_v2_ctl.sh stop`.
   It writes runs/codec_v2/STOP, the trainer saves its checkpoint and exits within seconds, and the
   nurse holds while STOP exists. No crontab edit. Confirm with `bash scripts/codec_v2_ctl.sh status`.
3. Keep the evidence: copy results.jsonl, config.json, overrides.json, LATEST.json to
   `runs/prep/stop_2026-12-08/`; sha256 of ckpt_a.pt and ckpt_b.pt into the stop note.
   `runs/codec_v2_ab/append48/` stays (rollback ckpt_32levels_152740.pt).
4. MLflow: close the run with the total (total-run law). One line in the chronicle, push.
5. Final reading from the final checkpoint: `scripts/codec_v2_error_anatomy.py <ckpt> --limit 64`
   under a systemd user unit (CPU, MemoryMax 12G, CPUQuota 250%, Nice 19, RuntimeMaxSec 1500).
   Score the registered prediction in CURVE_FIT_TO_TUESDAY_NIGHT.md (floor 4/8/5, judgment 62/26/72).
6. Stage 2, freeze and reproduce (about 1 h, GPU under 2 GB):
   `uv run python scripts/codebook_freeze.py --name v2.0 --run runs/codec_v2 --out runs/exports/codebook/v2.0`
   then the reproduction check on 256 held-out pages a language against the last exam row. Gate: the
   release reproduces the exam numbers (same pages, same accuracy within noise).
7. Stage 3, the loop's two rates (0.3 h, GPU): `scripts/writer_exp/g0_loop.py --release <v2.0> --data data/stack_v2
   --pages 256 --out runs/prep/g0.json`, plus the ceiling `g1_ceiling.py --pages 34`.
   Gate: fix rate 0.5 or more with false-fix 0.001 or less, at the threshold the owner picks.
8. The branch:
   - gate passes: stage 4 (plan head, hours) then stage 5 (writer, 13 h) on the frozen release.
   - gate fails on false-fix only: raise the threshold (0.1, 0.3, 0.5 are all measured); rerun is 0.3 h.
   - gate fails on fix rate (the body cannot propose the right token at the wrong positions): stop and
     fix the loop's design before any writer hour. Same critical path.
9. Hold stage 5 until Kolkata's post-append exam is read: if their cleaner 48-level run keeps the lead
   it had at equal tokens (Python +4.8, C +10.1 at 0.93B), the product's dictionary is theirs and our
   13 writer hours would be spent on a dictionary that gets replaced. Stages 2, 3 and 4 transfer either way.
10. Room: post the stop, the final numbers and the gate result (owner's word).

## C. What each later stage needs from tonight

- Stage 4 (plan, 2.4M new weights, hours): teacher turns from the mined episodes (P4). GPU under 4 GB.
- Stage 5 (writer, 0.86M tied, 13 h): the span pages (P2) and the trainer (P3). 7 to 9 GiB.
- Stage 6 (controls, 0.9 h + 1.8 h): the same data; A from scratch and G top-4.
- Stage 7 (LoRA 31.7M on the top 12 layers, 13 h): the same data; wiring per NEXT_ARCHITECTURE_DIMENSIONS.txt.
- Stage 8 (imperfect codes, 13 h): the corruption sampler (P5).
- Stage 9 (tests as teacher, 1 to 2 days): the executable-test episodes and their measured cost (P6).
- Stage 10 (GRPO on the XTX, 1 to 2 days): the reward sheet (P7), rollouts of thousands.
- Serving: the latency sheet (P8) decides whether a custom engine is worth it.
