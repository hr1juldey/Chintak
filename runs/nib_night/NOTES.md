## Plain status, Dec 4, 13:50 (short, for a quick read)

**Running now.** The exam of the codebook head, started 13:44 on the GPU: 23 held-out tasks, one test episode
first, then all 23. Teacher and verifier are still running.

**Training result (13:39).** The run stopped by itself at step 4,500 of 6,000 (the score on unseen conversations
had not improved for three checks). Next codebook entry right, on unseen conversations: about 20 of 100 for the
new text and about 20 of 100 for the old text (it started at 0.5 of 100). Tool and file come from last night's
model and are unchanged (84 and 83 of 100).

**What it writes on its own (real sample, step 4,500).** Tool and file right: `read`, then
`edit 'lib/matplotlib/axes/_axes.py'`. Text: `offsetsuspoffset;;limitlimit`. The text is still junk.

**Found on the way.** 1. The training's self-test drew a different random 150 conversations every time, so two
scores of the same model differed by up to 0.67. Fixed for the next run: one fixed set, and the best weights are
now kept in their own file (`ckpt_best.pt`). 2. An edit with an empty "old text" was answered with
"replaced 0 block(s)", a success message for nothing. Fixed and tested before the exam.

**Next.** Exam, then the comparison table with samples, then the fair normal baseline overnight.

## Plain status, Dec 4, 13:05 (short, for a quick read)

**Running now.** The codebook head. Training started 12:44 on the GPU (6,000 steps, about 1 h 15); step 900 at
13:00. Teacher and verifier are running. The verifier was killed again at 11:39 (second time, cause still
unknown) and restarted 11:59. Live curves: http://localhost:5020 (experiment "train", run "train.cd-l6.seed0").

**What changed since 11:06.** L's test was stopped (your order: build first, tests later); L itself is saved.
The text part of the head now goes through the codebook (codec_v1). Tool and path are kept exactly as last
night's trained model produced them. The text part is a separate small model (6 layers) on top of it.

**What is true now, in plain words.**
1. One model for everything was tried three times. Each time it forgot which tool to call after 400 steps.
   So the text part was split off. Tool calling can no longer be damaged by it.
2. The text part is learning, slowly. At step 900 it gets about 8 of 100 codebook entries right when it has
   to write on its own. What it writes is still junk (for example `////test////test Files Files`).
3. The codebook itself gives back the teacher's text exactly in 3 of 4 cases for code, but only 1 of 4 for
   shell commands. That is a ceiling no training can pass.

**What next.** Training ends about 14:00. Then the exam on the 23 held-out tasks, then the comparison table
with real samples. Then the fair normal baseline (same trunk, same data, standard fine-tune) overnight.

## Plain status, Dec 4, 10:30 (short, for a quick read)

**Running now.** The bigger head (nib-L, 153M) is training: step 4,350 of 6,000, ends about 11:15. Its checkpoint
is saved (10:21). It is left alone until it finishes (user's order: "let the L get trained to a safe point").
Then, automatic: L's exam on the 23 held-out tasks (about 2.5 h), then the verdict rewrites MORNING.md, about 13:30.
Teacher and verifier are running: 519 episodes passed by the teacher so far; verifier at 2,914 of 17,309.

**What is true today, in plain words.**
1. The pipeline works end to end without a person: data, train, exam, verdict.
2. The small head (S) acts like an agent (about 11 steps, well-formed calls) but the content is junk: 0 of 23 tasks solved.
3. The "normal head" shown against it was the raw base model, never trained on this format. That comparison was
   unfair. A fair one (same trunk, same data, standard fine-tune: `scripts/ar_sft.py`) is written, not yet run.
4. The codebook from last week (`models/codec_v1.pt`, trained on the Stack) exists and works. Real code survives
   the round trip 75-80% of the time, file paths 57%, the teacher's bash commands 26% (they are full of absolute
   paths). The night's head did not use it. Using it for the text levels is the proposed fix; it waits for a go.

**What Dec 5 will show.** Measured numbers for S and L, the normal-versus-NCM comparison (if the baseline runs
tonight), real sample behaviours (`SAMPLES.md`), the codebook measurement, and the next plan. It will NOT show a
working coding agent: nothing passes the tests yet.

**What the user needs to do.** Nothing now.

**GPU after L's exam (about 13:30).** Run the normal baseline overnight (estimate 5 h), then the chain's next
round (nib-S seed 1). Stated to the user at 10:00; change it if he says so.

## Read this first (written live during the night)

**Teacher (glm-5.3-flash, 4 workers, window 19:40 Dec 3 to 07:40 Dec 4).** 473 pass trajectories exist,
47% of the ~1,000-pass SFT threshold. 787 episodes attempted (usage files), 566 distinct in the four
ledgers: 457 pass = 80.7%, parse_ok 100%, 17.1 turns per episode, 26.3M input / 2.4M output tokens.
Of the 982 eligible verified episodes, 60% were attempted. About 4 h of worker time were lost (below).

**Bad news.**
1. The teacher was DEAD from about 22:48 to 02:41 (one worker killed by a work-dir race with the verifier,
   three died unlogged), one worker froze twice on a passphrase prompt (02:55, 03:47), one crashed on a
   dangling build symlink (03:59). All four causes are fixed: own work tree, per-worker logs, `setsid`
   with no terminal, episode body is skip-not-crash. The 07:40 ceiling stopped the workers.
2. A fragment of the GLM key (first 6 and last 4 characters) was printed into the agent transcript at
   02:41 while inspecting a worker's start command. Nothing was sent anywhere; rotate the key if you
   consider that sensitive. The key itself was never written to any file.
3. AGENT GIT COMMANDS REACHED THIS REPOSITORY (F31). Episode work trees had no `.git` and sit inside
   Chintak, so a `git stash` / `git reset` run by the nib (learned from the teacher's bash style) operated
   on the MAIN repo. Effect: 13 of 23 nib-arm exam ledger rows were lost from the file (recovered from the
   runner's stdout, without event dumps); uncommitted edits were one command away from being wiped
   (demonstrated on this session's own patches during the test). Fixed in 9afaade: each work tree is its
   own git repo plus `GIT_CEILING_DIRECTORIES`; verified that an inner stash no longer touches Chintak.
   Worth checking `git status` / `git stash list` once for anything you had uncommitted overnight.
4. Six nib training runs were discarded before the seventh worked. All kept: `runs/nib_night/prefix-*`
   and MLflow runs tagged `superseded` with the reason. `docs/research/FAILURE_LOG.md` F23-F31.
5. The verifier (`verify_full`) ended with rc=137 (killed) at 2,588/17,309. Not yet diagnosed.
6. The nib passes nothing. Exam: nib 0/23, trunk base 0/23. The nib's behaviour is right and its content
   is wrong: it explores, edits, verifies and stops cleanly, and writes garbage (see the paired table).

**Why the first five runs could not learn (each one measured, not guessed).**
- Unnormalised tied-distance head: at ||h|| = 127 random CJK tokens beat END by 0.3 nats. Fixed: cosine form.
- Embedding hub (mean-direction norm 0.415, END 0.94 along it). Fixed: centre the table (overfit test 0.00 -> 1.00).
- No positional encoding: tool and END slots differed only via a token signal that is 0.5% of the stream.
  Fixed: position-in-level embedding.
- THE MAIN ONE: the end marker `<|im_end|>` has cosine 1.000 with thousands of untrained tokens in the BASE
  trunk's table, so a tied head can never rank it first; exact accuracy flipped 0.0 -> 0.69 -> 0.0 every
  200 steps. Fixed: the nib's own marker `<|fim_middle|>` (nearest other token 0.434), 4afbeb2.

**Seventh run (nib-S, 4 layers, 43M).** Early-stopped at step 2,200 (best validation CE 2.738 at 1,600;
train loss 1.79; about 5 passes over 6,277 actions = 0.58M target tokens, 92% of them free-text edit levels; validation CE
then rose for three checks while training loss kept falling). Teacher-forced: tool top-1 0.82-0.88,
level-1 exact 0.82-0.88, path 0.84, anchor 0.22, text 0.35. These numbers condition on the gold prefix;
in the harness the nib conditions on its own output, so they overstate generation (F29).

**Chain bugs found because the stages ran.** Alarms evaluated a fresh random model; the exam stage crashed
on a shadowed `run`; a nib server was left holding the GPU; the verdict stage had a trailing-comma tuple
from the day it was written (never executed until 07:00); per-stage git commits silently failed on an
ignored path. All fixed. Receipts and exam ledgers are now tracked in git.

**Where things are.** Monitor http://localhost:8767; MLflow http://localhost:5020 (studies
`chintak.nib-data/cache/train/alarms/exam/night`). Receipts `runs/nib_night/rounds/<round>/`, checkpoints
`runs/nib_night/<round>/ckpt.pt`, ledgers `results/<round>_exam.jsonl` and `results/trunk_base_exam.jsonl`.
Next rounds queued in the supervisor: nib-L (16 layers, 153M) then nib-S seed 1.

**Free-running metric (07:05, `nib_freerun.py`, 120 validation turns, each level generated from the nib's
OWN output with gold context).** Tool level: END 1.00, exact 0.82 (teacher-forced 0.82). Path level: END 1.00,
exact 0.88. Anchor level: END 0.87, exact 0.85 (mostly empty by construction). Action text (mean 75 tokens):
END within cap 0.07, exact 0.04, prefix right 0.08, degeneration into repetition (`Optional, Optional, ...`).
Short levels generate as well as they are teacher-forced; long levels do not. This is the size-and-data gap.

**Data hygiene finding.** Teacher commands contain this machine's absolute work-tree paths
(`cd /home/.../Chintak/runs/func/work/<repo>__<pr> && ...`): the data asks the nib to memorise sandbox paths
per episode. Normalise the cwd in the rendered task and the recorded commands (e.g. `/repo`) before the next
data pass; it should buy real capacity for content.

**09:12, after the user asked why the farming had stopped.** The teacher's 07:40 stop was the user's own
12-hour rule. It is running again (4 workers, loop until 21:12, picks up newly verified episodes). The real
loss of the night was the VERIFIER: killed at 00:32 (rc=137, cause unknown, possibly one of my commands),
restarted 09:12 from 2,588/17,309. At its own rate that is about 350-400 usable episodes never created.
Full account: `docs/chronicle/011-the-end-marker-was-never-alone.md`.

- 16:13 KILLED BY USER ORDER ("kill", "start nothing"): exam nib-codes.cd-l6.seed0 stopped at 9/23 rows, 0 solved (results file keeps the 9 rows); ar-sft chain killed while still waiting (never started training); exam server killed; GPU empty. Also removed: 34 leftover live_apps test servers from dead verifier runs, the old continuous_pipeline loop (was waiting for 21,636 episodes that will never come). Nothing restarted.
- 16:14 also, same order: reboot guard DISARMED (cron @reboot reboot_guard.sh would have restarted continuous_pipeline, nib_night supervisor = API teacher, pl007, MLflow after the next power cut; crontab backup in ~/.hermes/cache/scratch/crontab-backup-2026-12-04-1620.txt). Hermes cron oss-contribution-daily-sweep (API) paused. Left running: mlflow5020 UI, nib_monitor page. Exam final: 9/23, 0 solved.
