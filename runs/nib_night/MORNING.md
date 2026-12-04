# Nib night: notes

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

----------------------------------------

# Nib night: verdict

Round `nib-s.seed0`, written 2026-12-04 09:00. Numbers from receipts only.

| stage | status | key numbers |
|---|---|---|
| extract | done | {"episodes": 469, "turns": 10292, "stop_turns": 469, "skipped_multi": 162, "sessions_missing": 0} |
| parse_yield | done | {"yield": 0.9975, "turns": 10292, "ok": 10266, "not_roundtrip_tool": 5, "tokenizer_roundtrip_fail": 0, "too_long": 21} |
| split | done | {"episodes_total": 232, "exam_episodes": 23, "train_turns": 3918, "exam_turns": 426} |
| cache | done | {"turns": 9769, "cached_now": 2787, "cached_before": 6982, "K": 1024, "max_ctx_tokens": 24000, "tokens_mean": 8529.8, "tokens_max": 24000, "norm_mean": 204.38, "norm_p99": 252.61} |
| train | done | {"layers": 4, "params_m": 43.33, "steps_run": 2200, "init_kl": 5.5698, "best_val_ce": 2.7382, "train_turns": 6277, "val_turns": 705, "top1_l1": 0.8137, "ce_l1": 0.4184, "ent_l1": 0.4618, "top1_l2": 0.8378, "ce_l2": 0.7404, "ent_l2": 1.0617, "top1_l3": 0.221, "ce_l3": 5.3077, "ent_l3": 5.3037, "top1_ |
| alarms | done | {"alarm_plan_reliance": false, "rate0.0_top1_l1": 0.81625, "rate0.0_ce_l1": 0.43259218096733093, "rate0.0_ent_l1": 0.4561332702636719, "rate0.0_top1_l2": 0.8859266328811646, "rate0.0_ce_l2": 0.4972898905724287, "rate0.0_ent_l2": 0.7998639462888241, "rate0.0_top1_l3": 0.3844390526413918, "rate0.0_ce_ |
| exam | done | {} |

## Paired behaviour on the exam (episodes both arms finished)

| column | nib `nib-s.seed0` | trunk base |
|---|---|---|
| n | 23 | 23 |
| pass | 0 | 0 |
| parse_ok | 1.0 | 1.0 |
| clean_stop | 1.0 | 1.0 |
| explore_before_edit | 1.0 | 1.0 |
| verify_after_edit | 0.5 | 0.0 |
| median_turns | 11 | 1 |

Pass counts are the judge's; at this rung they are expected to be 0 on both sides, and the
remaining columns are the measurement: a nib that explores before editing, verifies after
editing and stops cleanly is doing the teacher's behaviour even when its edits are wrong.

## Reading

- nib `nib-s.seed0`: 4 layers, 43.33M params, 2200 steps, trained on 6277 turns.
- Level-1 (tool) teacher-forced top-1 = 0.8137; the majority class (bash) is ~76% of turns, so this
  number only means something above 0.76. Level-2 path 0.8378, level-3 oldText 0.221, level-4 text 0.3533.
- F19 zero-task delta = 0.3775 (fraction of turns whose tool prediction changes when the trunk
  states are zeroed; below 0.05 means the nib ignores the episode). Corruption alarm = False.
- Exam on 23 held-out episodes: nib pass = 0, base (trunk, own LM head) pass = 0; nib parse_ok = 10.
- nib-S is the plumbing proof: failing a criterion means graft or data, not size. nib-L is the scale step after it.

## Teacher behaviour

Most teacher turns are bash exploration; the nib imitates that distribution and cannot exceed the
teacher's judge pass rate by SFT alone.

## MLflow

chintak.nib-data / nib-cache / nib-train / nib-alarms / nib-exam / nib-night.
