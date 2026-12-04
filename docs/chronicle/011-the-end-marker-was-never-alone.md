# 011 — the end marker was never alone

## 2026-12-03, 22:00 – 2026-12-04, 09:15 IST

One night, one chain, seven training runs. Six were discarded; the seventh
learned to behave like an agent and not to write one correct edit. The
cause of all six was found in the last hour before dawn, and it was not in
the trainer: in a base model's vocabulary, the token we used to mean "end"
has the same embedding as thousands of tokens nobody ever trained.

| | at 22:00 | at 09:15 |
|---|---|---|
| chain (extract → gate → split → cache → train → alarms → paired exam → verdict) | a 562-line plan | runs unattended, 47 commits before this entry, every stage has executed |
| nib-S tool choice, teacher-forced (majority class 0.776) | nothing trained | 0.81–0.88 |
| nib-S, generating each level from its own output | | tool 0.82, path 0.88, action text **0.04** |
| exam, 23 locked episodes | | nib 0 passed, trunk base 0 passed |
| teacher (glm-5.3-flash) | 206 episodes, 87% pass | 566 distinct episodes, 457 pass (80.7%), 473 pass trajectories = 47% of the 1,000 threshold |
| verified corpus | verifier running since 15:18 (949 at 15:20) | 2,588 / 17,309, **verifier dead from 00:32 to 09:12** |

## The order of the night

The plan followed the standing decree, body first, then head, then harness,
and the ladder ruling: nib-S (4 layers, built 43.3M) proves the plumbing,
nib-L (16 layers, 153.4M) is the v1 default, nib-XL (25 layers, 238.3M)
after. The body is the frozen Qwen2.5-Coder-1.5B **base** trunk; it reads
the harness conversation once per turn and its last-layer states are
cached, so no training step ever runs it. The head ("nib") cross-attends
to those states and decodes the next action as four levels in the trunk's
own vocabulary: tool, path, old text, new text, each closed by an END
marker. A new chain, fed by teacher trajectories, sharing only the
verifier's receipts with the old one (user asked; answer given at 23:0x).

- **22:03–22:30.** TDD: action ↔ levels (1e3e480), the model (4cc5ee6),
  session extractor, 171 episodes → 3,281 turns (9e89f60), supervisor
  with receipts and MLflow per stage (3c1de90), action encoder (6c63317),
  trainer, server, exam runner (764b880). The grammar's parse yield went
  90.3% → 99.76% when the teacher's real shapes were read (multi-edit
  joins, windowed reads, bash timeouts).
- **22:24 — ruling: Dory killed.** LB49 at 25/49, 6 pass = 24% ±9pp; rows
  kept, resumable. Dory stays the future trunk candidate.
- **22:48 — ruling: tracking beats sunk GPU time.** "Kill the current run
  which is using the GPU and then start with the proper tracking." The
  cache died at 1,030 states; MLflow was reorganised into studies
  (`chintak.nib-data/cache/train/alarms/exam/night`, d533a97): an
  experiment is a set of runs you compare, runs are born in place and
  superseded by tag, never moved.
- **23:00 — ruling: the chain self-advances.** "…do the next step next
  step next step until either power goes out or you have on good data
  that it is good." Visibility lives in MLflow and the monitor (:8767),
  not in chat.

## Six runs, six measured causes

| run | start | what it showed | cause, measured | fix |
|---|---|---|---|---|
| 1 unnormalised head | 00:28 | tool top-1 0.37 = majority/2, END never | ‖h‖ 45 at the tool slot, 127 at the END slot; a random CJK token 17.55 against END 17.27 | cosine form, learnable temperature (a1db959) |
| 2 cosine, unbucketed | 00:46 | 0.38, flat | output direction nearly constant; table has a hub: mean-of-normalised-rows norm 0.415, END 0.94 along it | batching first (a26cc6e) |
| 3 cosine, bucketed | 01:28 | early stop at 3,600, 0.36–0.39 | overfit test: END at slot 1 reached 0.00 uncentred | centre the table (319493a) |
| 4 centred | 02:31 | l1_exact 0.27 at step 600 → 0.00 at 800 | ~60% of loss mass was END on corrupted boundary inputs | END weight 0.2, τ ≥ 0.030 (ce327df) |
| 5 END weight | 03:05 | 0.0 → 0.01 → 0.105 → 0.0025 | no positional encoding: slot 0 and slot 1 differed only via a token signal that is 0.5% of the stream | position-in-level embedding (6aededc) |
| 6 + position | 03:15 | **0.69 at step 800**, 0.37 at 1,000 and 1,200 | END's logit 18.2 against bash's 5.1, and one token 0.1 nats above it every time | the marker itself (below) |

Three of those fixes were real and stayed. None of them was the main one.

## The main one

`nib_end_iso.py` measured the trunk's own table. In the **base** model,
`<|im_end|>`, `<|im_start|>`, the box/quad/video specials and thousands of
untrained Thai tokens are the same row: cosine **1.000**. Across the table,
89,409 of 151,936 tokens have a neighbour above 0.5 cosine.

A head tied to that table scores a token by direction. A direction shared
with thousands of rows is a tie: the probability splits, the argmax lands
on an arbitrary twin (`\tTokenNameIdentifier`, every time), and exact
accuracy flips 0 → 0.69 → 0 while the loss keeps falling. The head was
being asked to rank first something that cannot be ranked first.

The nib's marker is now `<|fim_middle|>` (nearest other token 0.434, and
its neighbours are unused specials, not spaces or newlines that actions
are full of). The chat context keeps the chat terminator; the control arm
keeps its own (4afbeb2). Run 7, step 200: tool top-1 0.87, level-1 exact
0.87, level-1 CE 0.64 where every earlier run sat at 4.3.

**Law: before training any head tied to a frozen vocabulary, print the
target tokens' nearest neighbours. "Learned, then lost" with CE still
falling is a tie, not forgetting.**

## Bugs that only running a stage can find

- The cache materialised [T, 151,936] logits and died on CUDA OOM at 22:50;
  the body-only forward (`model.model(...)`) fixed it.
- First training step OOM in the head's backward: chunk 384, buffered
  squared table, smaller batches (b23dd9e).
- Random batches padded to the longest edit, about 5× waste: length-bucketed
  token-budgeted batches, ~1,590 target tokens/s (a26cc6e).
- The parse gate read 0.8926 once and 0.9949 on every retry; unreproducible.
  Hardened, not chased: semantic call equality and one retry (4dd2f9f).
  Gate now 0.9983.
- The alarms stage evaluated a fresh random model (no `--resume`): CE 12.26,
  above uniform. Now takes the checkpoint. Eval above ln V is a wiring alarm.
- The exam stage crashed before its first episode: its MLflow handle was
  named `run` inside a function that also has `run()`.
- The verdict stage carried `lines += [...],`, a one-element tuple, from
  the day it was written and crashed on its first real run at 07:00, after
  a night of training and a three-hour exam. Smoke every stage that has
  never executed, including the report writer.
- The supervisor's per-stage `git commit` failed silently on an ignored
  path for the whole night. Receipts and exam ledgers are tracked now.
- Two `pkill` commands killed their own shell (the pattern was in the
  command line). A kill step is a separate command.

## The teacher died four ways

glm-5.3-flash wrote trajectories through the real Pi Durable harness at
`--rps 1` on four workers. 12-hour ceiling, 07:40, by decree.

1. **22:48–01:07: dead, unlogged.** One worker hit `FileExistsError` (its
   work tree and the verifier's did rmtree-then-mkdir on the same path);
   the other three died with no log at all. About 2.5 hours lost, noticed
   at 02:40. Fix: own work tree `work_traj`, `exist_ok`, a log per window.
2. **02:55 and 03:47: frozen in state `T`.** A setup tool printed
   `Enter PEM pass phrase:`; OpenSSL reads `/dev/tty` directly, the read
   raised SIGTTIN and the worker stopped forever. `< /dev/null` did not
   help. Fix: each worker runs under `setsid -w` with no controlling
   terminal (4e98c8f). `setsid` cuts both ways: closing the window no
   longer kills a worker, so relaunches kill survivors by slice first
   (b994f67).
3. **03:59: crashed.** A dangling build symlink under scikit-learn's
   `build/bdist.linux-x86_64/wheel/` matched `*.py` and failed
   `read_bytes()`. Fix: the whole episode body is skip-not-crash; file
   hashing returns `None` on `OSError` (9488f8a).
4. **06:00 and 06:13: two workers simply ran out** of runnable episodes in
   their slices, well before the ceiling. The teacher was scraping the
   bottom of the verified pool.

At 02:41 a fragment of the GLM key reached the agent transcript while I
inspected a worker's start command. Rotation is the user's call; offered.

Final count at 07:05: 787 episodes attempted, 566 distinct, 457 pass
(80.7%), parse 100%, 17.1 turns per episode, 26.3M input and 2.4M output
tokens. Across all ledgers: 473 passing trajectories.

## The verifier, and the cost of one SIGKILL

The verifier labels episodes by running their real tests. It stopped at
00:32 at 2,588 of 17,309 with rc=137. No kernel or systemd memory kill is
logged. I do not know what sent it, and I cannot rule out one of my own
commands: it died during the first training launch and a watcher restart.

Effect: nothing new was verified for eight and a half hours, while two
teacher workers sat idle for lack of episodes. At the run's own rate (178
episodes per hour, 43% passing) that is about 1,500 verification attempts,
on the order of 350–400 usable episodes after the task-text filters. That
is a larger loss than every teacher outage of the night combined, and it
was found at 03:50 but not acted on until the user asked at 09:09 why the
farming had stopped. Restarted at 09:12 (resumable from receipts).

**Law: the faucet gets a heartbeat too. A pipeline's slowest stage is the
one nobody watches; the teacher's ceiling hid that its supply was cut.**

## The exam: behaviour yes, content no

nib-S trained for 1,804 s, 2,200 steps, and stopped itself: validation CE
bottomed at 2.738 at step 1,600 and rose for three checks while training
loss fell to 1.79. The split is 6,277 actions, about 0.58M target tokens,
92% of them free-text edit levels; the run made about five passes over it.
(I first wrote "13 epochs"; the measured figure is five.)

Paired exam on the 23 locked episodes, same contexts, judged by the
fail-to-pass tests:

| | nib-S (43M head) | trunk with its own LM head |
|---|---|---|
| judge pass | 0 | 0 |
| tool calls | 236 (bash 139, edit 97) in 23 episodes | 0 in 23 episodes |
| episodes with an edit | 20 / 23 | 0 / 23 |
| mean turns | 11.3 | 1.0 |
| parse after episode / clean stop | 1.0 / 1.0 | 1.0 / 1.0 |
| explore before first edit | 1.0 | 1.0 (trivially: one move) |
| bash after the last edit | 0.50 | 0.00 (no edit) |
| mean seconds per episode | 425 | 20 |

What each arm actually wrote. The trunk's head: fifteen times `Done.`
followed by `<|file_sep|><|fim_prefix|>` and a file from the
site-packages tree; eight times prose such as "Sure, I'll start by running
the tests with the given command: …". Teacher-forced on the first action
token over 951 validation turns it scored 0.000 and predicted
`<|repo_name|>` 914 times. The base model was pretrained
fill-in-the-middle and has never seen this action format. That is the
"base failing is the base's issue" case, which is why it is the control.

The nib: a well-formed call every turn, each starting plausible and
degenerating within about forty characters.

```
grep -n "def " django/core/mail.py | head -20; grep -n "def _def _def _def _def ...
edit  django/core/mail/message.py   oldText: 'from django.core.core.core.core import get_fers, ...'   newText: ''
```

On the ten episodes whose event dumps survived (below): bash commands
averaged 2,080 characters because END never came and generation ran to
the 1,024-token cap; 43% were syntactically valid; of 29 edits, the path
existed in the repo 48% of the time (`rich/urls.py` inside a django
episode) and the old text matched the real file **0 of 29**.

Generating each level from its own output, gold context across levels
(`nib_freerun.py`, 120 validation turns):

| level | mean tokens | END emitted within cap | exact | exact, teacher-forced |
|---|---|---|---|---|
| tool | 1.0 | 1.000 | 0.817 | 0.817 |
| path | 1.4 | 1.000 | 0.883 | 0.883 |
| old text | 9.9 | 0.867 | 0.850 (mostly empty by construction) | 0.850 |
| new text | 75.0 | **0.067** | **0.042** | 0.042 |

Short levels generate as well as they are teacher-forced. The long level
does not generate at all: it degenerates into repetition
(`Optional, Optional, Optional, …`).

**Law (F29): teacher-forced accuracy is not generation. A head that must
generate needs one number produced by generating, added the day the head
is written.**

Why the night's training was short, and why that is not good news: the
earlier training studies (`g1c-nib`, `g1b-codec`) ran a median of 5.6 and
5.3 hours (the latest `g1c-nib` run: 16,006 training episodes, 293
minutes); tonight's
median is 41 minutes because only a 43M head over cached states moves
(the 1.5B body is frozen and precomputed), and the run stopped because
0.58M target tokens ran out, not because anything was solved.

Data hygiene, found by reading the targets: the teacher's commands carry
this machine's absolute work-tree paths
(`cd /home/…/runs/func/work/<repo>__<pr> && …`). That is memorisation
homework. Normalise the cwd in the rendered task and the recorded actions
before the next data pass.

## The night the repository was the work tree (F31)

Episode work trees sat inside the Chintak repo with no `.git` of their
own. The nib's bash commands imitate the teacher and include `git stash`
and `git reset`. Run git in a folder without `.git` and it walks up until
it finds one; it found Chintak's. The main reflog shows
`reset: moving to HEAD` sixteen times between 05:00 and 07:00, and
probably three more at 03:18–03:49 when only the teacher ran.

Effect: git replaced the tracked exam ledger under the runner's open
append handle; 13 of 23 nib rows went to an orphaned inode. Recovered from
the runner's stdout lines (without event dumps) and marked
`recovered_from`. The larger risk: any uncommitted edit in Chintak was one
agent command from being stashed or hard-reset. Reproduced on this
session's own patches during the test, restored at once. Stash list empty
and tree clean when checked at 08:28.

Fix (9afaade): every work tree is its own repository (`git init` plus a
base commit, about 2 s, which also makes `git diff` work for the agent),
and `GIT_CEILING_DIRECTORIES` in the harness environment. Verified: a
stash of a tracked file inside a work tree reverts it there and leaves the
main reflog unchanged. Test gotcha: git chdirs into a relative
`--git-dir` and silently resolves the index elsewhere (zero files, rc 0).

**Law: an agent's cwd is a trust boundary. Anything it can run with a
walk-up-to-find-a-repo, dotfile or config rule must find its own instance
before it can find yours.**

## Rulings and corrections of the night

- 22:24 "kill it" (Dory, at 25/49).
- 22:48 "Kill the current run which is using the GPU and then start with
  the proper tracking."
- MLflow organisation law: an experiment is a set of runs you compare;
  runs are born in place, superseded by tag, never moved.
- "is this chain our new chain or the old chain for data?" New chain.
- "causal LM???" — `AutoModelForCausalLM` is a wrapper class; training
  reads the body's hidden states; the LM head appears only in the control
  arm and one diagnostic.
- Dory is the future trunk candidate, never "unused".
- 09:0x "don't play the game of we did a better thing" — the training is
  short because the thing trained is small and the data ran out.
- 09:09 "who told you to stop farming": the user's own 12-hour rule; the
  teacher was restarted to loop until 21:12 and pick up new episodes.
- 09:13 "what did you do to kill GPU training": nothing; nib-L was at
  step 2,200 of 6,000 on the GPU at 100%. The process killed at 00:32 was
  the CPU verifier.

## Numbers at 09:15

| quantity | value |
|---|---|
| nib-S | 4 layers, 43.33M params, 2,200 steps, 1,804 s, best val CE 2.738 |
| teacher-forced, final | tool 0.814, path 0.838, old text 0.221, new text 0.353 |
| corruption alarm (rate 0, trained) | tool 0.816, path 0.886; plan reliance false |
| nib-L (live) | 16 layers, 153.4M, 0.65 steps/s; step 2,200: tool 0.861, path 0.777 |
| data | 10,292 turns, 9,769 cached, parse gate 0.9983, split locked |
| teacher | 810 rows, 566 distinct, 457 pass, 473 pass trajectories |
| verifier | 2,588 / 17,309 verified, running again since 09:12 |
| commits | 47 on `nib-night` before this entry, pushed |
| failures logged | F23–F31 |

## Checklist (state at 09:15)

- [x] Chain runs end to end unattended, receipts and MLflow per stage.
- [x] nib-S learns tool choice above the majority class.
- [x] nib-S runs the harness for whole episodes, every action parses, clean stop.
- [x] Paired behaviour measured against the trunk base (23 episodes).
- [x] Free-running metric exists (`nib_freerun.py`).
- [x] Agent git commands contained (own repo per work tree).
- [ ] One edit whose old text matches the file (0 / 29).
- [ ] Long levels generate to an END (0.067).
- [ ] Normalise absolute sandbox paths in the data; rebuild the cache (~65 min).
- [ ] nib-L: training, exam, verdict (about 13:30).
- [ ] nib-S seed 1.
- [ ] Verifier to the end of the 17,309; diagnose the 00:32 kill.
- [ ] 1,000 passing teacher trajectories (at 473).
- [ ] Hermes-side integration of the nib server: never run inside Hermes.
- [ ] Decisions owed by the user: key rotation; teacher past 21:12 or not.

## What an end user would see, today

A coding agent that takes a task in a repo and runs about eleven steps:
commands that look right for a moment and then repeat themselves, edits to
files that mostly do not exist with empty replacements, then "done". It
fails every task, never crashes, takes about seven minutes per task, most
of it spent running the repo's tests, and uses no API. With the trunk's
own head instead, the agent says "Done." after one turn and does nothing.
Nothing in it is yet better than an ordinary language-model agent, and
the looped, self-correcting decode the design is named for is not built:
the head is a plain left-to-right decoder at present.
