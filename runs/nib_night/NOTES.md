## Read this first (written live during the night, newest at the bottom of each section)

**Bad news.**
1. The teacher (glm-5.3-flash, 4 workers) was DEAD from about 22:48 to 02:41. One worker crashed on a
   work-directory race with the verifier; the other three died unlogged. About 2.5 h of the 12-h window
   were lost, roughly 200 episodes short of the ~880 projection. Relaunched 02:41 with its own work tree,
   per-worker logs and a 07:40 timeout. Check `wc -l results/corpus_traj_c*.jsonl` for the real count.
2. A fragment of the GLM key (first 6 and last 4 characters) was printed into the agent transcript at
   02:41 while inspecting a worker's start command. Nothing was sent anywhere; rotate the key if you
   consider that sensitive. The key itself was never written to any file.
3. Five nib training runs were discarded before the sixth worked. Every one is kept: `runs/nib_night/prefix-*`
   and MLflow runs tagged `superseded` with the reason. Details in `docs/research/FAILURE_LOG.md` F23-F28.
4. The verifier (`verify_full`) ended with rc=137 (killed) at 2,588/17,309. Not yet diagnosed.

**Why the first five runs could not learn (each one measured, not guessed).**
- The tied head was an unnormalised distance over 151,936 embeddings: at ||h|| = 127 random CJK tokens beat END
  by 0.3 nats. Fixed: cosine form (a1db959).
- The table has a hub (mean-direction norm 0.415). Fixed: centre the table (319493a). Overfit test: END at
  position 1 reached 0.00 uncentred, 0.81-1.00 centred.
- The nib had no positional encoding, so level-1 slot 0 (tool) and slot 1 (END) differed only via a token
  signal that is 0.5% of the residual stream. Fixed: position-in-level embedding (6aededc).
- THE MAIN ONE: the end marker was `<|im_end|>`, which in the BASE trunk's table has cosine 1.000 with
  thousands of untrained tokens (chat specials, Thai). A tied head can never rank it first uniquely; the
  argmax flipped between END and a duplicate every 200 steps (l1_exact 0.0 -> 0.69 -> 0.0). Fixed: the nib's
  own marker is `<|fim_middle|>` (nearest other token 0.434) (4afbeb2). After this, step 200: tool top-1 0.87,
  level-1 exact 0.87, level-1 CE 0.64 (was 4.3).

**Chain bugs found because the stages ran.** Alarms evaluated a fresh random model (no `--resume`); the exam
stage crashed on a shadowed `run` before its first episode; a nib server was left holding the GPU. All fixed
(319493a) and the exam path smoke-tested on GPU with 2 episodes.

**Where things are.** Live monitor http://localhost:8767; MLflow http://localhost:5020 (studies
`chintak.nib-data/cache/train/alarms/exam/night`, live run `live.<date>`). Receipts in `runs/nib_night/rounds/`,
checkpoints `runs/nib_night/<round>/ckpt.pt`, exam ledgers `results/<round>_exam.jsonl` and
`results/trunk_base_exam.jsonl`.

**Teacher, continued (03:55).** One relaunched worker froze twice on an `Enter PEM pass phrase:` prompt
(OpenSSL reads /dev/tty; the read SIGTTIN-stopped the process). All four workers now run as generated
scripts under `setsid -w` with no controlling terminal (`runs/corpus_worker_c<i>.sh`, commit 4e98c8f).
Rows at 03:50: c0 115, c1 152, c2 166, c3 170 (603 total; includes non-pass rows). Ceiling 07:40.

**Live training (the sixth attempt, 03:36).** Step 1,200: tool top-1 0.87, level-1 exact 0.87, path level
0.75, text level 0.28, overall CE 3.18. Then alarms, paired exam vs the trunk-base arm, verdict, nib-L.
