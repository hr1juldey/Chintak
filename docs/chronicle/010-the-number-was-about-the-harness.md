# 010 — the number was about the harness

## 2026-12-03, 13:43–17:50 IST

Three models, three zeros, and none of the zeros was the model.

| model | how it was measured | result | what the number actually measured |
|---|---|---|---|
| Dory 1.0 4B | text in, fragment out, no tools, issue = merge title | 0/49 | our prompt (69% state no problem), our `strip_fences` deleting indentation, and a format with no second look |
| bonsai-2:9b | my hand-rolled harness | 0/5 | the look-alike harness (edit rejected on a non-unique match, budget gone) |
| bonsai-2:9b | the real Pi Durable harness, same five episodes | **1/5** | the model: read, edit, run, re-read, edit again, 16 tests green in 51 s |
| inkling-2-mini 26b | the real harness, Ollama loader | 0/5, invalid | the loader: every request landed in a reload and came back empty |

The lesson cost a day and has a law attached: **a reference model goes
through the exact harness the head will be measured in before any
number is read.** Text-in probes tell you whether a model can write a
fix; the harness tells you whether it can *find* one. gemma4 and
bonsai both wrote the gold fix for click#1551 when handed the described
bug; only the harness run showed that bonsai can get there on its own,
once in five.

## Three glues, three defects, one pattern

Each adapter between a model and the harness failed in its own way
today, and each failure looked like a model failure from the outside:

1. `strip_fences` in the fragment generator called `.strip()` on the
   model's code and deleted the first line's indentation. Raw output was
   correct; the "94% unspliceable" was ours (fixed 9584ef9).
2. The Dory adapter served HTTP/1.0. The harness reuses connections;
   the second turn's request hit a closed socket, retries are off by
   design, and the episode ended at 0.0 s with an empty message.
   `protocol_version = "HTTP/1.1"` plus `Connection: close` on SSE.
3. The Dory adapter passed OpenAI tool-call `arguments` (a JSON string)
   into Dory's template, which iterates it as a mapping
   (`Can only get item pairs from a mapping`). The handler died
   mid-conversation. Normalized to dicts before the template; the
   handler now returns a JSON 500 instead of dropping the connection.

The pattern: **empty output is never a model verdict.** Every empty
answer today was a request that never reached the model (the
`done_reason: load` trap at 15:55, the closed socket at 17:44, the dead
handler at 17:46). The adapter now logs every call with token counts
and seconds, so "the model returned nothing" and "nothing asked the
model" are distinguishable in one line.

## What the harness showed about the models

- **bonsai-2:9b** (9B, Q2, 3.2 GB, 100% GPU): described bug, 11 turns,
  51.1 s, PASS. Undescribed bug (title only): a wrong one-line guess.
  Turn latency median 2 s, first turn 4.9 s.
- **Dory 1.0 4B** (BF16, 8.3 GB on GPU, ~10–15 tok/s): follows the
  procedure when the template is fed correctly; runs the failing test
  first, reads the region, then edits. Its reasoning is written as
  visible content before each call (the template has no hidden
  thinking channel at this setting). Result on the five: see the table
  in 009, section 17:48.
- **gemma4:31b**: gold fix verbatim when told; 34 of 60 layers on CPU;
  rejected. **inkling-2-mini**: 19 GB against a 12 GB card; the layout
  that serves keeps 24 of 49 layers on CPU; rejected as out of reach.
- **pl006 (our head)**: 0 of 15 samples parse as code. This is the
  only zero today that is a training failure, and it is the one the
  campaign owns.

## What this says to train, and how

The harness defines the interface; the corpus supplies the targets;
the judge supplies the reward. In that order:

1. **Targets in the harness's own format.** The Pi `edit` tool is an
   exact, unique old-text to new-text replacement. Train the model to
   emit that: a search/replace block given (problem statement, failing
   test, file region). Gold diffs materialized from the bare cache
   (`scripts/materialize_gold_diffs.py`, 1,405 so far, 1,304 empties
   to diagnose) are the targets. No fragment splicing, no whole files.
2. **Teacher trajectories.** bonsai passing click#1551 is a
   demonstration of the loop: read test, run, read region, edit, run.
   The SQLite sessions already persist every turn. Run bonsai (and
   Dory) over the described episodes, keep the passing trajectories,
   and train the trunk on the tool-call sequence. Rejection sampling,
   not invention: the head learns trajectories that passed the judge.
3. **Supervised first, in the trunk's own tool-call format** (Qwen
   Hermes-style JSON, which Ollama already parses), so the fine-tuned
   trunk serves through the same OpenAI-compatible path with no adapter.
   LoRA on the 1.5B coder trunk (or full fine-tune; 1.5B fits in 12 GB
   with gradient checkpointing). One epoch over 17k diffs plus a few
   hundred trajectories is minutes, not hours; the loss is not the
   metric, the harness is.
4. **Sequence-level reward only after the supervised model parses and
   passes something.** Reward = judge verdict on the load-bearing set
   (49 now, growing as the verifier runs). Episodes with the head are
   5–10 s; a 160-episode, 3-seed paired evaluation is 1–1.5 GPU-hours
   per checkpoint. The ladder law applies: promote only if it beats
   the previous rung on the paired measurement.
5. **Problem statements are a corpus task, not a model task.** 69% of
   the load-bearing arena episodes state no problem. PR bodies from the
   GitHub cache, else the failing test's source as the spec. A model
   cannot be trained or judged on a merge title.

## Checklist (exit condition on each line)

- [x] Dory × Pi Durable on the 5 described episodes (same runner as bonsai).
- [ ] Dory × Pi Durable on all 49 load-bearing (running; the reference number).
- [ ] Dory text-mode rerun with real problem statements + the strip fix.
- [ ] Problem statements for the title-only episodes (corpus + arena).
- [ ] Gold diffs: diagnose the 1,304 empties; re-run as the cache grows.
- [ ] Canvas gap: classify the 2,884 missing (owner, 404, path).
- [ ] Teacher trajectories: Dory over all described episodes; keep PASS.
- [ ] pl007-A: SFT on search/replace blocks + trajectories, Qwen tool-call format.
- [ ] Serve pl007-A through Ollama or the adapter; verify tool calls parse.
- [ ] Evaluate pl007-A in the harness on the 5, then the 49, then the 160 paired.
- [ ] Decision memo: ladder rung 1 verdict.

## 17:58 — ruling: Dory is the reference

User ruling: keep to Dory; drop bonsai, it is ternary. Dory's click#1551
PASS (6 turns, 175 s, one read, one correct edit, 16 tests green) is the
number the head is measured against, and Dory's passing trajectories
are the teacher set. bonsai's 1/5 stays in the record as the first
honest harness number; it is no longer a reference. Inkling is out of
reach on this card (19 GB against 12 GB; the serving layout kept 24 of
49 layers on CPU).
