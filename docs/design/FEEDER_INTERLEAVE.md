# Plan: feed the three languages interleaved (Saturday 5 December 2026, 10:30 IST)

Owner's order: plan the execution to the exact diffs, test it, and only stop and resume when the
testing is done. Status of this document: plan, then record of what was done.

## 1. Defect being fixed

`Feeder._stream` takes one whole parquet file at a time (110 to 127 million tokens, about three
hours of training) and queues all its blocks before choosing the next file. The language the model
sees therefore changes every three hours. Measured 10:05: every update since 07:50 is Rust; Python
has not been trained on since about 02:30 (`issues.md` section L).

## 2. Design

| Piece | Now | After |
|---|---|---|
| Producers | one thread, one file at a time | one thread per language; each fetches, tokenizes and appends to its own buffer |
| Next file of a language | `Road.next_stream()` picks the language most below its byte share | `Road.next_file(lang)` for that language; byte ledger kept for information and for the reserve |
| When a producer fetches | when the previous file is fully queued | when its buffer has `lookahead` blocks or fewer left (default 8,192: 23 minutes of Python) |
| Serving | FIFO queue of 65,536 blocks | `get()` pulls from the three buffers: next block from the language furthest below its target share of blocks served so far (largest deficit) |
| A language runs dry | impossible to notice | the others are served; its deficit grows; it catches up by itself when its file arrives; counted in `dry_<lang>` |
| Warm-up after a start | none | up to `warmup_s` (600 s) nothing is served until every language holds one block, so the first update is already mixed |
| Reserve | queue low and no download for 20 minutes | total buffered low and no successful emit for 20 minutes; unchanged otherwise |
| Replacement of a taken reserve file | in the stream thread | in the reserve thread, every poll |
| Road calls | two threads without a lock | all under `road_lock` |
| Resume | replays unfinished files from `first` | same, per language, by that language's thread |

Properties, by construction: with all three buffers non-empty, the share of blocks served deviates
from 50/35/15 by less than one block per language at every moment (largest-deficit scheduling).
Within a language, block order is file order and the file's own shuffled order (deque, one
producer). A block is never dropped: `get` serves what is buffered and returns a partial batch.

Memory: blocks are int32 arrays of 1,024 ids, 4 KB each. Worst case per language at a file
boundary is the lookahead plus one file: Python 104k blocks 425 MB, C 133k 543 MB, Rust 110k
452 MB, about 1.4 GB in total, inside the 40 GB unit (8.05 GB in use now). Tokenization stays
serialized by `tok_lock`, so its transient memory (a few GB for one file) never stacks.

Checkpoint compatibility: `state()` still returns `{"road", "unserved"}` in the same form and
`cfg_hash` does not include the queue, so the new code resumes from the current checkpoint and the
old code resumes from a checkpoint written by the new one. Rollback is `git checkout 39764e8 --
scripts/codec_v2_data.py scripts/codec_v2_train.py tests/test_codec_v2_pipeline.py`, commit,
stop, resume.

## 3. Sites, enumerated with ast-grep at 10:25

| Pattern | Sites |
|---|---|
| `D.Feeder($$$A)` | `codec_v2_train.py:318`, `tests/test_codec_v2_pipeline.py:135`, `:204` |
| `$O.next_stream()` | `codec_v2_data.py:408` (the stream thread), tests 94, 114, 178, 189, 191 |
| `$O.pick_lang()` | `codec_v2_data.py:196`, `:431` |
| `fed.get($$$A)` | trainer 410; tests 140, 148, 210 |
| `fed.resume($$$A)` | trainer 349 |
| `fed.stats()` | trainer 412, 470 |
| `st['queue_blocks']` | trainer 490 |
| `a.queue` | trainer 319, 359 |
| `--queue` literal | trainer 551, tests 169 |
| inside the feeder | `self.q` 6, `self._put(` 1 call, `self.cur` 6, `self.t_stream` 2, `self.replay` 5, `self.last_ok` 3, `self.net_down` 5 |

## 4. Exact hunks

### scripts/codec_v2_data.py

H1. Module docstring, first paragraph: describe three producers and the mixer; "never more than
one file" becomes "at most one file per language". Resume sentence: "on resume each language's
thread produces its own unfinished file again first".

H2. Remove `import queue`.

H3. `Road`: add
```python
    def next_file(self, lang: str) -> str:
        """Next file of one language in its shuffled order (the producer threads, one per language)."""
        p = self._advance(lang)
        self.served[lang] += self.size(lang, p)
        return p
```
and make `next_stream` `lang = self.pick_lang(); return lang, self.next_file(lang)`. Same result
for every existing caller.

H4. `Feeder.__init__`: signature `cap: int = 65536` becomes `lookahead: int = 8192`, plus
`warmup_s: float = 0.0`. State: `self.lookahead`, `self.ready_at = time.time() + warmup_s`,
`self.buf = {l: deque()}`, `self.pulled = {l: 0}`, `self.dry = {l: 0}`, `self.road_lock`,
`self.replay = {l: []}`, `self.last_items = []`. Remove `self.q`, `self.cur`. Threads:
`self.t_stream = {l: Thread(target=self._produce, args=(l,), name=f"stream-{l}")}`.

H5. `start()`: start every producer thread, then the reserve thread.

H6. `_emit`: under `self.lock`, `self.buf[lang].extend((key, i, lang, source, b) for i, b in
enumerate(blocks))`; the `_put` loop is deleted; the log line ends with `buffer {lang} {len}`.

H7. Delete `_put`.

H8. `_replacements`: `take_replacement()` and `pending.pop(0)` under `self.road_lock`.

H9. `_stream` becomes `_produce(self, lang)`: replay `self.replay[lang]` first; wait for disk;
wait while `len(self.buf[lang]) > self.lookahead`; `with self.road_lock: p =
self.road.next_file(lang)`; `_emit(lang, p, "stream")`; errors back off this thread only, logged
with the language name.

H10. `_reserve`: each poll calls `self._replacements()`; `starving = self.buffered() < self.low
and time.time() - self.last_ok > self.net_dead_s`; `take_reserve` calls under `self.road_lock`.

H11. `get(n, timeout)`: up to `n` blocks. Per block, under `self.lock`: `lang = self._due()` (None
while the warm-up holds), pop from `self.buf[lang]`, update the open-file counter and
`self.pulled`. If nothing is available: return what we have, or wait up to `timeout` for the first
block, polling every 0.2 s. Sets `last_lang_counts` and `last_items`. New helpers `buffered()`,
`_warm()`, `_due()`.

H12. `state()` unchanged. `resume(s)`: group `unserved` by language into `self.replay`; log the
same first words, then the count per language.

H13. `stats()`: `queue_blocks` becomes the total buffered; add `buffer_<lang>`, `served_<lang>`
(share of blocks served), `dry_<lang>`.

H14. Class docstring.

H15. Found while testing, older than this change. `_emit` numbered the blocks of a replayed file from
zero and started its consumed count at zero, but the next checkpoint used that count as an index
into the whole file. A first restart on a file was right; a second one cut too early and re-served
the blocks in between (`issues.md` section M: about 74,000 Rust blocks, 18 percent of the tokens so
far). Now the block position is `skip + i`, `produced = skip + len(blocks)` and `consumed` starts
at `skip`, so every count is a position in the file. The restart that installs this change is
checked first: the Rust file finished at 10:41, and the C file's list started at zero.

### scripts/codec_v2_train.py

T1. Line 318 to 320: `cap=a.queue, low=a.low,` becomes `lookahead=a.lookahead, low=a.low, warmup_s=a.warmup,`.
T2. Line 359: `"queue_blocks": a.queue,` becomes `"lookahead_blocks": a.lookahead, "warmup_s": a.warmup,`.
T3. Line 551: `--queue` becomes `--lookahead` (default 8192); add `--mix-warmup` (default 600). The
first draft called it `--warmup`; the ast-grep option count showed two `--warmup`, because the
learning-rate warm-up already owns that name, and it would have passed 500 updates as seconds.
T4. Line 490: `q {st['queue_blocks']}` becomes `buffered {st['queue_blocks']}`.

### tests/test_codec_v2_pipeline.py

S1. Line 136: `cap=8` becomes `lookahead=8`. Line 205: `cap=400` becomes `lookahead=400`.
S2. Line 169: `"--queue", "8"` becomes `"--lookahead", "8", "--warmup", "0"`.
S3. New tests (section 5).

### docs

TRAINING_PIPELINE_V2.md: the queue row. issues.md section L: outcome. progress.md: a dated entry.

## 5. Tests, in order, each must be able to fail

Fakes, CPU, seconds, in `tests/test_codec_v2_pipeline.py`:

| Test | Attacks |
|---|---|
| `test_every_update_is_mixed_and_shares_hold` | the scheduler: 240 blocks in batches of 8; at every prefix, each language within 2 blocks of target times prefix; every batch after the first contains at least two languages; every window of 40 contains all three; `dry_*` all zero |
| `test_each_language_keeps_its_own_order` | FIFO: from `last_items`, per language the file keys never go backwards and block numbers rise within a file; the files of a language appear in `Road.order` sequence |
| `test_resume_replays_exactly_the_unserved_blocks` | resume: feeder B built from A's state serves, per language, exactly A's remaining buffer in order; no (file, block) served twice across A and B |
| `test_a_dry_language_does_not_stop_the_others_and_catches_up` | starvation: Python's fetch fails for the first pulls; C and Rust are served; when Python returns the shares return to 50/35/15 within 2 blocks |
| `test_warmup_waits_for_every_language_once` | warm-up: with Python delayed 1.5 s and `warmup_s=3`, the first batch already holds all three; with `warmup_s=0` and Python dead, the first batch arrives from the others |

Then the existing eight must stay green. One of them changed its wait condition, not its checks:
`test_stream_thread_does_not_stall_when_rust_is_all_reserved` looped until three files had been
streamed; with three producers that happens in milliseconds, before a C or Rust block is served,
so it now loops until all three languages have been served and also asserts three files streamed.

## 5a. What the tests caught, in order

| Run | Found | Where |
|---|---|---|
| 1 | `self.down[lang], self.net_down = True, all(...)`: the right side is evaluated first, so the "all down" flag missed the failing language itself | my code; caught by the existing reserve test |
| 2 | the stall test's wait condition (above) | the test |
| 3 | `dict(defaults, **overrides)` with the same key twice; and a dry-language test that looked at blocks served before Python's 30 second retry | my tests |
| 4 | a resume replays from a relative count: the new feeder served block 0 where the old one held block 60 | old code; H15 |

## 6. Dry run on real data, CPU only, `nice -n 19`, no GPU, no write into the reserve

Real catalog, real Qwen2.5-Coder tokenizer, ctx 1,024. Python and C files come from Hugging Face
(two real downloads); the Rust file is copied from the reserve (read-only) because all 21 Rust
files sit in it. Measures: download and tokenization seconds per file, memory, the mixture of 600
pulled blocks, all three languages inside every window of 40, and a state/resume round trip whose
first blocks are array-equal to the first feeder's remaining buffer.

## 7. Deploy, only after 5 and 6 are green

### 6a. Dry run result, 10:48 to 10:53 IST, real files, 2 cores, 16 GB cap, no GPU

| Measure | Result |
|---|---|
| Files | Python `data-00137` and C `data-00082` downloaded from Hugging Face (48 s and 28 s); Rust `data-00017` copied from the reserve |
| Tokenized | 92,537 + 127,662 + 100,848 blocks (109M, 131M, 109M tokens); one file 50 to 125 s at 2 cores |
| First block | Rust 106 s, C 231 s, Python 336 s: all three inside the 600 s warm-up |
| 600 blocks pulled in batches of 8 | shares 0.500 / 0.350 / 0.150; largest deviation over every prefix 0.75 blocks |
| Every window of 40 | all three languages, 15 of 15; batches of 8 with fewer than two languages 0 of 75 |
| Accounting | produced minus consumed equals the buffer for all three files |
| Resume bookkeeping | restart points 300 / 210 / 90, exactly the blocks served |
| Errors, dry counts, network | 0, 0, up |
| Memory | 5.4 GB held, 7.9 GB peak |

Output: `~/.hermes/cache/scratch/ncm_study/dryrun_mix.out`. The feeder needed no change for this run;
three faults were in the dry-run script itself (project interpreter, scratch folder, copy target).

1. Announce. 2. `scripts/codec_v2_ctl.sh stop` (checkpoint on stop). 3. `scripts/codec_v2_ctl.sh
resume`. 4. Within five minutes verify: the log shows the three producers and "resuming data" per
language; the first update row carries `ce_python`, `ce_c`, `ce_rust` together; `served_*` within
2 points of target after 200 updates; speed within 5 percent of 11,000 tokens a second; `dry_*`
zero; MLflow shows the same run id. 5. Report. Avoid the hourly checkpoint minute (:27).

## 8. Record of the deploy, Saturday 5 December 2026

| Time | Event |
|---|---|
| 10:30 | plan written; hunks applied one by one, parsed after each |
| 10:30 to 10:43 | tests, four runs; 13 of 13 green at 10:43:41 |
| 10:48 to 10:53 | dry run on real files, green (6a) |
| 10:53 | commit `fc5d6da`, pushed to `nib-night` and `main` |
| 10:54:03 | stop; checkpoint slot b, step 51,293, update 1,602, 420,192,256 tokens; one unfinished file (C `data-00116`, restart at block 8,162, a first restart on that file) |
| 10:56:33 | resume |
| 10:58:07 | Rust `data-00018` buffered, 98,517 blocks, a file never trained on |
| 10:59:07 | Python `data-00080` buffered, 91,945 blocks; held-out set: Python 230 pages |
| 11:00:16 | C `data-00116` cut again from block 8,162, 119,785 blocks |
| 11:00:44 | update 1604: `ce_python` 4.443, `ce_c` 4.461, `ce_rust` 4.402; served 0.500 / 0.350 / 0.150; dry 0 / 0 / 0 |
| 11:01:33 | update 1606: 3.818 / 3.750 / 3.978; 10,701 tokens a second; same MLflow run |

Cost: the GPU waited from 10:54:03 to about 11:00:20, 6.3 minutes, about 4 million tokens. The
warm-up itself was 3 min 34 s. Held-out set: Python has 230 pages, all from one file, and fills to
256 with the next Python file; the next Python reading is on new pages and is not comparable with
the 78.5 of 07:48 page for page. One slip: the wait loop after the stop used a bare `python3`
(the owner's rule is `uv run`); it cost two idle minutes and touched nothing.

## 9. Second stop and resume, 11:13 to 11:18: Rust held-out pages replaced, a page no longer counts twice

Owner's decision at 11:08 ("yes", "fix") on the open item of section 8.

| Time | Event |
|---|---|
| 11:09 | found while preparing: a restart offers a file's first held-out pages again and the set takes them again (live Rust set: 255 distinct of 256) |
| 11:10 | `EvalSet.add` skips pages it already holds (hunk H16); both eval tests fail on the old code, pass on the new; 14 of 14 at 11:11:50 |
| 11:09 to 11:12 | 256 Rust pages built offline from the reserve copy of `data-00018` (never repeated): all distinct, none shared with the old set, none among that file's training blocks |
| 11:13:04 | stop; checkpoint slot a, step 52,298, update 1,634, 428,425,216 tokens; restart points Rust 1,206, Python 4,020, C 10,976 |
| 11:13:30 | Rust pages swapped, Python and C byte-identical, backup in `runs/codec_v2/eval_sets/` |
| 11:13:50 | commit `c46f980`, pushed to both branches |
| 11:14:00 | resume; "eval set loaded: python 230, c 256, rust 256" |
| 11:17:33 | all three files re-cut from their restart points; warm-up 3 min 24 s |
| 11:18:15 | update 1636: `ce_python` 4.078, `ce_c` 3.987, `ce_rust` 4.292; Python set still 230 pages after its file offered 26 again |

Cost: about 5 minutes of GPU idle, about 3 million tokens. First Rust reading on the new pages:
the next hourly evaluation, about 12:15.

## 10. The reserve never serves a file that training has finished (owner's order, 11:25 IST)

Owner, verbatim: "Get a new file so that it doesn't get overtrained on one file" and "Stop on the point
where there is a checkpoint and then resume after the fix."

**What was found.** All 21 Rust files sit in the reserve. The replacement rule for a language whose
every file is reserved puts the taken file back, so `data-00000`, fed two and three times today, was in
the reserve again. On an outage of 20 minutes with fewer than 8,192 blocks buffered, the reserve rule
would have taken it: the first reserved file of the language, by name. There is no Rust file outside
the reserve to fetch instead. So the fix is a rule, not a download.

**The rule.** A file is finished when its last block has been served. The reserve skips every finished
file and every file still being served. If every reserve file is one of those, the reserve serves
nothing and training waits for the network.

**Hunks.** R1 `Road.take_reserve(lang, skip)`. R2 `Feeder.finished`, a set of paths. R3 a file lands in
it in `_served` when its last block is served. R4 `_reserve` builds the skip set under the buffer lock,
finished plus open, and passes it to both takes. R5 `state()` carries the list and `resume()` reads it.
R6 `mark_finished(paths)` for the three files finished before the rule existed. T5 the trainer reads
`runs/codec_v2/finished_files.txt`, one path a line, when it exists and logs the count.

**The list for this run.** Python `data-00092`, C `data-00110`, Rust `data-00000`.

**Tests, 17 of 17 in 53 s.** `test_reserve_never_takes_a_file_training_finished` on the Road.
`test_reserve_skips_files_training_finished_on_an_outage`: network down, all six fake files in the
reserve, the first file of each language finished. `test_a_served_file_is_remembered_as_finished`: one
whole Python file served, the list survives a checkpoint. Control: with the skip removed from the first
take, the outage test fails on "the reserve served data/python/data-00000, a file training had finished".

**Rehearsal on the live state, read only** (`reserve_rehearsal.py`, checkpoint a, step 52,298). The
reserve holds 54 Python, 37 C and 21 Rust files. The old rule would take Rust `data-00000`. The new rule
takes `data-00001`, never fed. 19 of 21 Rust files were never fed. With every Rust file finished,
nothing is taken.

**Deploy, the third stop of the day.** Commit `8e42bf3`, pushed to both branches before the stop.

| Time | Event |
|---|---|
| 11:40:23 | stop |
| 11:40:26 | checkpoint slot b, step 54,132, update 1,691, 443,449,344 tokens, saved in 3.0 s; evaluation on stop taken |
| 11:40:46 | trainer has exited |
| 11:40:56 | first resume command was wrong: it named the unit after it had ceased to exist (the unit is transient and lives only as long as the trainer). Nothing happened |
| 11:42:11 | `codec_v2_ctl.sh resume`; log: "finished_files.txt: 3 file(s) are never served from the reserve again" |
| 11:42:22 | three unfinished files produced again first: Python from block 11,356, C from 16,111, Rust from 3,407 |

Cost: 85 seconds of GPU idle, under 1 million tokens, plus the warm-up of about three and a half
minutes.
