# Tuesday night: the stop, the reading, the hand-over

Written 2026-12-06 23:55 IST, before the event. Owner: stop Tuesday night (2026-12-08) "when everything is
over-trained to its loudest and best"; it "might saturate within 24 hours"; "those are my hopes, not true".
The stop itself needs the owner's word (standing resume-gate law). Nothing here changes training.

## A. From now to the stop (no training change)

1. Read progress only through the standing tool, hourly or on request:
   `uv run python scripts/codec_v2_progress.py --hours seg --bucket 30 --exams 8`
   The PROJECTION section carries both readings; the last-pair ratio is the falsifier to watch.
2. Saturation rule S1 (exam): hourly error ratio x0.98 or more in all three languages, four hourly exams
   in a row. Met -> say so the same hour, in chat and in the room. Rule and reasons:
   `docs/research/CURVE_FIT_TO_TUESDAY_NIGHT.md`, section 5.
3. Watchers alive as cron lines (`crontab -l`): nurse */5 and @reboot, heartbeat */15, mlflow_clock */5,
   night watchdog */5; services `codec_v2_live` and `codec_v2_mlflow` active. Data reserve about 20 GB
   (`data/reserve_gb` in results.jsonl). VRAM ceiling 11 GB (now 8.33 GB). No experiment, no resume, no test
   loop on this machine meanwhile.
4. Known and left alone: C's exact pages sat at 15/256 for six exams (17:22 to 22:24) before moving to 18; the
   names floor (section 6 of the curve doc) is unknown until the curve shows it.

## B. At the stop (only after the owner's word)

1. Record the last line before touching anything: time, step, tokens, update, VRAM, from the tool's NOW block.
2. Keep the evidence: copy `runs/codec_v2/results.jsonl`, `config.json` (hash 1ac3c1ec3c40), `overrides.json`,
   `LATEST.json`; sha256 of both rolling checkpoints (`ckpt_a.pt`, `ckpt_b.pt`) into the stop note.
   `runs/codec_v2_ab/append48/` stays as it is (rollback `ckpt_32levels_152740.pt`, sha cbb08a91...).
3. MLflow: close the run with the total (total-run law), one line in the chronicle, push.
4. The last reading, all from the final checkpoint:
   a. exam numbers: the tool's page (last EXAMS row);
   b. names-forgiven and exact pages: `uv run python scripts/codec_v2_error_anatomy.py <ckpt> --limit 64`
      under a systemd user unit, CPU only, MemoryMax 12G, CPUQuota 250%, Nice 19, RuntimeMaxSec 1500
      (the unit that ran 21:52 on 12-06 is the template);
   c. samples: `--from-errors ... --show 3 --lines 24` into the samples doc, no model pass.
5. Write the final row into `docs/research/CURVE_FIT_TO_TUESDAY_NIGHT.md`; score the registered prediction
   against it (floor 4/8/5, judgment 62/26/72, ceiling 98/54/99 percent exact); say which reading won.

## C. After the stop, in the owner's order (none of it started before his word)

1. Exact reproduction first: read the final errors (names against structure) and choose among the six
   writer-side fixes already written down (span-only write, cross-file context, C-arm, unsure names through
   the body's output layer, grammar constraints, check-and-repair).
2. Then: train the early short-circuit checkout from the whole codebook. To measure before designing it:
   which level carries each remaining wrong code (the stored error records are the source).
3. Then: the body. Plan of record in `docs/research/HYBRIDAGENT_VS_NCM.md`, section 9: hybrid agent,
   NCM head + looping + diffusion head; diffusion or autoregressive writing decided later.

## D. Words awaited from the owner (unchanged)

`confirm` (quantizer loss formula), `tell` (C-arm note to Kolkata), `mirror` / `tell` / nothing (Kolkata's
nib-night clone), `cron` (hourly exam line in the room), `rescore` (frozen-body rescore of wrong positions).
