# Plan: 48 levels on the trained weights, with the fine pull at 20

Owner's order, Sunday 2026-12-06, 14:44: "You resume the training only with all the upgrades tested and applied.
Before that, you don't start. You plan, test everything and go up to 48 levels with that fine pull, then you go
forward."

Standing law for a change to the trainer (5 December): read everything, write the plan with exact hunks, apply one
by one with a parse check, tests with fakes first (every new test must be able to fail), dry run on real data on the
processor under nice 19 with no GPU and no write into the reserve, commit, and only when all of that is green ONE
stop plus resume; check the checkpoint between stop and resume; report at every step.

## 0. What was read before this plan (14:48 to 15:00)

- `scripts/codec_v2_train.py`: `FULL` and `TINY` tables, `geo`, `build`, the checkpoint class `CK`, `load_overrides`,
  `apply_overrides`, the start of `run` (the config hash check, model build, optimizer, resume), `evaluate`, the save,
  `main`. Fact: the trainer's model shape comes from the `FULL` table in the script; the run's `config.json` is an
  output the trainer writes, not an input.
- `reference/ncm/models/quant.py`: `PhiNonShared` (mixers addressed by the nearest tick), `kmeans_init_level`, the
  restart of dead codes, `_apply_quant_resi`, the whole update loop.
- `scripts/codec_v2_ab.py` (the test harness): `make_opt`, `apply_arm`, `run_exam`, its arguments, where it reads the
  config. `scripts/pull_shares.py`. `scripts/codec_v2_ctl.sh`, `scripts/codec_v2_launch.sh` (the nurse).
- The live checkpoint, read only: `cfg_hash c396b12ded84`, 356 model tensors, optimizer 85 decay + 143 no-decay
  entries, dictionaries are not trainable (so not in the optimizer), restart threshold 0 (no dead code reset in this
  run), decay 0.99, epsilon 1e-5. Counters of the fine levels: level 32 median 0.29, mean 2.00, 1011 of 4096 codes
  below 0.1.

Facts that decide the design:

1. The trainer refuses a checkpoint whose config hash differs from the one it computes (`run`, first lines). The
   converted checkpoint must carry the new hash.
2. Dictionaries are updated by moving average and are not trainable: the optimizer state carries over untouched.
   The extended model must have exactly the same trainable parameters, by name and order.
3. A mixer is chosen by `at = level / (number of levels - 1)` and the nearest tick. With 48 levels the ticks move,
   so a trained mixer would be asked at a place it never saw. The 32 trained mixers must keep their own levels and
   the 16 new levels get no mixer (that is what was measured today: plus 16 levels, 91.8 / 92.0 / 94.6).
4. A level with no moving average history explodes in its first steps (the codebook's formula divides by a counter
   that starts at 0). The codebook's own starter `kmeans_init_level` sets counter 1.0 and average = centre: stable.
   This tool uses that starter.
5. The pull of a level is `commit x share x number of levels`. For 48 levels with levels 1 to 24 at pull 10 and
   levels 25 to 48 at pull 20: commit 15, shares 10/720 (24 of them) and 20/720 (24 of them), sum 1.

## 1. Hunks

### A. `scripts/codec_v2_train.py`

A1. `FULL` gets one key: `extra_full_levels=16`. `TINY` unchanged.

A2. New function next to `geo`:
```python
def levels_of(c: dict) -> list[int]:
    """The ladder: the geometric one of K steps up to the context, then `extra_full_levels` more at full resolution
    (owner's order of 6 December 2026: 16 on top of the trained 32)."""
    x = c.get("extra_full_levels", 0)
    if not (isinstance(x, int) and not isinstance(x, bool) and x >= 0):
        raise SystemExit(f"extra_full_levels must be a whole number of 0 or more, got {x!r}")
    return geo(c["K"], c["ctx"]) + [c["ctx"]] * x
```

A3. New class:
```python
class MixersByLevel(nn.ModuleList):
    """Level mixers addressed by level, not by the nearest tick. Built from the trained mixers of a model, in order;
    every level after them gets no mixer at all. With levels appended the trained mixers keep serving exactly their
    own levels, as if nothing had been added."""
    def __getitem__(self, at_from_0_to_1):
        return nn.ModuleList.__getitem__(self, int(round(float(at_from_0_to_1) * (len(self) - 1))))
```

A4. `build`: `levels = levels_of(c)` instead of `geo(c["K"], c["ctx"])`; before returning, if the config asks for
extra levels, replace the mixer list:
```python
    extra = int(c.get("extra_full_levels", 0))
    if extra:
        model.vq.quant_resi = MixersByLevel(list(model.vq.quant_resi)[:len(levels) - extra], len(levels))
```

A5. New function, and `run` uses it (same formula, one definition):
```python
def config_hash(c: dict, seed: int) -> str:
    """The model identity a checkpoint carries: the model dict, the seed, the data mixture."""
    return hashlib.sha1(json.dumps({**c, "seed": seed, "mixture": D.TARGET, "packed": D.PACKED_FRACTION},
                                   sort_keys=True).encode()).hexdigest()[:12]
```

A6. The three places that print or store the ladder (`tr.params`, the run's `config.json`, the start line) use
`levels_of(c)` instead of `geo(c["K"], c["ctx"])`.

### B. `scripts/pull_shares.py`

`fine_extra(extra, total=10.0, levels=LEVELS, fine=FINE)` and `forces(shares, total, levels=None)` (None = the
length of the list). `main` also writes `weights_fine20_48.json`: 48 levels, the last 24 fine, commit 15. The two
files of the 6 December test keep their bytes (their hash is asserted by a test).

### C. `scripts/codec_v2_ab.py`

One optional argument `--config`: the run config to build from (default: `runs/codec_v2/config.json`, as before).

### D. New `scripts/codec_v2_append.py` (the tool)

1. Builds the old model from the config without the extra levels, loads the checkpoint into it strictly.
2. Builds the new model from the new config. Copies every old tensor into it by name, shape checked.
3. Fits the new levels one after the other on real pool pages (200 a language, rows 2000 on, never the exam pages):
   the residual after the old levels, `kmeans_init_level` for the new level, quantize, next level.
4. Carries the rest of the checkpoint untouched; writes the new config hash and a note of what was done.
5. Saves to a staging path, never into `runs/codec_v2`.
6. Proves the copy on real pages: every old tensor equal bit for bit; the old ladder of the new model gives the same
   tokens right as the old model; reports tokens right per language before and after.

### E. Tests (first, and each must be able to fail): `tests/test_codec_v2_append.py`, additions to
`tests/test_codec_v2_blend.py`

1. `levels_of(TINY)` is the old ladder; with 3 extra levels the ladder ends with three 64s; a negative or fractional
   value is refused.
2. The extended tiny model builds, runs forward and backward, has 10 levels.
3. The trainable parameters of the extended model are the same names in the same order as the plain model.
4. Mixer i is served to level i; an appended level gets an identity module and `_apply_quant_resi` leaves its input.
5. After copying a plain tiny model's weights into the extended one, the first 7 levels of the extended model give
   the same reconstruction as the whole plain model (max difference below 1e-5).
6. The conversion on a tiny fake checkpoint: loads strictly; old tensors equal; new levels have counter 1.0 and
   average = dictionary; the config hash is the new one; a checkpoint of another config is refused.
7. After one training step on random pages the new dictionaries stay finite and bounded (norm change below 50 percent)
   and many codes are in use.
8. `config_hash(FULL without the extra key, seed 0)` is `c396b12ded84`, the hash of the live checkpoint; with the
   key it differs.
9. Pull shares for 48 levels: 24 at 10, 24 at 20, commit 15, sum 1; the 32 level files unchanged.

## 2. Order of work and the checklist

1. Tests written and seen failing (red). [x] 15:35, 11 new tests; the tool broken on purpose is caught
2. Hunks applied one by one, parse check after each, all tests green (67: 38 old codec v2, 17 pipeline, 12 new). [x] 15:40
3. Commit and push. [ ]
4. Conversion on the idle card, into `runs/codec_v2_ab/append48/` (staging; nothing in `runs/codec_v2` changes). [ ]
5. The rule for the dry runs written before the numbers (`append48/RULE_DRY.txt`). [x] 15:18
6. Dry run on the processor, nice 19, real pool pages, no GPU, nothing written into the reserve. [ ]
7. Dry run on the card with the harness (the trainer's own step in bf16), because the card is idle: memory line. [x] 15:23: 5 of 6 lines; D failed by its letter (guessed mark), ACCEPTED by the owner 15:37, no repeat
8. Check of the checkpoint exactly as the trainer will load it (the trainer's own `CK.load`, strict). [ ]
9. Apply: converted file into the free slot, `LATEST.json` to it, `overrides.json` = commit 15 and the 48 shares,
   rollback copy verified by hash first. [ ]
10. One resume; the first lines of the log checked; the first hourly exam reported. [ ]

Rollback at any point before step 10: delete the new slot file, put `LATEST.json` back to slot b, restore
`overrides.json` from the backup. The 32 level checkpoint of the pause is `runs/codec_v2_ab/blend45/ckpt_stop.pt`
(sha 3c4f6f82) and stays untouched.

## 3. What can go wrong, and the guard

| Risk | Guard |
|---|---|
| The trainer refuses the converted file (hash) | the tool writes the hash with the trainer's own function; test 8 |
| A trained mixer is served at the wrong level | `MixersByLevel`; tests 4 and 5 |
| New dictionaries explode or die in the first steps | the codebook's own starter (counter 1); test 7; dry run lines |
| Memory over the line | measured today: plus 16 levels 6.98 GB allocated in the step; dry run line 8.6 GB |
| The optimizer state lands on the wrong tensor | dictionaries are not trainable; test 3 |
| Half edited code is launched by the nurse | the STOP file stays until step 10; the nurse holds while it exists |
| The old 32 level checkpoint is overwritten | rollback copy by hash before step 9 |
