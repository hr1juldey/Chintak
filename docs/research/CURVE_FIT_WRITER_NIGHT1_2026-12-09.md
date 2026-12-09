# Where the first night writer is heading: the curve fit (9 December 2026)

Every number is tagged by how it is known:

- MEASURED: read from the run's own files.
- FIT: a curve drawn through measured points.
- GUESS: not shown by the fit.

## 1. What was read (MEASURED)

Read at 11:37 on 9 December.

1. Step 9,680. Pace 989 steps an hour. 5.56 hours left on the clock.
2. The clock (red line 7, fourteen hours) ends at 17:10, near step 15,173.
3. Eleven judges so far, from step 250 to step 9,000.

## 2. The three lines (FIT)

Read at 17:10, the end of the clock, if the run goes on at this pace.

1. Gain over the frequency-only baseline.
   - Now: 0.747 nats.
   - Curve: log.
   - At the end: 0.876 nats, give or take 0.019.
   - How sure: fairly sure.
2. Level 32 right.
   - Now: 49.81 percent. The floor is 1.28.
   - Curve: log.
   - At the end: 54.1 percent, give or take 3.5.
   - How sure: shaky.
3. Free writing.
   - Now: 22.15 percent. The teacher's codes give 99.22.
   - Curve: bend, which rises and settles.
   - At the end: 20.6 percent, give or take 1.2.
   - How sure: shaky.

1. Gain reaches 1.0 only at step 24,614. That is far beyond this run.
2. Level 32: the bend curve disagrees and says 47.1 % at the end. 75 % needs step 126,368: far.
3. Free writing: the bend curve settles near 20.6 %. The log curve says 23.0 % at the end. So the honest reading is 21 to 23 %. This curve never reaches 30 %.

## 3. What it means

1. MEASURED: free writing rose from 12.6 % to about 20 % by step 1,000.
2. MEASURED: in the 8,000 steps since, it moved about 2 points.
3. FIT: this run will end with free writing between 21 and 23 %. That line is flat.
4. GUESS: what holds the line is the own-codes gap and levels 35 to 40 at zero gain. The `--show` sample at 17:30 is for checking this, not for assuming it.

## 4. The curves, exactly

1. straight: value = a + b x step.
2. log: value = a + b x ln(step).
3. bend: value = a + b x exp(-step / tau), rising only (b below 0).
4. The winner is the curve with the least error per degree of freedom: error divided by (judges minus parameters). The bend curve needs five judges or more. A tie goes to the simpler curve.
5. Give or take: the wider of the curve's own typical miss and half the gap between the curves that fit about as well.
6. Fairly sure: the last judge sits on the curve, the rival curves disagree by no more than the typical miss, and there are five judges or more. Anything else is shaky.

## 5. Limits

1. Eleven points, three curve families.
2. A curve says what the past looked like. It does not know what the next six hours do.
3. A clock time after 17:10 assumes the run went on at the same pace. The page says so next to the time.

## 6. Reproduce

    cd ~/Documents/code/Chintak && uv run python scripts/codec_v2_progress.py --writer --hours 0 --curve

The same with `--json` gives the numbers under the key `fit`.

## 7. Proof the tool is honest (9 December)

1. 37 tests in `tests/test_codec_v2_progress.py`, all green.
2. Without the flag the page is unchanged.
3. 28 deliberate breaks of the new code, every one caught by a test.
