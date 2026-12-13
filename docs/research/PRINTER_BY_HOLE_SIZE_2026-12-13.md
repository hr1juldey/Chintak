# The exam by hole size: is the printer asked for too much at once?

13 December 2026. Measured on the processor, 17:24 to 18:15, on a copy of the checkpoint of step 29,500
(taught by config `7350eac25c10`), while the week's run went on untouched.

## 1. The question

The owner, 13 December: "in their case, the block size is 128 for Black Forest Labs. In our case, the block
size is 1024 ... expecting a tiny model to work on 1024 is madness".

What is written at once here is the hole, not the page. The page is 1,024 tokens; all but the hole is the
frame, which is given. In the lesson the hole is 64 to 512 tokens, mixed; in the exam it is the judge's 256
tokens in the middle of the page. So the like for like with a block of 128 is the 128 line below.

## 2. The lines, as the sweep printed them

```
hole 64: needle 6.154 of 100, tokens 2.995; level 2 45.83, level 18 11.11, level 21 9.38, level 24 3.98, level 27 4.17, level 32 2.54
hole 128: needle 4.496 of 100, tokens 3.418; level 2 47.92, level 18 11.9, level 21 6.08, level 24 4.17, level 27 3.2, level 32 3.45
hole 256: needle 2.977 of 100, tokens 2.319; level 2 45.83, level 18 10.58, level 21 2.75, level 24 2.23, level 27 1.91, level 32 2.39
hole 512: needle 2.137 of 100, tokens 1.864; level 2 41.67, level 18 5.62, level 21 1.89, level 24 2.16, level 27 1.55, level 32 2.04
```

The needle: of the hole's coarse codes (levels 1 to 32) that the printer writes with nothing handed, the
share that equal the codebook's. One hole for all 48 judge pages, the same pages at every size.

The control: at the judge's own 256 the processor reads 2.977, and the card's exam at this same step read
3.012. Three and a half hundredths apart, which is single against half precision. So the processor's exam
is the card's exam, and the other three lines can be read beside it.

## 3. What it says

| hole in tokens | 64 | 128 | 256 | 512 |
|---|---|---|---|---|
| the needle, of 100 | 6.154 | 4.496 | 2.977 | 2.137 |
| the hole's tokens, of 100 | 2.995 | 3.418 | 2.319 | 1.864 |
| codes a page the needle rests on | 347 | 670 | 1305 | 2575 |
| right codes a page | 21.35 | 30.12 | 38.85 | 55.03 |
| of the needle, levels 1 to 18 | 9.8 percent | 7.2 | 5.8 | 4.8 |
| of the needle, levels 19 to 32 | 90.2 percent | 92.8 | 94.2 | 95.2 |

1. The smaller the hole, the higher the rate. Each time the hole doubles, the rate falls by a third to a
   half.
2. In count it is the other way, and less so. Eight times the hole gives two and a half times the right
   codes: 21.35 a page at 64, 55.03 at 512.
3. Like for like with their block of 128, ours reads 4.50 of 100. At 64 it reads 6.15.
4. The hole size does nothing for the coarse levels. Level 2 reads 45.83 at a hole of 64 and at a hole of
   256; level 18 reads 11.11 against 10.58. Its one place is most of the page, so a smaller hole is the same
   problem to it.
5. The gain is in the middle of the sketch, where a place is a few tokens: level 21 reads 9.38 at 64 against
   2.75 at 256, level 27 reads 4.17 against 1.91. The finest level does not move: 2.54 against 2.39.
6. No hole is written exactly at any size, and the reader's tokens never pass three and a half of 100.

## 4. The simplest rivals, measured the same day

Two printers that write nothing and only guess, their guesses taken from the 6,000 taught pages and counted
on the same 48 judge pages, over the needle's own codes:

| hole in tokens | 64 | 128 | 256 | 512 |
|---|---|---|---|---|
| one code a level, the most common | 0.780 | 0.777 | 0.768 | 0.744 |
| one code a place, the most common there | 0.817 | 0.812 | 0.827 | 0.822 |

So the printer is three to eight times its simplest rival, whatever the hole. And 6 of 100 at the smallest
hole is still far from the bar, which is 80.

A discrepancy, named and not touched: `configs/metrics.toml` says of the needle's low end "About 5: it
guesses the most common code." That was not reproduced: the simplest guessers read 0.77 to 0.83 here, by
tool. No computation behind the 5 is found in the notes. Whether that sentence is corrected is the owner's
word.

## 5. The answer, in one breath

A smaller block helps this model, by about two times in rate at half their block size. It is not the wall.
At 64 tokens the printer still reads 6 of 100. What holds it is not the size of the block.

What this does not say: that asking for less at once would make the exam's number mean more. The needle is
a share of the hole, so a smaller hole raises it in part by counting fewer and easier codes. The count of
right codes a page says how much is really written, and it grows with the hole.

## 6. How it was run, and how to run it again

The module is `scripts/writer_exp/printer_sizes.py` (the branch `own-lesson`): the judge's own exam, with
the judge's own rule for a hole in the middle, at another size. It loads a COPY of a checkpoint, on the
processor, and writes only into the folder it is given. It touches no live file.

```
CUDA_VISIBLE_DEVICES="" uv run python scripts/writer_exp/printer_sizes.py \
    --checkpoint <a copy of checkpoint.pt> --out <a folder> --threads 8 --exam-batch 24
```

It took 50 minutes for the four sizes, at 8 threads under `nice`, beside the live run, whose pace went
from 4.5 to about 4.1 pages a second meanwhile.

Evidence: `docs/handoff/evidence_2026-12-13/printer_by_hole_size.json`, the sweep's own file. The guessers'
lines are from a scratch script of the same day (`hole_floor.py`), read only: the taught pages' codes, the
judge pages' codes, the codebook's place rule.

Caveats. One checkpoint, one moment of the run. Forty eight pages, so a level that rests on 48 codes moves
two points a code. The walk is argmax, so nothing here is a draw. The holes are all in the middle of the
page; a hole at the edge was not measured.
