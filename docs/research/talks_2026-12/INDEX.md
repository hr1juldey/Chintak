# INDEX: the ten talks of 10 December 2026

The owner's order (his message of 10 December, 21:45). Nine talks are of the Discrete Diffusion
Reading Group; one is by Ben Hoover. Titles and channels are YouTube's own.

How it was made:
1. Each transcript was saved to disk first (`runs/prep/talks/transcripts/`, with timestamps).
   The transcripts and the paper texts are ON DISK ONLY: this repository is public and they are
   other people's work. The paper text is `runs/prep/talks/papers/<arXiv id>.txt`; if lost, fetch
   the PDF from arXiv again and run `pdftotext -layout`.
2. One reader a talk, on glm-5.3-flash (the owner's word), following `BRIEF_FOR_ONE_READER.md`:
   the transcript read whole, the paper fetched as PDF, turned to text, read end to end, one sheet
   of fifteen sections written to disk (`sheets/`).
3. The parent then read again, in the paper's own text, every number a decision rests on.
   Those lines are listed under "Checked by the parent" below.

The claim every sheet grades: "a loop whose every turn brings NEW information improves a
code-writing model like ours, and the model can stop early when confident."

## The ten, with the verdict of each sheet

| n | talk | paper (arXiv) | loop half | early-stop half |
|---|------|---------------|-----------|-----------------|
| 1 | S28 Connecting Looped Models and Masked Diffusion Models (jfUyPGNdfMw) | LoopMDM 2605.26106, CoFRe 2605.31215, R-MDM 2606.18022 | gains are real, but a turn adds compute, not information; flat after about 5 loops | supported by measurement: stop when the gain between loops gets small |
| 2 | S27 From Interface to Inference (ib8gTuBLf4w) | 2607.26504 | untested on our setup (shown only in retrained models) | undercut for a frozen token-level model |
| 3 | S26 Self-conditioned Flow Map LMs via Fixed-point Flows (1XCH-mqKC6A) | 2607.00714 | supports: 101.19 to 46.31 over 5 turns | untested |
| 4 | Classical Energies Learn to Reason 1000x Faster than Looped Models (nKN_Zl64riU) | 2611.17309 | untested; no language, no code | supported as a mechanism: a threshold set from true solutions |
| 5 | S20 Entropy-Gated Continuous Bitstream Diffusion (x1chemjCwB8) | CoBit 2605.07013 | supports: 82.90 to 59.76; Sudoku hard 40.2 to 65.9 | untested |
| 6 | S37 Next-Concept Modeling, by its creators (Hb5mCdy03n8) | NCM 2610.14162 | supports, with an outside picker | untested (fixed depth is their own named limit) |
| 7 | S36 Representation-Space MMD for Diffusion LMs (rfkbgd83u-o) | 2610.06648 | supports: the model's own answer fed back, with fresh noise | a mechanism is shown for revealing tokens, not for picking among drafts |
| 8 | S39 Binary Discrete Diffusion (3hBcmYkDXlE) | 2610.28543 | supports: redo only the unsure; Sudoku hard 59.22 to 92.66 | untested |
| 9 | S30 DFlash (TS_W8q_zXA8) | 2602.06036 | supports | weakly supported |
| 10 | S1 Diffusion LMs Beat AR in Data Constrained Regime (f6xHZEKEkU0) | 2507.15857 | supports: a new random view each pass | untested |

## What they agree on

1. A loop that corrects the previous answer gains. The second turn gains most. After about five
   turns nothing more comes (2607.00714 Table 2; 2606.18022 lines 429 to 431; LoopMDM Table 4).
2. Only unsure places are redone, and confidence must be summed over turns to be of use
   (2610.28543 Table 10; lines 1685 to 1687).
3. The models in these papers were trained to be corrected. NCM's generator is trained with
   wrong codes in its conditioning, mean rate 0.50, linearly decreasing, clean labels
   (2610.14162 lines 1675, 1821).
4. No language paper stops because the model feels sure. The stop rules that work use the change
   between two loops, or a threshold set from true solutions.
5. No paper picks among whole drafts by the model's own confidence.

## One talk-only statement, the most important for us

In talk 6, at 17:53 to 19:03, an NCM author describes refinement cycles: generate all levels, decode,
re-encode the text, go back to a middle level, generate again, as many times as wanted. As heard in
the captions, generative perplexity goes 95, 82, 75, 67 over six cycles with diminishing returns,
and the sample entropy does not fall. This is in neither the paper nor the authors' code. The numbers
are unverified. The passage itself is in `runs/prep/talks/transcripts/Hb5mCdy03n8.txt`, lines whose
timestamps run 17:49 to 19:03; the parent read those lines.

## Checked by the parent (read again in the paper's text on 10 December, 22:20 to 22:34)

- 2610.14162 lines 1675, 1681 to 1684, 1819 to 1822, 1856 to 1863, 2101 to 2105.
- 2605.26106 lines 276 to 279, 361 to 370, 441 to 448, 576 to 581.
- 2606.18022 lines 265 to 272, 429 to 431.
- 2605.31215 lines 31 to 33.
- 2607.00714 lines 575, 1434 to 1437, 1466 to 1469, 1476 to 1478.
- 2607.26504 lines 1998 to 2001.
- 2507.15857 lines 341 to 342, 381 to 384, 468 to 469.
- 2605.07013 lines 329 to 331, 1908 to 1911.
- 2610.28543 lines 530 to 534, 1685 to 1687, 2113 to 2118.
- 2610.06648 lines 558, 584 to 585, 1513, 1517.
- 2602.06036 lines 383 to 386, 649 to 650, 815 to 817.
- The NCM talk passage itself, 17:49 to 19:03, read in the transcript.

Not checked by the parent: every other number in the sheets. Each carries its own line pin, so any
one of them can be checked in `runs/prep/talks/papers/<arXiv id>.txt`.

## Limits of this reading

1. Readers were glm-5.3-flash. A fast model can misread. Where the parent checked, every line
   matched; that is about 35 lines of several hundred.
2. Papers not read: FlexMDM 2509.01025 (cited by talk 2), 2607.05381 (cited by talk 8), and the
   seven baselines cited by the Classical Energies paper.
3. Figures were read from captions and tables, not from pixels.
4. No paper was found that tests a loop on a code-writing model through a learned codebook.
