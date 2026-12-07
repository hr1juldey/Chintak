# 07e. docs/design/ARCHITECTURE.html (272 ln, 22,066 bytes, 4 Dec 2026 20:07 file time; page says "as of 15:30"), first-hand

What it is: "How the codebook head works": the model as examined on 4 December (the v1 codebook head of nib
night). Static, self-contained, no script, no animation, no web fonts, no CDN.

## House style (to be reused by the new page so the two sit side by side)
- Tokens: --bg #0f1319; --panel #151a22; --line #2a3240; --text #e7ebf2; --dim #9aa4b8;
  --frozen #6aa9e8 (blue); --trained #f0964b (orange); --good #5cc38a; --bad #e5655e; --data #c3cbdb.
  Fonts: "Fira Sans" 17px/1.6 body, "Fira Mono" for nav, numbers, code. Selection #2c4a6b.
- Layout: .wrap grid 200px sticky nav + main, gap 40px, max-width 1240px, padding 40px 28px 80px; collapses to
  one column under 860px. h1 2.1rem, max-width 22ch, text-wrap balance; h2 1.45rem max-width 30ch; p max-width
  68ch; section margin-bottom 64px.
- Components: .fig (panel, 1px line, radius 6px) holding an inline SVG diagram (viewBox 960 wide, min-width
  720px, mono labels, boxes 6px radius, 2px coloured strokes by state, arrow markers) with role="img" and an
  aria-label that describes the whole figure; .legend with colour swatches (dashed = not started/estimate);
  .caption; .callout (orange border); tables with mono dim headers and tabular numbers; .bar (stacked share
  bar); .chain of .box (multiplied rates); .squares (10 attempts, red refused / green accepted); pre blocks
  with real rows (ok green, bad red wavy underline, dim); .pill and .pill.est / .bad / .good; footer "Where
  each number comes from" naming the file for every number, with "est." = a multiplication, not a measurement.
- Tone: short declarative sentences, plain words ("It is one model."), each number measured and sourced.

## Content, as facts of 4 December 15:30
- In use: one body, two heads, one move at a time: everything so far -> BODY (Qwen2.5-Coder-1.5B, frozen)
  -> HEAD A (166M trained: which tool, which file) -> HEAD B (81M trained: the text, as codes) -> CODEBOOK
  (61M frozen v1: codes -> words) -> THE ACTION (read, edit, bash) -> result joins "everything so far".
  One move = 3.9 s measured; up to 200 moves a task. "It is not a mixture of experts: there is no router."
- Production: one process on the GPU, 8.3 GB of 12 GB (measured); the agent harness talks to it over HTTP on
  localhost. Scores: tool 84/100, file 83/100, text right 20/100.
- Parts and shares: body 83% of all 1.8 billion numbers; heads A and B 13.5%; codebook 3.5%. Head A's file is
  2.7 GB but only 166M is trained (it carries a frozen copy of the body's word list, 233M numbers).
- Training: teacher episodes 1,408 (1,165 solved) -> 9,323 turns (8,372 train, 951 held out); the body reads
  each turn once and the readings are saved (32 GB, 3.4 MB a turn); head A learned first (done 10:28); head B
  in 54 minutes (done 13:39). The yardstick (the body + an 18.5M add-on learning the normal way) was not
  trained: measured 3.4 s a turn, about 8 hours for one pass.
- How to read 84, 83 and 20: hit rates of three different decisions; they multiply: about 3 edits in 100 fully
  right (estimate, assumes independence); a task needs several correct edits in a row, hence tasks solved 0.
- Exam task 1 (django 11417, 157 moves, failed): 10 edit attempts, all with an empty "old text", all refused.
  Head B wrote "PYTHY -m pytest///./test/_//pytest/test& -q 21 - tail..." as a shell command.
- The two limits, separated: the codebook alone reproduces 144 of 200 real edit texts (long texts worse: 21 of
  44); head B gets about 20 of 100 entries right. "The text side is where the model is broken."
- State then: exam 5 of 23 tasks done, 0 solved; teacher (paid API) stopped 14:36; verifier dead since 13:51
  (1,091 usable tasks found, 12,404 never checked); disk 534 GB free. Rule: a new version wins only if it
  beats the previous one on 160 paired tasks with 3 seeds.

## Consequence for the new page
The old page explains the 4 December head (v1 codebook, left-to-right levels in the body's vocabulary). The
new page proposes the next architecture (48-level page codebook as the writing medium, looped body, plan
levels, optional diffusion head) and must say in its first section how it relates to this one: same visual
grammar, same colour code (frozen blue / trained orange), and a line that the old page remains the record of
the 4 December model.
