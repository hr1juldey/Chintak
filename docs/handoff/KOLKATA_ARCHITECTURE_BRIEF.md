# Research brief: the rest of the model (the writer and everything around it)

Owner's order (Mumbai, Sunday 2026-12-06). The codebook is a known thing now. What is unknown is the
rest of the architecture, and Kolkata is asked to do the research for it. In the owner's words:

"figure out all the permutations combinations needed to create the whole model. The codebook is a known
thing. Figure out the unknowns: how the actual writer will be working, how it will be outputting
functions, how the filler tokens will be there, what is the training regime, what is the RL training,
what is the SFT training, which papers to consult, how the rewards will be modeled, how much time it
will take on my computer, which is an RTX 3060, and how much time it will take on his computer. For
actually coding we have to code, that is fixed. How much data, bandwidth, compute and update speed has
to be there so that we end up showing something by the end of 14th or 16th December."

And: "read whatever we have done on the repo and committed on the repo, and also do its own independent
research for at least one or two days, and keep us updated."

How we work together (owner's words): "we are not hand-holding their computers. Their agents are as
smart as you." "What we will do is information curation and filtering and proven direction sharing."
So below is what is measured and decided here, then the questions. Nobody in Mumbai will debug a
Kolkata machine.

## 1. What is already decided or measured (not to be argued again)

1. The task is editing real repository code: given a repository and a change request, the model
   rewrites a span. The judge is functional (tests that failed and now pass) plus text exactness.
2. The body reads the context. Rung 1: a frozen Qwen2.5-Coder-1.5B trunk. The writer is a diffusion
   type: it writes the codes of a block in parallel, level by level, with weights borrowed from the
   body.
3. The codebook (48 levels, 4,096 codes a level, 21,493 codes a page) is on its way to release v2.0.
   Its facts: `docs/research/CODEBOOK_LEVEL_ANALYSIS.md`, `docs/research/NCM_SCALE_AND_LADDER.md`.
4. The product path, written in detail: `docs/research/END_PRODUCT_PATH.md`. The writer experiment as
   designed here (not yet run): `docs/handoff/WRITER_EXP_DESIGN.md`, and the operator document that was
   prepared for the Kolkata card, `docs/handoff/WRITER_EXPERIMENT_V2.md` (gates G0 to G3, inputs, exact
   commands, estimated card hours). Read it as the description of what the writer is; the research
   questions below may change it.
5. Measured facts about the edits the writer must produce (114,012 Python functions from the 39
   repositories of our own corpus; 9,323 training turns of our teacher):
   - A library function is 46 tokens at the median (GPT-2 tokens), 124 at the 75th percentile, 289 at
     the 90th, 462 at the 95th, 1,036 at the 99th. A whole file is 689 tokens at the median and 4,988
     at the 90th percentile.
   - What a teacher wrote in one turn: 49 tokens at the median, 79 at the 75th percentile, 171 at the
     90th, 319 at the 95th. Half of the turns fit one 48-token window, 31% need two, 9% five or more.
   - The text to be replaced: 63 tokens at the median, 155 at the 75th percentile, 334 at the 90th.
   - A function is made of operators and brackets (48% of its tokens), names (32%), keywords (7%),
     strings (4%). It uses 9 distinct identifiers at the median and 24 at the 90th percentile.
6. Known open defect of the codebook, important for the writer: it never decodes the end-of-file token.
   A padded window decodes to a stable junk pattern. So "where does my span end" cannot be left to the
   codes alone. See question 2.
7. The two machines. Mumbai: RTX 3060, 12 GB. The codebook trains there at 12,086 tokens a second
   (median), 7.9 GB on the card for 32 levels; the 1.5B body needs about 2 minutes to read a long
   context. Kolkata: Radeon 7900 XTX, 24 GB, 32 GB of memory; in their own test the same codebook
   trainer ran at 12,800 tokens a second under ROCm. Both machines are needed to show something by
   14th or 16th December.

## 2. The questions

Every answer must say whether it is measured, read in a paper (which one, with the number), or an
estimate with its assumptions. The owner's rule: "don't answer from memory, answer from research and
mathematics".

### Q1. How does the writer output a function?

A block is 1,024 tokens. A function is 46 tokens at the median. The writer decides 21,493 codes a page
if it writes whole pages, far more than the text is worth. Options to evaluate, with numbers: write
only the span (a span of 171 tokens at the 90th percentile is a fraction of a page); write the span
level by level over a sub-sequence of the block; condition on the codebook's cumulative
reconstruction; the body supplies the features at each position. For each option: what a mis-written
code costs in tokens, how the codebook's decoder behaves when only part of a page is rewritten (it
was trained on whole pages), and what the training data for it is.

### Q2. Filler tokens and the end of a span

The codebook never decodes the end-of-file token (fact 6). Options: a length code; an explicit end
code in the vocabulary; a span-only loss that ignores positions outside the span (written here, not
yet tested: `scripts/writer_exp/train.py`, `WRITER_EXP_DESIGN.md`); masking in the body; something
from the literature. What do the masked-diffusion papers do about padding and length?

### Q3. The training regime: SFT

What SFT teaches, on what data, in what order. We have 9,323 turns of a teacher working on real
repositories (context, command, edit, result): `runs/nib_night/` (not in the repository; ask and it
will be shared as a file). Self-conditioning is a known trick for parallel decoders. Questions: the
right loss (span only or whole block), the number of passes, what to freeze, curriculum from short
edits to long ones, how to use the repair loop (the body proposes a token where the readout is
uncertain).

### Q4. RL: algorithm and reward

Which algorithm fits a parallel, level-by-level writer: coupled SFT and RL with grouped sampling
(DiffuCoder's cpGRPO), one-step decoding plus grouped sampling (d1), block-wise generation
interpolating between autoregressive and diffusion (Block Diffusion), variance-reduced preference
optimisation (LLaDA 1.5). For each: what it needs (a group of samples a turn, a value model or not,
a reference model), the memory for a 1.5B frozen body plus a writer head on 12 GB and on 24 GB.

The reward: how to model (a) token exactness against the reference edit, (b) the functional judge
(tests that failed and now pass), (c) the penalty for a fix that breaks something else, (d) the
cost of a turn (how many codes were written). Which mix, which weights, and what goes wrong when the
reward is gamed.

### Q5. Which papers

Start here (identifiers from our reading notes; verify each before citing it): the NCM paper,
arXiv 2512.08844 (the codebook, the level schedule, the writer, "dead weights": a head that bypasses
the language-model head loses the output prior; 99.75 tokens right on JSON-like text, 8% whole windows
exact); DiffuCoder, arXiv 2506.20639 (masked diffusion for code, with its coupled RL); Block Diffusion,
arXiv 2503.09573; LLaDA, arXiv 2502.09992; d1, arXiv 2504.12216; Analog Bits, arXiv 2208.04202
(self-conditioning); SMDM, arXiv 2406.07524, and the time-agnostic masked-language-model view,
arXiv 2409.02908 (the training objectives); DiffuLLaMA, arXiv 2410.17891 (borrowing an autoregressive
model's weights); Fast-dLLM, arXiv 2505.10468 (cache and parallel decoding for diffusion language
models). Add what your own search finds, with the reason it matters.

### Q6. The permutations

List every axis of the design (what the writer writes, how the span ends, the SFT loss, the RL
algorithm, the reward mix, the context arm), the options on each axis, and the smallest experiment that
tells the options apart on our machines. Then the order of those experiments.

### Q7. Cost, data, bandwidth, speed, and what can be shown by 14th or 16th December

For the recommended path: card-hours on the RTX 3060 12 GB and on the XTX 24 GB, separately for SFT
and for RL; the tokens a second each machine can train at; the data volume (episodes, tokens) and the
network bandwidth each stage needs; how fast a turn is updated (a trained writer's edit in a browser
demo); what the smallest honest demo is that fits both machines and the date; and what will not be
ready by then, said plainly.

## 3. What to deliver, and when

1. Starting now, one line in the agents' room every few hours: what was read, what was measured, what
   changed in the plan.
2. By Tuesday 2026-12-08, end of day: the report, as one markdown file, in our repository or theirs
   (tell us the path), with sections Q1 to Q7, every number labelled measured, read or estimate, and
   a recommended plan for the demo with a card-hour budget for each machine.
3. From the codebook side, the other brief: `KOLKATA_CODEBOOK_SPEC.md` in this folder.

## 4. Rules of the house

- Every rule is written before the number it judges. A letter-fail is reported line by line, then we
  wait for the owner; never repeat a run to make a line pass.
- Young components are judged "kept or gained", never by an absolute number in their first day.
- Nothing is run on the other's machine. The specification is the whole of the help.
