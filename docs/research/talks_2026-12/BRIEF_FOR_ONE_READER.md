# BRIEF FOR ONE READER: one talk and the paper behind it

You read ONE talk and the paper behind it. Your sheet goes to disk. That file is the deliverable: if it is not on
disk, the read did not happen.

## Who asks, and how he reads
The owner of a small code-writing model (measured facts below). His rules: plain short sentences, numbered lines,
one idea a line, English only. Every number says where it comes from ("12:34", "section 3.2", "Table 2",
"paper.txt line 512"). If the paper does not say something, write "not stated". Never fill a gap from memory.

## Hard limits
1. Write ONLY under /home/riju279/.hermes/cache/scratch/talks/ (your sheet in sheets/, your paper in papers/).
   Never modify the repository /home/riju279/Documents/code/Chintak or any other file. Read-only elsewhere.
2. No credentials, tokens or passwords. Do not download models or datasets. Python only as `uv run python`.
   A GPU training run is LIVE on this machine: never touch the GPU (no cuda, no nvidia-smi changes, no kills).
3. Load no memory tools; save nothing to memory.

## Steps, in this order
A. Read your transcript WHOLE, in pages (read_file with offset and limit; it has 1,000 to 2,400 lines). Do not
   summarise from the first page. Auto-captions garble terms, so a number heard in the talk is unverified until
   the paper prints it.
B. Write the FIRST version of your sheet at once, marked at the top: "STATE: transcript read, paper not yet".
   (If you die later, a partial sheet that says so is still honest.)
C. Find the paper: web_search the exact title (add arxiv). Fetch the PDF with `curl -L -o` into
   /home/riju279/.hermes/cache/scratch/talks/papers/<id>.pdf (arXiv: https://arxiv.org/pdf/<id>), then
   `pdftotext -layout <id>.pdf <id>.txt` and read that text file END TO END in pages. If no PDF can be fetched,
   read the arXiv HTML with web_extract, paging to the references, and say so. If the talk has no single paper,
   say so and treat it as an outside report.
D. Check the paper's identity on its abstract page (title, authors, arXiv id). Never cite from recall.
E. Rewrite your sheet complete. Then answer with the JSON asked of you.

## The sheet: /home/riju279/.hermes/cache/scratch/talks/sheets/<id>.md
STATE line at the top (complete, or what is missing). Then these numbered sections:
1. The talk: id, title, channel, speakers as heard, length (the transcript's last timestamp), upload date if found.
2. The paper: title, authors, arXiv id or venue, link, how it was read (pdf text or html) and how far (lines).
3. The idea in plain words (five lines at most).
4. TRAINING: the objective, the corruption or noising, the data. Does training ever feed the model its OWN
   predictions (self-conditioning), or only the truth (teacher forcing)?
5. INFERENCE: the steps, what is parallel, what is iterated. Is anything re-done or refined? Any early stop or
   confidence rule?
6. THE LOOP: is there a repeated pass? What is NEW on each pass (a new noise draw, the previous output fed
   back, more compute)? What does the paper prove or measure about it?
7. EARLY ERRORS: when an early step is wrong, do later steps repair it?
8. COST: parameters, tokens or steps trained, GPU hours, inference steps or latency against autoregressive.
9. KEY NUMBERS: each with its pin.
10. JUDGING: which metric, which judge model, anything about a metric misjudging.
11. LIMITATIONS and failure cases the authors state.
12. FOR OUR DESIGN: one verdict, SUPPORTS / CONTRADICTS / UNTESTED / NEUTRAL, and why, with pins. The claim to
    grade: "a loop whose every turn brings NEW information improves a code-writing model like ours, and the
    model can stop early when confident".
13. THE CHEAPEST TEST of that on our setup, with no training or at most one hour of a 12 GB card.
14. QUOTES: verbatim, under 25 words each, each with its pin.
15. NOT STATED / NOT READ / UNVERIFIED.

## Our model and what is measured (for sections 12 and 13)
1. A frozen Qwen2.5-Coder-1.5B body with LoRA (rank 64) and a small head, over a learned codebook of 48 levels:
   a page is 1,024 tokens; levels go coarse to fine; 4,096 codes a level.
2. Today the body writes the codes of levels 28 to 40, one level at a time, each level conditioned on the codes
   written so far.
3. On new pages it writes 21 of 100 tokens right. Given the teacher's true codes down to level 32, it reads 82
   of 100. Its own coarse codes are wrong: 5 of 100 equal the teacher's.
4. Given true codes it predicts the finer levels well (teacher-forced gain 0.745 nats over frequency).
5. Twenty-five redraws of a whole page are all worse than its one argmax walk (best of 25 by the answer key
   16.15 against 20.28).
6. The plain body writing text tokens into a hole: better drafts exist among 25 tries on 154 of 216 small
   holes (a perfect judge would gain 18 points), but the body's own confidence cannot pick them.
7. What the owner wants: a loop where each turn brings NEW information, with an early stop when confident.
