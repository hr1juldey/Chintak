
## 9. Addendum, Monday 7 December 2026, 10:23 IST: the code head
- The per-level head of section 1 (28.51M) is now the ablation, not the default. The default reads
  recon_proj from both sides: Linear 384 -> 1,536 at the input, its transpose 1,536 -> 384 at the code
  head, plus a bias and a log-temperature a level. New in the writer: 860,208 (0.86M). Untied: 1.45M.
  A head a level: 29.17M. With the plan (2,365,440) the tied form has 3.23M new weights in all.
- Grounds: the body ties its embedding table to its output layer the same way; three of NCM's six
  releases tie the head to the codebook and LM1B uses one shared projection with a bias a level
  (next_concept.py at af2cf6f); on this body the distance form over the body's own table started
  within 0.13 nats of the body's distribution (NCM_HEAD_PLACEMENT, 3 December).
- The page built from this sheet is docs/design/NEXT_ARCHITECTURE.html. Its stage table adds two
  stages this sheet lacked: stage 1, the data (a canvas in every episode; the ruling of 3 December),
  and stage 3, the repair loop's two rates (G0; open, the dry run read 0.31).
- The numbers for a span of 128 tokens, the span drawn in the page's picture, are in the addendum at
  the end of NEXT_ARCHITECTURE_DIMENSIONS.txt.
