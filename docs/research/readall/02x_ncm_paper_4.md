# 02x. NCM paper first-hand. Slice 4: L2001-2429 (probing, limitations, samples). Paper read whole.

## H. Probing the hierarchy, continued (L2044-2094)
- Perturbing early codes: replace TWO coarse codes by random codes observed at the same level, regenerate the
  finer levels with the same seed: characters, objects and events change while parts of the narrative survive.
  (Level 1 has 8 codes over a 128-token story: one code covers 16 tokens.)
- Table 12, a translation trajectory (11 levels), BLEU per level: 6.0, 7.2, 6.3, 16.0, 17.5, 17.7, 24.2,
  51.7, 38.9, 56.3, 77.8. "Intermediate quality is not monotonic": level 9 is worse than level 8. A level
  score alone cannot be the judge; only the end state can (our ruler law).

## I. Limitations and future work, in the paper's words (L2100-2111)
- NCM fixes both the hierarchy depth K and the per-level lengths l_k, so even short continuations traverse
  the full hierarchy; an input-dependent schedule would adapt compute to example complexity.
- NCM relies on a separately trained multiscale VQ-VAE tokenizer, decoupling representation learning from the
  generative objective; end-to-end training could align them.
- Main experiments use generators of roughly 100M parameters; the scaling study reaches 725M on LM1B.
- Generations are generally fluent but show occasional artifacts at coarse-level transitions.

## What the samples show (J, L2120-2379)
- WMT14 per-sample BLEU 30.6 / 55.7 / 18.6 (sample 3 turns Huawei into BMW and doubles a word: identity and
  repetition, the two error families we also see).
- XSum samples: ROUGE-L 80.0 / 73.3 / 41.2.
- TinyStories samples: Gen-PPL 10.2 / 14.1 / 17.9; LM1B 39.4 / 66.1 / 72.0; OpenWebText 47.8 / 26.4 / 41.5.

## The design rules this paper gives the proposal
1. One level per pass, all positions of a level in parallel: 12 to 32 passes for 48 to 1,024 tokens instead
   of one pass a token. The cost of a pass is tiny at coarse levels.
2. The generator reads only the cumulative reconstruction (block-diagonal attention): the previous levels ARE
   the context. In Chintak the plan levels and the body's states are the extra context the first pass reads.
3. Corruption of the conditioning codes, decreasing with level, is what stands between teacher forcing and
   generation: without it errors accumulate (our F19 free-decode law is the same fact).
4. The loss is a bound (ELBO) only for clean conditioning and equal code weight; every departure is a choice
   to be measured.
5. A separately trained frozen tokenizer is the published design; scaling beyond 725M, input-dependent
   schedules and end-to-end training are open.
