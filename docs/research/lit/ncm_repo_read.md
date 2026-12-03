# HazyResearch/ncm: full repository read

2026-12-03. Commit af2cf6f (2026-11-28), full clone under `cache/ncm_repo`
(eval only; no training code; 2 test files, both from community PRs). 50
files, 6,412 lines, all read. Everything below cites a file:line or a config
field. "Paper" = arXiv 2610.14162v1 text. Items marked NEW are not in the
paper.

## 1. The pen is a 1-block bidirectional decoder plus an untied Linear

`models/vae.py:198-258`: Decoder = `middle_block` (pre-LN block, 6 heads at
width 384, bias) + optional extra blocks (LM1B: 4) + `output_layer =
Linear(384, vocab, bias=False)`, untied from the encoder embedding. No
positional embedding by default (LM1B only: `dec_positional: true`). It maps
the final cumulative reconstruction (L x 384) to token logits at all L
positions in one pass. Nothing from any pretrained LM.

NEW: plain argmax on those logits repeats tokens (the paper's own
trajectories: "remain remain remain", "and and and"). The released decode
re-scores the parallel logits left to right with a token picker
(`utils/generation.py:14-45`, Triton kernel `kernels/penalized_argmax.py`):
score = logit - frequency * max(count - allowance, 0) + deficit *
remaining_fraction * max(allowance - count, 0) - adjacency * decay^distance
for repeats of the previous `window` tokens. Allowance = stored training
token unigram (`generator.pt:inference.token_unigram`) times length.
Settings: XSum frequency 2.0, deficit 1.0, adjacency "5,4,0.5"; LM1B 11.5 /
2.0 / "10,4,0.5"; WMT14, Sudoku, OWT, TinyStories: none. So on two tasks the
final text is a sequential penalized selection over non-AR logits. Not in
the paper. README numbers with these on: XSum ROUGE-L 29.57 (paper 28.0);
LM1B small Gen-PPL 94.76 (paper 93.05, slightly worse).

## 2. Head type varies per task (NEW, paper silent)

`models/next_concept.py:219-242`: three head kinds. Tied codebook distance
head `_TiedCodebookHead` (logits = (2 z.E_i - ||E_i||^2)/scale, lines 9-35):
XSum, OWT, TinyStories. Shared Linear with per-level bias: LM1B. Untied
per-level Linear: WMT14 (`untied_head_bias: false`), Sudoku. The earlier
memo's "output head tied to the codebook" is true for 3 of 6 tasks.

## 3. Where level 0 comes from (NEW)

Three mechanisms (`next_concept.py:244-269, 413-440, 628-716`):
`query_level0` = learned query vectors attend to the prefix (XSum, Sudoku,
LM1B); `predict_level0` = read the last l_0 prefix positions (WMT14);
neither (OWT, TinyStories) = the checkpoint cannot produce level 0. For
all unconditional evals (LM1B, OWT, TinyStories) the eval script samples
level-0 codes from a stored training unigram (`level0_unigram`,
`scripts/eval_shard.py:126`, `--l0 unigram` default). Paper's Algorithm 2
starts from z_hat = 0 and predicts every level.

## 4. Conditioning corruption: recorded only for LM1B, and not as the paper words it

`config/eval/lm1b-*.yaml:118-124`: `aux.code_corruption: enabled, mode
uniform, random_rate: true, low: 0.0, high: 1.0, skip_level0: true`. A
random rate per sample uniform in [0, 1] (mean 0.5), level 0 never
corrupted. Paper F.3: "linearly decreasing corruption rate across levels".
XSum, WMT14, OWT, Sudoku, TinyStories configs carry no corruption field.
The field is consumed by the unreleased training loop (the released
quantizer reads only `fine_drop` from `aux`, `models/quant.py:262-268`).
Issue #24 asks for the schedule; no reply.

## 5. Operators, tokenizer (verified in code)

Downsample = `F.interpolate(mode="area")`; upsample = `mode="linear"`
(`quant.py:397-413`); learned first-level samplers = cascaded strided
conv/convT initialized as average pool / nearest repeat (`quant.py:145-204`);
per-level post-upsample 3-tap conv `Phi` blending (1-r)h + r Conv(h), r 0.5
(`quant.py:11-38`); codebooks by EMA decay 0.99, Laplace 1e-5, commitment
0.25 (`quant.py:487-522`); pre-quant GroupNorm affine=False because
"||z-e||^2 is not scale-invariant, so a learnable gamma would inflate
without bound" (`models/vqvae.py:59-66`); pre-quant dropout 0.25 on XSum and
WMT14, 0 elsewhere; straight-through only at level 0 and only with learned
samplers, "at higher levels it diverges within ~100 steps"
(`quant.py:505-507`); nested dropout = `fine_drop` 0.5 (LM1B dual 0.7/0.3);
`restart_threshold` 0 by default (restarts hurt generation, issue #16).
Encoder = embedding lookup, positional embedding off for LM1B, no blocks.

## 6. Generator (verified in code)

Input per level = area-pooled cumulative reconstruction -> `wte` Linear(384
-> n_embd) + level embedding (`next_concept.py:741`); RoPE per level with
positions reset to [0..l_k-1], prefix at [0..P-1]; QK-norm on all released
models; block-diagonal mask built once (`:273-297`); prefix = raw token ids
through the tokenizer's encoder embedding (`raw_token_prefix: true`), T5 or
a small ctx transformer available but disabled everywhere. Training forward
= one pass over [prefix; level-1..K inputs], per-level heads on slices,
logits padded to max vocab (`:442-469`). Inference = prefix KV once, one
decode per level (`_kv_level`), optional CUDA graphs, torch.compile, resize
as fixed matrices (`utils/fast_generation.py`). Init GPT-2 style, c_proj std
0.02/sqrt(2 n_layer). Soft decisions = expected codebook embedding at
`soft_temperature` feeds the next level (`:510-518, 733, 760-769`); Sudoku
uses soft temperature 3.75 (hard) / 4.0 (easy, medium) with greedy codes;
XSum/WMT14 use 1.0 with greedy codes (`top_k: 1`). CFG = VAR-style doubled
batch, guidance weight scaled by level fraction (`:496-502`).

## 7. Released checkpoints vs paper Table 5/6 (NEW)

OWT: 16 layers x 1024 x 16 heads, 32 levels [1, 4, 9, ..., 1024], 8192
codes; paper says 12 x 768, 94.65M. LM1B medium 24 x 1024, large 36 x 1280
(paper: 317M / 725M, consistent). XSum: 9 levels [4, 6, 10, 14, 20, 26, 32,
40, 48]; paper says 8. WMT14: 11 levels [1, 4, ..., 64], matches. LM1B: 12
levels [1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128], matches.

## 8. Evaluation protocol (verified)

`scripts/eval_shard.py` + `eval_merge.py`: one shard per GPU, prefix padded
to P with pad id, cut at EOS except for the FLM protocol; ROUGE via
rouge_score with stemmer; BLEU via sacrebleu (cased and lowercased); Gen-PPL
under GPT-2-large with offset mapping to score generated tokens only
(`evaluation/gen_ppl.py`), plus an FLM variant (first 128 tokens, corpus
level); Sudoku exact match = full string equality and validity check.
Conditional evals: every test example, no length filter. LM1B: 256 samples
x 5 seeds.

## 9. Bugs found by the community (all real, from the issue list)

EMA cluster sizes zero-initialized (#20, merged), `idx_to_zhats` in-place
aliasing (#11, fix in #13), quadratic schedule normalization (#21/#22,
merged), RoPE `inv_freq` on CPU (#32, merged), NaN on all-pad prefixes
(#33, open), dead-code restart scaling (#16, open), KV-cache generate path
mismatch (#5, closed), memory leak in generate (#4, closed), level
schedules test (#22). Implication: the released code is a moving target;
pin a commit.

## 10. What this changes for Chintak

1. The pen: NCM's pen is a small bidirectional decoder whose argmax needs
   repetition penalties to produce text. For code edits, exactness rules
   out a learned pen over 151k tokens with penalties; our finest level
   stays raw trunk tokens.
2. The head: use the tied distance head over the trunk embedding table as
   the codebook (`_TiedCodebookHead` is the exact form), and keep the
   option of a shared head with per-level bias (LM1B) as the ablation.
3. Training: one forward pass over all levels with the block-diagonal mask,
   level embedding, per-level RoPE reset, QK-norm; corruption as a random
   rate per sample in [0, 1], level 0 clean (the only recorded recipe).
4. Inference: prefix KV once, one pass per level, soft decisions at coarse
   levels (temperature 1.0; Sudoku needed 3.75 to 4.0), hard greedy at the
   token level.
5. Level 0 must be generated by the head (learned queries over the
   episode context), never sampled from a marginal: in an episode the first
   action depends on the task text.
