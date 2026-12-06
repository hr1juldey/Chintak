# Writer experiment W1: design, with every shape traced to the code

Written 2026-12-05 for the Chintak writer (branch nib-night). Nothing in this document is a
result. Every number that the dry run prints is labelled DRY RUN in its output and is not a
result either. The operator's document for the collaborator's card is WRITER_EXPERIMENT_V2.md
in this folder.

The code lives in scripts/writer_exp/ (release.py, data.py, targets.py, body.py, writer.py,
train.py, g0_loop.py, g1_ceiling.py, dryrun.py) and tests/test_writer_exp.py.

## 0. What W1 asks

Everything is frozen except the writer: the codebook (a release: a state dict plus a manifest)
and the body (Qwen2.5-Coder-1.5B). The writer is a head on the body's features. For each level
k = 1..32 it outputs, for each of the L_k units of that level, a distribution over the 4,096
codes. It is trained teacher-forced on the dictionary's own codes of the true page, with
cross-entropy at every level, so one pass covers all levels. Three context arms: span (a
contiguous span of 10 to 25 percent of the page removed and marked with the body's own
fill-in-the-middle markers), head64 (the first 64 tokens plus the middle marker), none (no
context, a control). Held-out pages come from data/stack_v2/eval_v2.npz. The gates: G0 (the
repair loop's two rates), G1 (the ceiling of the dictionary plus repair), G2 (the writer in two
arms), with G5 (Muon against AdamW) as an optional hook.

## 1. The frozen codebook: the exact path the writer's teacher codes come from

The teacher codes must come from exactly the trainer's exam path. That path is
scripts/codec_v2_train.py:232-259 (`evaluate`), and it is:

1. `x` [B, 1024] int64 token ids. The page is 1,024 tokens (FULL ctx, codec_v2_train.py:52).
2. `z = model._encode_pre_quant(x)` [B, 1024, 384] (codec_v2_train.py:242; vqvae.py:80-89).
   The encoder is a lookup: `wte(idx) + wpe(pos)` (vae.py:166-171; enc_layers = 0, conv layers
   0, no downsampler since compression_factor = 1, vae.py:147-157), then GroupNorm(8, 384,
   affine = False) applied channel-wise (vqvae.py:86; built at vqvae.py:66), then dropout 0.25
   (vqvae.py:87-88), which is off in eval mode. Width 384 (E, codec_v2_train.py:52).
3. `z_q = model.vq(z)[0]` [B, 1024, 384] (codec_v2_train.py:242). The quantiser's forward
   (quant.py:448-549) casts to float (449), then for each of the 32 levels i with L_i units:
   pool the remainder to L_i (quant.py:395-402: level 0 through the learned cascade of strided
   convs 1024 -> 1, quant.py:311-325; every other level by area interpolation, quant.py:399),
   distances to the 4,096 code vectors (quant.py:388-393) [B*L_i, 4096], `argmin` -> indices
   [B, L_i] (quant.py:480), look up the vectors [B, L_i, 384] (quant.py:502), spread back to
   1,024 (quant.py:404-411: level 0 through the learned upsampler, others by linear
   interpolation), the Phi conv of kernel 3 blended half and half (quant.py:11-38, 380-386),
   `z_hat = z_hat + quantized`, `z_rest = z_rest - quantized` (quant.py:514, 517). EMA updates
   of the codebooks happen only in training mode (quant.py:485-500) and the fine-level dropout
   only in training mode (quant.py:458-462). The last line (quant.py:531) is a straight-through
   placeholder that does not change the value.
4. `h = hidden_before_head(model, z_q).reshape(-1, 384)` [B*1024, 384] (codec_v2_train.py:92-103,
   243). The decoder has no upsampler and no positions (compression_factor 1, dec_positional
   false, vae.py:219, 236), one middle block (vae.py:228) plus nine extra blocks (dec_layers
   10, vae.py:229-231), each width 384 with 6 heads (vae.py:224-227), then the final norm.
5. `ol(h[j:j+2048]).argmax(-1)` [chunk, 1] against `x.reshape(-1)` (codec_v2_train.py:244-245);
   `output_layer` is Linear(384 -> 151,936, no bias) (vae.py:233). A window is exact when all
   1,024 of its tokens come back (codec_v2_train.py:250); tokens right is `ok / n` (251).

W1 takes the codes from the same two functions and proves the equivalence numerically:
`idx = model.vq.z_to_idx(z)` [B, 5109] (quant.py:573-632) runs the identical loop as the
forward, with no EMA update and no dropout (it is decorated no_grad, 573), and concatenates the
per-level indices (quant.py:620). `model.vq.idx_to_z_q(idx)` (quant.py:712-727) rebuilds the
sum. targets.py asserts and the dry run prints `max |idx_to_z_q(z_to_idx(z)) - vq(z)[0]|`,
which must be 0 up to float rounding. 5,109 = sum of schedule D: 1, 1, 2, 2, 2, 3, 4, 5, 6, 7,
9, 12, 15, 18, 23, 29, 36, 45, 56, 70, 88, 109, 137, 171, 214, 268, 335, 419, 524, 655, 819,
1024 (`geo(32, 1024)`, codec_v2_train.py:57-61, 73; verified today: it reproduces the manifest's
levels). The release is 205,228,160 parameters (config.json of the release).

Per-level cumulative reconstructions come from `idx_to_zhats(idx, return_zlevels=True)`
(quant.py:634-669): `z_hats[k]` [B, 1024, 384] is the sum of levels 0..k and `z_levels[k]`
[B, L_k, 384] is that sum pooled to level k's own resolution. For the writer's input at level
k W1 needs the sum after level k-1 pooled at level k's resolution, which is what the reference
builds for its own generator: `idx_to_ncm_input` (quant.py:672-695) and
`get_next_autoregressive_input` (quant.py:698-710), the loop the reference's `generate` runs
(next_concept.py:729-741).

Readout of any code sequence: `hidden_before_head` then `output_layer`, argmax, in chunks of
at most 1,024 rows (1,024 x 151,936 x 4 bytes = 0.62 GB per chunk). In bf16 autocast on the
card, as the trainer's exam does (codec_v2_train.py:241).

The release (runs/exports/codebook/preview, read-only): weights.pt holds the state dict under
the key `model` (codebook_freeze.py:117); config.json holds `model` (the FULL dict) and
`levels`; manifest.json holds the sha256 of weights.pt and the exam at or before the step.
release.py builds with `scripts.codec_v2_train.build(config["model"])`, loads the state dict
strict, as the manifest's `build` line says (codebook_freeze.py:99), sets eval mode, and when
asked hashes weights.pt and refuses to load on a mismatch.

## 2. The frozen body

Qwen2.5-Coder-1.5B: width 1,536, 28 layers, 12 heads of 128, 2 KV heads, inner width 8,960,
vocabulary 151,936 (tokenizer 151,665), tied embeddings. Weights are in the local HF cache;
everything that loads it runs with HF_HUB_OFFLINE=1. On the card: float32 weights with bf16
autocast, no flash-attention (plain SDPA), no vLLM, no bitsandbytes. On the processor for the
dry run: float32 weights, no autocast, because bf16 matmul on this processor has no native
path (measured today under the limits: 220 GFLOP/s float32 against 1.2 GFLOP/s bf16).

Fill-in-the-middle markers, looked up today with the tokenizer: `<|fim_prefix|>` 151659,
`<|fim_middle|>` 151660, `<|fim_suffix|>` 151661, `<|fim_pad|>` 151662. The trainer's
separator `<|endoftext|>` is 151643 (codec_v2_data.py:39).

body.py exposes two calls, both no-grad:

- `features(ids [B, T], pad [B, T]) -> [B, T, 1536] float32`: the model's `last_hidden_state`
  (the final layer after the final norm) of the context, with right padding masked by the
  attention mask so the valid positions are exactly what an unpadded run gives (the body is
  causal, so a position never sees what follows it).
- `propose(ids [B, T], targets [B, T]) -> (proposal [B, T], p_target [B, T])`: the model's
  logits at position t-1 give the proposal for position t (`argmax`) and the probability it
  assigns to `targets[t]`. Position 0 has no causal context and is never proposed (proposal
  -1, probability 1.0, excluded from every rate).

Caching: the body is frozen, so the context features of a (page, arm, seed) are a function of
the ids alone. body.py's FeatureCache stores one file per context under the scratch folder
(`~/.hermes/cache/scratch/writer_exp/cache/`): the ids, the features in float16, the span, the
arm, the page index and the seed, plus a meta.json naming the body and the layer; a cache
written by another body or layer is refused. 1027 x 1536 x 2 bytes = 3.2 MB per context.

## 3. The arms (data.py)

A page is `page` [1024] int32. Markers are looked up from the tokenizer (ids above).

- ARM span. `n = round(U(0.10, 0.25) * 1024)` (102 to 256 tokens), `a = U{0 .. 1024 - n}`,
  `b = a + n`. The context ids are `[fim_prefix] + page[:a] + [fim_suffix] + page[b:] +
  [fim_middle]`, length `1024 - n + 3` (771 to 925). The target is the true page. The span is
  drawn from a seeded generator, so a (page, seed) pair always gives the same context and can
  be cached; training draws from a fixed pool of seeds per page.
- ARM head64. Context ids `page[:64] + [fim_middle]`, length 65. Target the true page.
- ARM none. Context ids of length 0; the writer sees no context term at all.

Unit overlap (span arm only): unit j of level k covers the proportional range
[j / L_k, (j + 1) / L_k) of the page, because level k is the area pool of the remainder at L_k
positions (quant.py:399); it overlaps the span when `j * 1024 / L_k < b` and
`(j + 1) * 1024 / L_k > a`. The mask is [B, 5109] bool.

Batching: contexts are right-padded with `fim_pad` to the longest in the batch; `pad` [B, T]
is True at padding. Pages are fixed [B, 1024].

Pages:
- Held-out: data/stack_v2/eval_v2.npz, keys python, c, rust, each [256, 1024] int32 (inspected
  today). The dictionary never saw these files (one file in 256 by content hash,
  codec_v2_data.py:57-59). All of them are held-out; the trainer's exam uses the first
  `--eval-pages` of each language.
- Training: The Stack parquet files under data/stack_v2/dedup/data/{python,c,rust}/, read
  read-only with `codec_v2_data.file_to_blocks(path, tok, ctx, eval_need=0, sep_id)`
  (codec_v2_data.py:62-106), which already drops the held-out files (line 86) and keeps
  in-file windows plus a quarter as many packed windows (lines 92-100). Files are read in
  sorted order until `--train-pages` pages exist. Held-out split by page index: every tenth
  page (index % 10 == 0) is held out from training and never used; the rest train.
  For the dry run only, `--train-source eval` trains on the eval pages and says so.

## 4. The writer (writer.py)

Width d (default 768), n layers (default 12), h heads (default 12), dropout 0.1 in training.
Every trainable tensor lives here; the codebook vectors are copied in as frozen buffers.

Per level k (0-indexed i = k - 1, L = L_k):

| Step | Tensor | Shape | Source |
|---|---|---|---|
| context ids | `ctx` | [B, T] int64, T = 0, 65 or 771..925 | section 3 |
| body features | `feats` | [B, T, 1536] float32 | body.py |
| L2 normalize | `feats / \|\|feats\|\|` | [B, T, 1536] | the body's final state has norm about 234 (NCM_HEAD_PLACEMENT.md section 2), so it is read through its direction |
| project | `ctx_proj(feats)`, Linear(1536 -> d, no bias) | [B, T, d] | the reference projects the prefix with `wte` (next_concept.py:137) |
| pool to L units | per sample, area interpolation over its valid T positions | [B, L, d] | the codebook's own pooling (quant.py:399); unit j covers the same token range as code unit j |
| previous reconstruction | `recon` | [B, L, 384] | targets.py: zeros for k = 1; otherwise the sum after level k-1 pooled at L_k (quant.py:672-710) |
| embed it | `recon_proj(recon)`, Linear(384 -> d, no bias) | [B, L, d] | next_concept.py:137 (`wte`) |
| position | `pos[0..L-1]`, Embedding(1024, d) | [L, d] | positions restart at every level (next_concept.py:127-132) |
| level | `lvl[i]`, Embedding(32, d) | [1, 1, d] | next_concept.py:202-205 |
| sum | `x_k` | [B, L, d] | |
| trunk | n pre-norm blocks: LayerNorm, multi-head attention with h heads over the L units (no mask: every unit of the level sees every other, as the block-diagonal mask gives next_concept.py:279), residual, LayerNorm, Linear(d, 4d), GELU, Linear(4d, d), residual; then a final LayerNorm | [B, L, d] | next_concept.py:207-211, 442-458 |
| head, tied | `proj_i(x)`, Linear(d -> 384, no bias) -> z [B, L, 384]; `s = (2 z @ E_i^T - \|\|E_i\|\|^2) / d_scale_i` [B, L, 4096]; `logits = s * exp(log_inv_T_i) + bias_i` | [B, L, 4096] | `_TiedCodebookHead`, next_concept.py:9-34 (proj 13, bias 14, E 19, E_sq 22-24, d_scale 25, log_inv_T 26, 32-34) |

E_i is the codebook's embedding i (quant.py:294-296), [4096, 384], frozen. The distance form is
the inverse of the quantiser's own argmin (next_concept.py:21). `log_inv_T_i` and `bias_i`
[4096] are per level; the projection is per level as in the reference (one `_TiedCodebookHead`
per level, next_concept.py:233-237).

The trunk is shared by all 32 levels and is applied once per level (a loop over levels; the
reference concatenates the levels and masks them block-diagonal, next_concept.py:442-458, which
is the same attention because no level sees another). The levels talk only through the running
reconstruction, as in the reference.

Parameters at d = 768, 12 layers, 12 heads: per block 4 x 768^2 (attention) + 2 x 768 x 3072
(MLP) + norms = 7.09M, times 12 = 85.1M; ctx_proj 1.18M; recon_proj 0.29M; pos 0.79M; lvl
0.02M; heads 32 x (768 x 384 + 4096 + 1) = 9.45M. About 96.9M trainable, plus 50.3M frozen
code vectors in buffers. The paper's small generator is 88.6M (END_PRODUCT_PATH.md section 6).

Initialisation: Linear weights N(0, 0.02), the attention output projections
N(0, 0.02 / sqrt(2 n)) as the reference (next_concept.py:308-310), biases zero, `log_inv_T`
zero, head bias zero. The projection into the codebook space starts at the default Linear
initialisation.

Generation (used by the evaluation, never by training): for i = 0..31 in order, build `x_i`
from the context and the sum of the writer's OWN codes so far (`get_next_autoregressive_input`,
quant.py:698-710, the reference's loop at next_concept.py:729-741), take `argmax` of the head's
logits over the 4,096 codes, append. The page's codes are then read out by the dictionary.

## 5. The loss

Teacher-forced, all levels in one pass: the input at level k is built from TRUE codes of
levels 1..k-1 (section 4, `recon`), the target is the true codes of level k, cross-entropy
over 4,096 classes per unit.

- `loss_all` = sum over all units of all 32 levels / (B x 5109): equal weight per code, the
  paper's form (END_PRODUCT_PATH.md section 6; NCM_HEAD_PLACEMENT.md section 6).
- `loss_span` (span arm only) = sum over the units whose mask is True / their count. For the
  other arms it is not defined and is written as null.
- `acc_all` and `acc_span`: top-1 over codes, the same two denominators.
- Per level at evaluation: cross-entropy and top-1, 32 values each.

The codebook's `z_hat` inputs are constants (no grad). Only the writer has gradients.

## 6. Training (train.py)

- Optimizer: AdamW, betas (0.9, 0.95), weight decay 0.1 on every parameter of 2 or more
  dimensions and 0 on the rest (the codebook trainer's split, codec_v2_train.py:331-337),
  gradient norm clipped at 1.0 (codec_v2_train.py:454). Learning rate: linear warm-up over
  `--warmup` steps (default 500) to `--lr` (default 3e-4), then cosine to `--lr-floor`
  (default 3e-5), the paper's peak and floor (END_PRODUCT_PATH.md section 6).
- G5 hook: `--optimizer muon` sends every 2-D parameter through Muon (momentum 0.95 with
  Nesterov, Newton-Schulz orthogonalisation of the momentum, 5 steps, update scaled by
  `sqrt(max(1, rows / cols))`, weight decay as above) and every other parameter through AdamW
  with the same settings. About 40 lines, no new dependency. The Newton-Schulz constants are
  the standard ones (3.4445, -4.7750, 2.0315). Muon's learning rate is `--lr` (the notes
  suggest 4e-2 for attention matrices, END_PRODUCT_PATH.md section 6.5; start lower).
- Data: a step draws `--batch` (page, seed) items. With `--cache-dir`, the context features
  come from the cache (computed on first use). Without it, the body runs inside the step.
  Teacher codes and the per-level reconstructions are computed inside the step by the frozen
  codebook (cheap: no output layer).
- Eval every `--eval-every` steps and at the end, on held-out pages (`--eval-pages` per
  language, default 64): per-level top-1; A_writer = tokens right of the readout of the
  writer's argmax codes; A1 = tokens right of the readout of the dictionary's own codes; A2 =
  A_writer after the G0 repair loop at the selective threshold `--g0-threshold` (default
  0.3); A1_repaired = A1 after the same; exact pages for each; per language and overall.
- results.jsonl in `--out`: a header line (release name, sha256, config, git commit, arm,
  args), one line per `--log-every` steps (step, loss, loss_span, acc, acc_span, lr, grad
  norm, wall seconds since start), one line per evaluation. Also `ckpt.pt` (writer state
  dict, step) at every evaluation, atomic write.

## 7. G0: the repair loop's two rates (g0_loop.py)

Given `readout` [N, 1024] and `truth` [N, 1024], for every page the body proposes a token at
every position t = 1..1023 from the readout text as causal context (body.py, `propose`), and
gives `p_readout[t]`, its probability of the readout's own token.

- fix rate = (positions where the readout is wrong and the proposal equals the truth) /
  (positions where the readout is wrong).
- false-fix rate = (positions where the readout is right and the proposal differs from the
  truth) / (positions where the readout is right).
- selective rule at threshold tau: replace only when the proposal differs from the readout AND
  `p_readout < tau`. The same two rates over the selected positions; reported at tau = 0.1,
  0.3, 0.5. `apply_repair` returns the repaired pages for one tau.
- Names counted separately: a position is a name when its TRUE token, as a string (the
  tokenizer's piece with its leading space marker removed), consists of identifier
  characters only, starts with a letter or underscore, and is not a Python keyword. The two
  rates are reported over name positions and over all positions. This is a cheap definition:
  it cannot tell a keyword of C or Rust, and a piece that continues an identifier counts as a
  name too.

Script: `--release`, `--pages` per language, `--threshold`, `--out` (json). Prints a table
with DRY RUN labels only when `--dry-run-label` is given; the real run prints without.

An extra rule, reported next to the brief's rule and labelled as extra (not used by any gate,
not used for A2): the dictionary's own doubt. `readout_tokens(..., return_prob=True)` also
returns the dictionary's probability of its own token (softmax over the vocabulary, gathered
at the argmax; targets.py, `readout_tokens`); `g0_rates(..., select="dict")` keeps the
positions where it is below tau, `select="both"` needs both doubts. Reason: the false-fix
rate under the brief's rule is bounded below by the body's own next-token error (a base
model's argmax differs from a correct token often, whatever the readout's quality), and
p_readout filters it only weakly; the dictionary's confidence separates its right from its
wrong tokens much better. The gate stays the brief's.

## 8. G1: the ceiling (g1_ceiling.py)

N held-out pages through the dictionary, readout, and the repair loop at one threshold
(`--threshold`, default 0.3). Reports exact pages and tokens right before and after repair,
per language and overall, plus the G0 rates on the same pages. `--pages` is per language
(34 gives 102 pages).

## 8a. The dry run (dryrun.py), and why it is phased

The processor has no fast bf16 matmul (measured under the limits: 1.2 GFLOP/s against 220
in float32), so the body runs in float32 (6.1 GB of weights) and cannot share the 8 GB cap
with the release (1.0 GB). The dry run therefore loads and releases them in phases:
0 the live trainer's speed before (runs/codec_v2/results.jsonl, read-only); 1 the release
alone (sha256, the dictionary's own codes on 16 held-out pages per language against the
manifest's exam, the path check, teacher codes and readouts of the 4 dry pages, saved);
2 the body alone (every context of every arm and seed cached; G0 on 2 pages; G1 on 4 pages);
3 the release again, no body (3 steps of a tiny writer per arm on the cached features through
the trainer's own run(), one evaluation per arm); 4 the body again (A2 per arm); 5 the live
trainer's speed after, peak memory, total time. Every line is printed with the prefix
"DRY RUN, not a result: ". Each phase runs in its own fresh interpreter under the same
cgroup (the driver spawns itself with `--phase k`): the first attempt loaded the body a
second time into the heap of phase 3 and was killed by the cap (exit 137).

## 9. What is frozen

The codebook (every tensor, eval mode, no grad), the body (float32 weights, no grad, eval
mode), the code vectors inside the writer's heads (buffers). Trainable: the writer's
projections, embeddings, trunk and the heads' projection, scale and bias. Nothing under
runs/codec_v2, runs/nib_night, data/stack_v2/reserve, data/stack_v2/transit is read for
writing; the release and eval_v2.npz are read-only.

## 10. Commands

All from the repository root. Processor (dry run, under the limits):

```
export SCR=~/.hermes/cache/scratch/writer_exp
systemd-run --user --wait --collect --pipe --unit=w1-dry -p MemoryMax=8G -p MemorySwapMax=0 \
  -p CPUQuota=300% -p Nice=19 -p Environment=CUDA_VISIBLE_DEVICES= -p Environment=HF_HUB_OFFLINE=1 \
  -p WorkingDirectory=$HOME/Documents/code/Chintak \
  /home/riju279/.local/bin/uv run python scripts/writer_exp/dryrun.py \
  --release runs/exports/codebook/preview --data data/stack_v2 --scratch $SCR

CUDA_VISIBLE_DEVICES="" nice -n 19 /home/riju279/.local/bin/uv run pytest tests/test_writer_exp.py -q
```

Card (the operator's document has the full list): G0 `g0_loop.py --release <v2.0>
--pages 256 --out runs/writer_exp/g0.json`; G1 `g1_ceiling.py --release <v2.0> --pages 34`;
G2 `train.py --release <v2.0> --arm span --steps 10000 --batch 16 --cache-dir <scratch>`
and the same with `--arm head64`; G5 the same with `--optimizer muon`.

## 11. Open design questions for the parent

1. Context pooling. The brief says "projected to L_k units", so W1 pools the body's features
   to L_k units with the codebook's own area pooling and sums them with the reconstruction
   embedding and the position. The reference keeps the prefix at full length and lets every
   level attend to it (next_concept.py:287-295); for coarse levels that keeps token
   resolution that pooling loses. A cross-attention variant is a natural W2.
2. Which body layer. W1 reads the final layer after the final norm. A middle layer (the
   v1 nib cached layer 14) is one flag away but untested.
3. Level weighting. Equal weight per code means the fine levels (4,400 of the 5,109 units)
   dominate the loss. A per-level weight is one line; not in W1.
4. Reconstruction embedding. W1 embeds the pooled `z_hat` (the reference's input). Embedding
   the readout TOKENS of the prefix instead (the brief's parenthesis) costs a 151,936-way
   readout per level and is not in W1.
5. Span seeds. With caching, a page has a fixed pool of spans (default 4 seeds). Whether
   that is enough variety for 10k steps is unmeasured.
6. The G0 false-fix gate. As defined (the proposal differs from a right readout, with the
   body's p of the readout token below tau), the false-fix rate is dominated by the body's
   own next-token error and the threshold on p_readout filters it weakly: the dry run on 2
   pages gave 0.31 plain and 0.23 at tau 0.1 (DRY RUN, not a result). The gate's 0.001
   looks out of reach under this rule; the dictionary's doubt (section 7's extra rule) is
   the natural second selector, and its numbers are reported next to the brief's.
