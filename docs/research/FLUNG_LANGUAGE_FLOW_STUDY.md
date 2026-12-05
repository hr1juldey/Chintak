# FLUNG language flow study: "Towards Training Your Language Flow Model from Scratch" (arXiv 2612.06003v1) and its released code

Research note, Sunday 6 December 2026 (written overnight while the card ran `cb2-night`). Nothing was
built, installed, downloaded, run on the card, committed or edited: this file is the only write. Every
number below was read from the paper text on disk, from the released code, or computed from those by
the two scratch scripts named in section I. Nothing here is a result of ours unless it is tagged so.

How every claim is tagged:

| Tag | Meaning |
|---|---|
| [P n] | paper text, line n of `cache/papers/2612.06003v1.txt` (the two-column extraction; the source for every number) |
| [C file:n] | released code, file and line (`modeling_flung.py`, `generation_flung.py`, `configuration_flung.py`, `config.json`, `generation_config.json`, `README.md`, `LICENSE`, `NOTICE_TOKENIZER`) |
| [X] | computed here from cited paper or code numbers (formulas written out inline; scratch scripts `flung_check.py`, `flung_check2.py`) |
| [M file] | measured or recorded in our own repository, with the file |
| [H] | hypothesis: needs our own test before anything depends on it |
| [OWN] | the owner's own idea, recorded as his hypothesis, not as fact |

Contents. A. What FLUNG is (one page). B. The mechanism with the math in plain text. C. Every table
and figure. D. Post-training recipe. E. Pre-training, mid-training, SFT settings. F. Code anatomy and
traces. G. What it means for us, ranked. H. Falsifiers. I. Sources and what was not read.

---

## 0. The short version

1. FLUNG 8B is a 7.9B-parameter (9.0B with embeddings) transformer that writes text by starting from
   pure Gaussian noise over 128-token blocks and reading the clean tokens back with a softmax over
   the vocabulary at every noise level, trained with cross-entropy at every noise level (variational
   flow matching over token embeddings) [P 193-221, 942; C README.md:18].
2. The paper's one real discovery for anyone who corrupts-and-repairs: the input can give the answer
   away. If the thing that carries the answer (the token embedding) is allowed to grow, the model
   reads the clean token off almost pure noise (recovery 0.71 at t = 0.9), the loss collapses
   (7.6 to 0.6 nats), and sampling locks in before any real refinement (argmax changes only for
   t > 0.85) [P 258-280]. The fix has two parts: fix the radius (c = 1.2 instead of the "intuitive"
   sqrt(de) = 27.7) and put the training mass where the input no longer decides the answer [P 359-420].
3. Blocks are written left to right (semi-autoregressive), 128 tokens at a time, conditioned on the
   clean prefix through a K/V cache; the prompt is shifted so the reply starts on a block boundary
   seen in training because the first training block has a random length r ~ U{1..C} [P 458-476;
   C generation_flung.py:159-168, 250].
4. Distillation: 256 forward passes per block (teacher with guidance) down to 64 or 32 (2 or 4 tokens
   per forward), 4.8 and 6.5 with early stopping, within 2 points on every benchmark [P 495-549, 594-620; X].
5. Post-training: offline DPO then online GRPO, both with a one-readout cross-entropy "energy" in
   place of the log-likelihood the flow model does not have; code and math rewards are unit tests and
   reference answers, with 64k to 129k prompts per environment [P 1123-1262].
6. For us, ranked by directness: (a) the "answer given away" diagnostic applied to the writer's loss
   in the span arm (75 to 90 percent of the units are outside the span, their answer is in the
   context) [X from M WRITER_EXP_DESIGN.md]; (b) the variable first block, which W1 already has on
   the training side; (c) unit-test reward environments as the concrete form of the owner's judge,
   with the honest scale note; (d) the parts of the GRPO recipe that transfer to an exact-likelihood
   writer; (e) the logs to keep from day one. Step distillation answers a latency question we do not
   have. FLUNG itself can be neither body nor teacher under the owner's walls except as a
   non-commercial reference.
7. Hardware: 18,064,204,440 bytes in bf16 (16.82 GiB). It does not fit the 12 GB card; it fits the
   24 GB card with room for roughly 9,200 tokens of context, not the full 16,384 [X].

---

## Verification by the reviewing agent (2026-12-05 23:40)

Re-checked against the sources, not taken from the study author's summary:

1. Weight file: one `model.safetensors`, 18,064,204,440 bytes, 9,032,087,168 values in BF16 (hub API).
2. Best embedding scale c = 1.2; schedule constants s = 0.40, both tails 0.05, t_hi 0.55, t_lo 0.2 (txt 395, 907).
3. Table 3 stages, Figure 7 (41.4 to 50.8 to 56.8), Table 10 code rows, G = 8 rollouts (txt 939-950, 574-581, 1219, 1280-1281).
4. End ids in the code: 151643 recorded as EOS and pad (generation_flung.py:34), the stop is 151645 (generation_flung.py:238).
5. `vocab.json` of FLUNG and of our body (Qwen2.5-Coder-1.5B) have the same sha256 prefix ca10d7e9fb3ed185.
6. Our codebook: 4,096 codes a level, 384 dimensions, 32 levels (runs/codec_v2/config.json).
7. Our writer experiment, span arm: the loss that is backpropagated is `loss_all` (scripts/writer_exp/train.py:160); `loss_span` is computed and logged only (train.py:325-371). Item G1 below stands on that line.
8. Not re-checked by the reviewer: every number inside the figures that survived only as loose labels (listed in section I), and the worked arithmetic in section G.

---

## A. What FLUNG is and does (one page)

**Paper.** "Towards Training Your Language Flow Model from Scratch", Adnen Abdessaied, Ravichandra
Addanki, Axel Sauer, Dustin Podell, Robin Rombach, Black Forest Labs. arXiv:2612.06003v1 [cs.CL],
submitted 3 Dec 2026, preprint dated December 4, 2026, 21 pages [P 1-4, 15, 73, 1455].

**Model class, in plain words.** Every token is a learned point (a vector of 3,584 numbers, for the
8B model) on a sphere of radius 1.2. "Noising" a page means sliding each token's point along a
straight line toward a fresh Gaussian vector: x_t = (1 - t) x0 + t ε, t from 0 to 1 [P 178, 289, 359].
The model is a bidirectional transformer that looks at the noisy points and the number t and outputs,
for each position, a probability over the 151,936 vocabulary entries; it is trained with plain
cross-entropy against the clean tokens, at every t [P 193-224]. To generate, start from pure noise
and walk back toward t = 0 using the average clean token the model expects at each step [P 226-271].
The authors call this variational flow matching (VFM) after Eijkelboom et al. 2024 [P 12-14, 193-196].

**Size.** 34 layers of width 3,584 with 56 heads, "8B excl. embedding and head" [P 942]; the card says
7.9B parameters, 9.0B including embeddings [C README.md:18]. Computed from `config.json`: 231.67M per
block, 7.88B for the 34 blocks, plus a 544.5M embedding table, a 544.7M output head and 66.08M of
time-embedding, self-conditioning and flow-map layers: 9.032B total [X]. The released file
`model.safetensors` is 18,064,204,440 bytes, which at 2 bytes a parameter is 9.032B: the count and
the file agree [X].

**Data.** About 1T tokens, open-source only: 0.82T pre-training, 200B mid-training, 4.7B supervised
tokens [P 459-463, 487; C README.md:56-60]. No pretrained embeddings, encoders or causal models were
used for initialization; the only pretrained item is the Qwen3 BPE tokenizer [P 63-67, 74].
Post-training: about 1.2M DPO pairs (Table 9) and RL prompt pools of 435.3k prompts (Table 10) [P
1140-1153, 1276-1289; X sums].

**What is released** (hub `black-forest-labs/flung-8b`, 15 entries in the file listing: 14 files and one `assets` folder [X, hub API]):
`model.safetensors` (18.06 GB), `config.json` (75 lines), `configuration_flung.py` (118),
`modeling_flung.py` (514), `generation_flung.py` (285), `generation_config.json` (8), `README.md`
(174), `LICENSE` (408), `NOTICE_TOKENIZER` (9), the Qwen3 tokenizer files (`tokenizer.json`,
`tokenizer_config.json`, 238 lines, `vocab.json`, `merges.txt`), `.gitattributes`, one `assets`
folder with a GIF. Not released: training code, losses, the training attention mask, Self-Flow,
data, decontamination lists, RL environments, sandboxes, evaluation harness, DPO pairs [C
modeling_flung.py:4-5, 450; absence verified by reading the three Python files in full].

**License and what it forbids.** Weights and code: CC BY-NC 4.0 [C README.md:161; LICENSE:57-58].
The license defines NonCommercial as "not primarily intended for or directed towards commercial
advantage or monetary compensation" [C LICENSE:116-117]. The card: intended use is non-commercial
research; out of scope are "commercial use, production deployment, and any use where incorrect or
harmful output can cause harm without human review" [C README.md:152-154]. Tokenizer files: Qwen3
tokenizer, Apache 2.0, unmodified; Apache applies to those files only [C NOTICE_TOKENIZER:1-9]. The
card says the data appendix lists dataset licences [C README.md:68]; the paper's Tables 4 and 5 list
mixture weights and no licence column [P 1008-1048] (a card-versus-paper discrepancy, kept as is).

**Hardware reality.** Weights 16.82 GiB in bf16, 36.13 GB in fp32 [X]. The attention has no grouped
queries: the fused qkv projection maps 3,584 to 3 x 3,584, so K and V have full width [C
modeling_flung.py:120]. The K/V cache is therefore 487,424 bytes a token, 0.465 GiB per 1,000 tokens
[X]. Against our cards: RTX 3060 12 GB (12.88 GB decimal): the weights alone are 4.82 GiB over the
card [X]. 7900 XTX 24 GB (25.77 GB decimal): weights fit with 7.18 GiB left, which holds at most
13,605 tokens of context with 1 GiB spare, 11,403 with 2 GiB, 9,200 with 3 GiB [X]. The trained
context of 16,384 tokens needs 7.45 GiB of cache, 24.27 GiB in all: it does not fit the XTX in bf16
[X]. The card says only "runs on a single GPU" [C README.md:20]. Nothing in the release quantizes.

**How it is run.** `transformers` with `trust_remote_code=True`, `dtype=torch.bfloat16`, moved to
`cuda`, then `model.generate_chat(messages, tokenizer)` [C README.md:36-48]. The README says
"tested with 4.57.6" [C README.md:36]; `config.json` says `"transformers_version": "5.13.0"` [C
config.json:71]. Both recorded; which version actually loaded the release is not stated. Attention
is PyTorch SDPA, no FlashAttention, no FlexAttention [C modeling_flung.py:4, 137-140]. Decoding
runs under bf16 autocast on CUDA [C generation_flung.py:230-235]. Defaults: 64 steps per 128-token
block, early stop after 4 unchanged steps, temperature 0.3, top-p 0.9, at most 2,048 new tokens,
seed 1973, 16,384-token context [C generation_flung.py:40, 56-61]. Only those six settings can be
changed; everything else is a fixed constant and the model refuses to load if `config.json`
disagrees with the constants [C generation_flung.py:44, 63-71; modeling_flung.py:352-353].

**Stated limitations.** Paper, section 7 [P 664-702]: (1) semi-autoregressive training packs every
document twice (a clean copy as context and a noisy copy that is supervised), roughly doubling the
training compute per supervised token; (2) the variable first block aligns the training grid with
inference, but sampling still denoises blocks of a fixed size, and letting the model choose the
block size is left to future work; (3) 1T tokens is far below modern autoregressive models, and
FLUNG still trails OLMo 3 7B on most benchmarks; (4) the embedding-scale ablation does not isolate
the radius c from time and SNR parameterization choices, because the two uniform tails stay fixed
in t. Card [C README.md:155-157]: it can produce plausible but incorrect statements, code and
reasoning; trained mostly on English and code, other languages not evaluated.

**Absence list** (what the card, the configs and the three Python files do not mention; verified by
reading them in full and by a case-insensitive search for the words): no vLLM, no llama.cpp, no
GGUF, no diffusers pipeline, no SGLang, no MLX, no ONNX, no quantization of any kind (no int8,
int4, 4-bit, 8-bit), no FlashAttention, no bitsandbytes, no lm-eval-harness configuration, no
training or fine-tuning code, no FSDP, no gradient checkpointing (`supports_gradient_checkpointing
= False`), no batched generation (the sampler is "ported 1:1 for one conversation"), no mention of
AMD, ROCm, MPS or CPU inference beyond an autocast fallback, no batching of prompts, no KV-cache
quantization, no speculative decoding [C modeling_flung.py:4-5, 261; generation_flung.py:1, 230-235].
The hub web page shows generic panels titled "Use with vLLM", "Use with SGLang", "Quantize for lower
memory use": those are the hub's widgets, shown for every repository; nothing in this repository
documents them, and the sampler is custom Python that such engines would have to reimplement.

---

## B. The mechanism, with the math in plain text

### B.1 Setup and notation [P 157-171]

A page is a sequence of tokens w = (w1, ..., wL), each from a vocabulary V = {1, ..., |V|} with
|V| = 151,936 [P 158, 285]. A learned table e maps each token to a vector in R^de; the clean state
x0 = e(w) is the stack of the L embeddings, one a position (Equation 1). For the small-scale
experiments of section 4, de = 768; for the 8B model, de = 3,584 [P 284, 942].

### B.2 The noising path (Equations 2 and 3) [P 174-185]

x_t = (1 - t) x0 + t ε, with ε drawn from the standard Gaussian in de dimensions and t in [0, 1].
This is the straight (rectified-flow) path between the clean state and noise. Written as a
likelihood: q(x_t | w) = N(x_t; (1 - t) e(w), t² I), a Gaussian centred on the shrunk embedding with
covariance t² I.

### B.3 The denoising posterior and the categorical readout (Equations 4 to 6) [P 188-224]

By Bayes, p(w | x_t) is proportional to p_data(w) q(x_t | w) (Equation 4). Variational flow matching
fits a variational approximation p_θ(w | x_t, t) to this posterior. For text the natural family is
a product over positions of categorical distributions: p_θ(w | x_t, t) = product over l of
p_θ^l(w^l | x_t, t), where p_θ^l = Cat(φ_θ^l) and φ_θ^l = softmax(f_θ(x_t, t)^l), a point on the
simplex over the vocabulary (Equation 5). The denoiser f_θ is a bidirectional transformer. Training
loss: L_CE(θ) = - E over t, w, ε of the sum over l of log p_θ(w^l | x_t, t), with t drawn from a
noise schedule π and ε Gaussian (Equation 6). In words: at every noise level, ask the model for
the clean token and score it with cross-entropy. There is no mean-squared-error term on the
embedding anywhere in the objective [P 136-137].

### B.4 The mean velocity and the sampler (Equations 7 and 8) [P 226-271]

The categorical readout induces an expected clean state: x̂0 = E_{p_θ}[e(w) | x_t], and per position
x̂0^l = sum over v of p_θ^l(v | x_t, t) e(v) (Equation 7): a weighted average of embedding vectors,
so a point inside the convex hull of the embedding sphere, not a vertex. Eliminating ε from the
path and differentiating gives the velocity that moves noise toward data: v_θ(x_t, t) = (x_t -
x̂0(x_t, t)) / t (Equation 8). Generation draws x1 from N(0, I), integrates d x_t / dt = v_θ from
t = 1 to t = 0, and decodes each position at the last step as w^l = argmax over v of p_θ^l(v | x_t,
t) [P 265-271]. Architecture: a DiT that receives t through adaptive layer normalization in every
block [P 273-276].

### B.5 The failure case of section 4.1 [P 258-320] (left column of page 4 at 301-320, its continuation in the right column at 258-280)

Setup: a 360M DiT, 12 layers of width 768, trained on about 10.5B tokens of FineWeb-Edu, Qwen3
tokenizer, self-conditioning with probability p = 0.5, MAUVE on 2,000 unconditional samples
against 2,000 held-out FineWeb-Edu examples, generative perplexity as the fallback, GPT-2 Large as
the judge for both [P 281-298]. The starting recipe is the image-diffusion one: t drawn from the
logit-normal t = σ(z), z ~ N(0, 1), and no constraint on the embedding table [P 302-309].

Three symptoms, one cause:

1. The embedding norms explode. The squared norm of the embedding rows grows "8x" (the figure
   label reads 8.4x for the free run against 1.0x for the normalized run) [P 240, 250, 254, 311-
   313]. Because both the likelihood and the posterior are defined relative to the embedding
   geometry, inflating row norms raises the effective signal-to-noise ratio at every step and makes
   the noisy input trivially decodable [P 313-320].
2. The cross-entropy collapses. Token recovery (the fraction of noised positions whose readout
   argmax equals the clean token) reaches about 0.71 at t = 0.9, on inputs that are almost pure
   noise; the cross-entropy at the same noise level falls from 7.6 to 0.6 nats, so the task gives
   little gradient over most of the noise range [P 262-273].
3. Sampling locks in early. The fraction of positions whose argmax changes between consecutive
   Euler steps spikes in a narrow band near t = 1 and is essentially zero for t < 0.85 [P 275-280,
   255].

### B.6 Normalizing the embeddings (Equation 9) [P 286-302, 311-314]

The table stays learned but every row is rescaled to the typical norm of a standard Gaussian sample
in de dimensions: e(v) = sqrt(de) · ẽ(v) / ||ẽ(v)||_2, with rows initialized uniformly on the unit
sphere. This enforces ||x0^l|| = sqrt(de) throughout training, so the model can no longer buy
signal-to-noise ratio by growing its embeddings [P 299-302]. This is the choice of CDCD and
LangFlow [P 296-299].

### B.7 Scaling the embeddings and the decodability boundary (Proposition 1, Equation 10) [P 304-420, 925-992]

The authors then replace sqrt(de) by a free constant c > 0 so that ||x0^l|| = c, and ask at which
noise level the noisy position alone still determines the token.

Proposition 1 (Decodability boundary) [P 377-399]. Take a position whose clean token is v*. Write
u_v = ẽ(v) / ||ẽ(v)||_2 for the unit rows, so x0 = c u_v* and x_t = (1 - t) c u_v* + t ε. Assume
(1) the rows u_v behave like independent random directions in R^de, (2) 2 ln|V| < de, and (3)
decoding is to the nearest vertex, v̂ = argmax over v of <x_t, u_v>. Then, to leading order in
|V|, decoding recovers the clean token at every noise level below t* and fails at every level
above it, where

    t* = 1 / (1 + r*/c),      r* = sqrt(2 ln|V|) · (1 - 2 ln|V| / de)^(-1/2).            (10)

Equivalently, decoding succeeds exactly when the log-SNR λ_t = 2 ln((1 - t) c / t) exceeds
λ* = 2 ln r*, a threshold that does not depend on c [P 395-397].

Proof sketch (Appendix B) [P 953-987]. The true token scores s_v* = (1 - t) c + t g_v*, with
g_v* = <ε, u_v*> a standard Gaussian. A competitor scores s_v = (1 - t) c ρ_v + t g_v with
ρ_v = <u_v, u_v*> approximately N(0, 1/de), so s_v is approximately N(0, t² + (1 - t)² c² / de)
(Equation 17). The maximum of n independent N(0, s²) variables concentrates at s sqrt(2 ln n),
so the strongest competitor scores about sqrt(2 ln|V| · (t² + (1 - t)² c² / de)) (Equation 18).
Decoding succeeds while the true signal (1 - t) c exceeds that maximum. The true token's own noise
t g_v* is of order t while the competitor maximum grows as t sqrt(2 ln|V|), so it is neglected at
this vocabulary size. Setting (1 - t) c equal to the competitor maximum and writing r = (1 - t) c / t
for the signal-to-noise ratio gives r² = 2 ln|V| (1 + r²/de), hence r* (Equation 19), and t* =
1 / (1 + r*/c) = 1 / (1 + B/c) (Equation 20).

The numbers, for the small-scale setup (|V| = 151,936, de = 768): 2 ln|V| = 23.86, r* = 4.9626,
λ* = 3.204; at c = sqrt(768) = 27.71, t* = 0.848; at c = 1.2, t* = 0.195 [X]. The paper says
"the intuitive choice c = sqrt(de) places the boundary at t* ≈ 0.85, whereas c = 1.2 places it at
t* ≈ 0.19" [P 403-406], and Figure 3a shows the horizontal line at 3.20 on the log-SNR axis with
the two markers t = 0.19 and t = 0.85 [P 322, 344, 349]. For the 8B model (de = 3,584): r* = 4.9013,
λ* = 3.179, t* = 0.9243 at c = sqrt(de) and 0.1967 at c = 1.2 [X]; "de barely moves t*" at a fixed
c (0.195 against 0.197) [P 399-402]. Empirical check without any denoiser: 8,192 tokens of held-out
FineWeb-Edu, each embedding noised independently and decoded to the nearest vertex; recovery
collapses within a narrow band around the predicted t*, for the learned tables of both runs and
for random unit rows [P 988-992; Figure 3b, P 319-356].

The consequence the authors draw: with c = sqrt(de), as in the unconstrained case, only a narrow
band of informative training signal remains, concentrated in [t*, 1] [P 416-419]. Below t* the
noisy input alone determines the token; above t* the language prior must supply it [P 373-376].

### B.8 The noise schedule (Equation 11) with every constant [P 359-380, 903-923]

The "capacity-hungry regime, where the readout must fuse partial evidence with the language
prior, is the band at and above t*". So t is drawn from a logit-normal body centred there, mixed
with two thin uniform tails:

    t ~ α_b σ(N(µ, s²)) + α_hi U[t_hi, 1] + α_lo U[0, t_lo],      α_b = 1 - α_hi - α_lo.     (11)

Constants (Appendix A, "Hyperparameters") [P 907]: s = 0.40, α_hi = α_lo = 0.05, t_hi = 0.55,
t_lo = 0.2, used throughout; hence α_b = 0.90 [X]. The body's mean is tied to the boundary: by
Equation 10, logit(t*) = ln(t* / (1 - t*)) = ln(c / r*) (Equation 15), so changing the scale from
sqrt(de) to c shifts the boundary by exactly ln(c / sqrt(de)) in logit space, independently of r*;
the body is shifted by the same amount, µ(c) = µ_ref + ln(c / sqrt(de)) (Equation 16), where µ_ref
is the mean at the reference scale c = sqrt(de). "Since t* barely depends on de at a fixed c, we
use the same µ at all model sizes" [P 909-923]. The numerical value of µ_ref is not given in the
text [P 903-923 read; not found]. For c = 1.2 and de = 768 the shift is ln(1.2 / 27.71) = -3.140
[X]. The tails "gave a small improvement" in preliminary experiments and were kept [P 377-379].
With c = 1.2 and this schedule, token recovery at t = 0.9 stays at about 0.04 throughout training
instead of rising to 0.71: "the noisy input no longer gives the token away" [P 380-382].

Comparison with a learned schedule: the LangFlow approach (Gumbel over the log noise-to-signal
ratio, fitted online to per-token cross-entropy) was implemented and compared with the fixed
schedule at c = sqrt(de); the learned one scores below the fixed one at the same radius, and both
fall well short of c = 1.2, the best scale in the ablation [P 384-399]. Caveat kept: no full grid
search over (c, µ) independent of t*; the body's log-SNR was matched across scales and sampling
done on each run's training-time quantiles [P 396-399, 689-702].

Figure 8 compares the densities: the image-diffusion logit-normal(0, 1), the Equation 11 schedule
across c in {1, 1.2, 1.4, 1.6, 1.8, 2, 5, 10, sqrt(de)}, and the learned schedule at c = sqrt(de)
[P 880-900]. The axis ticks (density 0 to 17.5; t 0 to 1) are the only numbers in the text.

### B.9 Self-conditioning and Self-Flow [P 286-287, 401-420, 948-949]

Self-conditioning (from Analog Bits and LangFlow) with probability p = 0.5 during training, in
every stage [P 286-287, 948]. Self-Flow (Chefer et al. 2026) with its default hyperparameters: each
position takes a second noise level with probability 0.25 (the dual timestep); a cosine loss with
weight 0.8 aligns the student's features after 30 percent of the blocks with those of an EMA
teacher after 70 percent of the blocks, the teacher seeing only the input at the cleaner level
[P 403-413]. Ablation (Figure 4c, c = 1.2, three sampling seeds): the dual timestep alone lowers
gen-PPL (105 to 96) without improving MAUVE (0.58 to 0.55); adding the teacher loss improves MAUVE
(0.59) and lowers gen-PPL further (94), so Self-Flow was kept for pre-training [P 413-420; labels
P 323, 330-331]. It is on in pre-training only: ablated at small scale, off in mid-training and
SFT [P 949].

### B.10 Semi-autoregressive training with a variable first block [P 458-476, 486-491, 943]

To behave like a language model (prompts of any length, answers of any length, a natural stop),
FLUNG adopts block diffusion's semi-autoregressive scheme: sequences are generated in blocks of C
tokens; training packs a clean and a noisy copy of each document with block-causal attention,
draws one noise level per block and supervises only the noisy copy [P 464-473]. The twist: the
first block holds r ~ U{1, ..., C} tokens, "so that a prompt of any length ends on a block boundary
seen in training" [P 473-476]. Block sizes by stage (Table 3): small-scale, full sequence (no
blocks); pre-training 32 with a variable first block; mid-training 32 with a variable first block;
SFT 128 [P 943]. At 1B scale the same: 32 during pre- and mid-training, 128 during SFT [P 490-
491]. In SFT only the completion is duplicated while the first block stays variable [P 489-491].

---

## C. Every results table and every figure, with its values

All numbers are copied from the txt file; the line is given. Where the two-column extraction lost a
number or scrambled a bar label, that is said, not guessed.

### C.1 Table 1. Pre-trained models on generative benchmarks [P 448-456]

"Superscripts give the number of shots" (the extraction shows none in this table).

| | FLUNG | LLaDA-8B | Dream-7B |
|---|---|---|---|
| Tokens | 1T | 2.3T | 18.6T |
| GSM8K | 74.24 | 70.34 | 77.28 |
| MATH | 39.74 | 31.44 | 39.64 |
| HumanEval | 41.50 | 35.40 | 57.90 |
| MBPP | 35.64 | 40.04 | 56.24 |

The paper's reading: FLUNG beats LLaDA on GSM8K and MATH, matches Dream on MATH though Dream is
initialized from Qwen2.5 pretrained on 18T tokens; on code it leads LLaDA on HumanEval and trails
on MBPP [P 475-478]. Note for us: the base model codes at HumanEval 41.50; the post-trained model
at 71.7 (Table 2). The jump from post-training on code is 30 points.

### C.2 Table 2. Post-trained models on zero-shot open-ended generative benchmarks [P 587-620]

Caption: "Early stopping (ES) stops denoising a block once its readout argmax has not changed for
n = 4 consecutive steps. FLUNG scores are means over three sampling seeds. † MATH-500. [a mark]
denotes our own evaluation; MT-Bench uses GPT-4.1." [P 587-589]. Columns: Model, Tok., Post.,
tok/fwd, then Mathematics (GSM8K, MATH), Code (HE, HE+, MBPP, MBPP+), Alignment (IFEval, MT-Bench)
[P 591-593]. HE = HumanEval.

| Group | Model | Tok. | Post. | tok/fwd | GSM8K | MATH | HE | HE+ | MBPP | MBPP+ | IFEval | MT-Bench |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AR | LLaMA3 8B | 15T | SFT+RL | 1 | 67.5 | 29.6 | 57.9 | 54.9 | 55.0 | 60.8 | 49.7 | 7.02 |
| AR | OLMo 3 7B | 6.1T | SFT+RL | 1 | 92.6 | 87.3 | 83.5 | 80.5 | 68.6 | 60.2 | 85.6 | 8.14 |
| Discrete diffusion | LLaDA 8B | 2.3T | SFT | 1 | 79.1 | 31.9 | 40.9 | 36.0 | 41.0 | 50.5 | 62.2 | 5.81 |
| Discrete diffusion | LLaDA 1.5 8B | 2.3T | SFT+RL | 1 | 79.9 | 42.6 | 41.5 | 37.8 | 40.8 | 49.5 | 66.2 | 6.01 |
| Discrete diffusion | iLLaDA 8B-thinking | 12T | SFT | 1 | 89.0 | 56.7 | 65.9 | 54.3 | 58.0 | 41.0 | 55.3 | 6.69 |
| Discrete diffusion | Dream 7B | 18.6T | SFT | 1 | 81.0 | 39.2 | 58.5 | 53.0 | 57.2 | 60.3 | 62.5 | 5.84 |
| Discrete diffusion | d1-LLaDA 8B | 2.3T | SFT+RL | 2 | 82.1 | 40.2† | 37.8 | – | 44.7 | – | – | – |
| Discrete diffusion | STP 8B | 2.3T | SFT+RL | 2 | 81.0 | 36.2† | – | – | – | – | – | – |
| Discrete diffusion | ReFusion 7B | 18T | SFT | – | 80.2 | 46.4 | 68.9 | – | 61.6 | – | – | – |
| Flow | Sigma 8B (8 / 4 steps) | ≫2.3T | SFT | 2/3.6 | 89.2/68.1 | 68.8/32.3 | 75.0/63.4 | 72.4/61.0 | 58.9/49.9 | 63.3/56.3 | 45.2/33.1 | 4.69/2.30 |
| Flow | FLUNG 8B (64 steps) / +ES | 1T | SFT+RL | 2/4.8 | 88.9/87.9 | 51.0/50.5 | 71.7/70.7 | 67.1/65.7 | 57.7/56.5 | 62.7/60.8 | 76.3/76.0 | 5.78/5.68 |
| Flow | FLUNG 8B (32 steps) / +ES | 1T | SFT+RL | 4/6.5 | 89.1/88.5 | 50.3/49.7 | 70.5/70.3 | 65.9/65.7 | 56.8/56.1 | 62.5/61.9 | 76.1/75.6 | 5.64/5.71 |

Rows and groups as positioned in the text [P 594-620]; the group labels AR, Discrete diffusion and
Flow sit on their own lines at P 595, 603 and 614. The "≫" before 2.3T for Sigma is as printed
[P 613]. Derived, for reading: FLUNG 64+ES against 64 loses at most 1.9 points (MBPP+), 32+ES
against 64 at most 1.6 (MBPP), 32 plain against 64 at most 1.2 (HE and HE+) and gains 0.2 on GSM8K
[X]. Forwards per block: 64 steps is 64 forwards for 128 tokens (2 tokens a forward); with ES at
4.8 tokens a forward, 26.7 forwards; at 6.5, 19.7 forwards [X]. The card's "within 2 points of full
64-step denoising on every benchmark" holds on these rows [C README.md:30-31; X].

The paper's reading [P 645-658]: among open-source discrete diffusion models FLUNG matches or
exceeds prior baselines; against iLLaDA 8B it trails on MATH but matches or leads on GSM8K and
coding; on MT-Bench it is on par with LLaDA and Dream and behind LLaDA 1.5 and iLLaDA 8B; most
baselines make one token a forward, FLUNG about two at 64 steps and four at 32; early stopping
raises this to 4.8 and 6.5. Sigma "degrades sharply from two to 3.6 tokens per forward pass"; at two
tokens a forward Sigma beats FLUNG on math and code, "largely because it is warm-started from a
strong autoregressive model and keeps an auxiliary autoregressive loss" [P 624-637]. Against
autoregressive models trained on far more (OLMo 3 7B), FLUNG "still trails behind on most
benchmarks by a clear gap" [P 639-643].

### C.3 The 1B-scale controlled comparison (section 4.5, Figure 5) [P 425-445, 480-497, 1066, 1080-1090]

Setup: four models, a Llama-3-style autoregressive model (AR), a masked diffusion model (MDM) with
LLaDA's objective, the same with uniform-noise corruption (UDM), and the VFM; all share a
transformer of 24 blocks of width 1,536 with 24 heads; all pretrained on 100B tokens, mid-trained
on 20B and fine-tuned on the same data; the diffusion models use block size 32 in pre- and mid-
training and 128 in SFT; the discrete variants are sampled with confidence-threshold decoding at
τ = 0.9; VFM by Table 6 (SDE, linear, 128/64/32/16 steps, block 128, ω 1, T 0.3 / top-p 0.9) [P
481-493, 1066]. The seven tasks: HumanEval, HumanEval+, MBPP, MBPP+, IFEval, GSM8K, MATH, plus
their Average [P 427]. The x-axis is max steps per block 16, 32, 64, 128, which with a 128-token
block is 8, 4, 2 and 1 tokens a step [P 439; X].

What the text states: the autoregressive model is clearly ahead of every diffusion model on all
seven tasks; with one token a step VFM and MDM are on par on average (23.3 and 24.1); as the step
budget shrinks FLUNG loses far less quality than MDM while remaining well ahead of UDM; at four
tokens a step FLUNG leads on five of the seven tasks, at eight on all seven [P 444-453, 494-497].

Not recoverable from the text: the per-task bar values of Figure 5 for AR, MDM, UDM and VFM at 1,
4 and 8 tokens a step. The extraction holds only axis ticks (30, 15, 0 for Average and GSM8K; 60,
30 for MATH; 45 and 20 for HumanEval and HumanEval+; 40 and 10 for MBPP and MBPP+) [P 428-438].
The figure was not viewed as an image; no number is invented here.

Table 7 (matched 1B models on multiple-choice benchmarks) [P 1077-1090]:

| | FLUNG 1B | MDM 1B | AR 1B |
|---|---|---|---|
| Tokens | 120B | | |
| MMLU | 25.85 | 27.85 | 34.65 |
| ARC-E | 56.60 | 61.60 | 69.40 |
| ARC-C | 28.70 | 31.20 | 39.10 |
| HellaSwag | 40.20 | 46.30 | 57.40 |
| TruthfulQA | 39.30 | 41.50 | 41.10 |
| WinoGrande | 52.35 | 53.45 | 58.25 |
| PIQA | 66.70 | 68.60 | 72.00 |
| GPQA | 22.85 | 23.45 | 25.05 |

(120B = 100B pre-training + 20B mid-training [X].) UDM is not in this table. The paper's reading:
at 1B the AR model leads on every task except TruthfulQA and FLUNG trails masked diffusion on all;
most of the gap is attributed to the likelihood estimate, not the model: each conditional is read at
the first position of a block held at pure noise (t = 1), a query FLUNG sees rarely because its
schedule puts about 1 percent of blocks above t = 0.9, against 10 percent for uniform masking, and
a masked position is the same mask token at every rate [P 1107-1119].

### C.4 Table 8. Pre-trained (base) models at about 8B on multiple-choice benchmarks [P 1077-1090]

| | FLUNG 8B | LLaDA 8B | Dream 7B | LLaMA3 8B |
|---|---|---|---|---|
| Tokens | 1T | 2.3T | 18T + 0.6T | 15T |
| MMLU | 48.65 | 65.95 | 69.55 | 65.45 |
| ARC-E | 77.20 | – | 83.90 | – |
| ARC-C | 46.60 | 45.90 | 59.80 | 53.10 |
| HellaSwag | 64.40 | 70.50 | 73.30 | 79.10 |
| TruthfulQA | 45.40 | 46.10 | – | 44.00 |
| WinoGrande | 63.55 | 74.85 | 74.55 | 77.35 |
| PIQA | 74.10 | 73.60 | 75.80 | 80.60 |
| GPQA | 29.05 | 25.25 | 36.65 | 25.95 |

"Dream 7B 18T + 0.6T" here against "18.6T" in Tables 1 and 2: both printed as they stand. The
paper: the 8B model is "more competitive with discrete diffusion models despite being trained on a
significantly smaller amount of data" [P 1120-1121]. The method behind these scores is the
chain-rule estimate at t = 1 described in C.3 [P 1107-1112].

### C.5 Figure 1 [P 79-108]

A plot with no bar labels in the text. Legend: FLUNG 8B (64/32 steps) / with ES, LLaMA3 8B, LLaDA
1.5 8B, Dream 7B, STP 8B, Sigma 8B, LLaDA 8B, iLLaDA 8B-thinking, d1-LLaDA 8B, OLMo 3 7B (AR
reference) [P 79-80]. Panels: GSM8K, MATH, HumanEval, HumanEval+, MBPP, MBPP+, IFEval, MT-Bench;
x-axis 1, 2, 4, 8 tokens per forward pass (slow to fast) [P 82, 92, 104-105]. Axis ticks: GSM8K 90,
75, 60, 45, 30; MATH 75, 50, 25; HumanEval and HumanEval+ 80, 60, 40; MBPP and MBPP+ 60, 45, 30,
15; IFEval 75, 50, 25; MT-Bench 7.5, 5.0, 2.5 [P 83-103]. Caption: "FLUNG is competitive with
open-source discrete diffusion models of its size while generating more tokens per network forward
pass. However, it still trails strong autoregressive models such as OLMo 3 7B on most benchmarks.
ES denotes early stopping." [P 107-108].

### C.6 Figure 2. The failure case [P 238-255]

(a) "input scale ||x0||²/de", y-axis 0, 5, 10, x-axis step (k) 0 to 10; labels "free 8.4x" and
"normalized 1.0x" [P 238-240, 248-253]. (b) "recovery and CE at t = 0.9", y-axis 0.0, 0.5, 1.0,
x-axis step (k) 0 to 20; the recovery curve's final value 0.71 and the CE's final value 0.6 are
the labels [P 239, 245-253]; the starting CE, 7.6, is in the text [P 272]. (c) "argmax flips per
step (%)", x-axis t from 1.00 to 0.00 ("sampling runs 1 → 0"); the stray labels 5, 20, 1 and 0 at
P 247-251 are axis ticks whose assignment to the two panels is not recoverable from the extraction;
the peak flip percentage is not stated in the text. Caption: "(a) Squared embedding norms grow 8x;
normalization keeps them fixed. (b) Recovery at t = 0.9 rises to 0.71 as the CE collapses. (c)
Argmax flips only for t > 0.85." [P 254-255].

### C.7 Figure 3. Decodability boundary [P 319-356]

(a) "decodability boundary": shaded area trivially decodable; curves for c = 1.2 (ours) and c =
sqrt(de) (prior work); y-axis log-SNR from 0 to 20 with the horizontal line at 3.20; markers t =
0.19 (c = 1.2) and t = 0.85 (c = sqrt(de)); x-axis t 0.0 to 1.0 [P 320-351]. The computed
counterparts: λ* = 3.204, t* = 0.195 and 0.848 [X]. (b) "nearest-vertex recovery": token recovery
against t for learned and random unit embeddings; y-axis 0 to 1.0; the legend words "learned" and
"random" [P 329, 343-347]. No curve values in the text beyond the statement that recovery collapses
in a narrow band around t* for both tables [P 408-414, 988-992].

### C.8 Figure 4. Ablations, three sampling seeds [P 319-356]

(a) MAUVE against the embedding scale c over {1, 1.2, 1.4, 1.6, 1.8, 2, 5, 10, sqrt(de)}. The
labels that survived extraction are 0.58, 0.46 and 0.39 [P 323, 330, 343]. The text says c = 1.2 is
the best scale [P 395-396], so 0.58 is the c = 1.2 bar; which c the values 0.46 and 0.39 belong to
cannot be read from the extraction, and the other six bar labels are absent. (b) MAUVE for the fixed
and the learned schedule at c = sqrt(de): no values in the text; the statement is that learned
scores below fixed [P 389-396]. (c) Self-flow at c = 1.2: MAUVE 0.58, 0.55, 0.59 and gen-PPL 105,
96, 94 for baseline, + dual timestep, + self-flow [P 323, 330-331, 350-351; assignment confirmed by
the prose at P 413-416]. Caption: "All values are over three sampling seeds." [P 354-356].

### C.9 Figure 5. Parallel decoding with matched training [P 425-445]

See C.3; no bar values in the text. Caption: "Parallel decoding with matched training shows that
FLUNG is more robust to parallel decoding than discrete diffusion models and tends to better hold
its generative quality at lower step budgets." [P 444-445].

### C.10 Figure 6. Distillation of the SFT model [P 503-517]

Panels: "SFT teacher, 128 steps", "guidance-distilled, 128 steps", "flow map, 64 steps", "flow map,
32 steps", "flow map, 16 steps"; benchmarks GSM8K, MATH, HumanEval, MBPP; per panel five bars at
about 0.5, 1, 2, 4, 8 tokens a forward [P 503-513]. Superscripts give the shots (the extraction
shows 4 near GSM8K and MATH, 0 near HumanEval, 4 after MBPP) [P 504-507, 517]. The labels that
survived extraction, verbatim and unassigned [P 508-510]: line 508 "82.3 81.8 76.4 / 43.3 42.9 38.8
/ 54.8 55.1 51.7 48.9 / 45.7 45.3 47.6 44.9 44.9"; line 509 "72.3 68.2 / 33.1 / 46.3"; line 510
"26.3". That is 20 labels where five panels x four benchmarks x five bars = 100 are drawn [X];
which label belongs to which bar cannot be read from the text, so no assignment is made. What the
prose states: the guidance-distilled model matches its teacher within seed noise on all four math
and code benchmarks [P 525-526]; the flow-map student keeps most of the full model's quality at 64
steps and trades more quality for speed with fewer steps [P 547-549]. The Table 2 rows (C.2) carry
the post-RL values for the 64- and 32-step models.

### C.11 Figure 7. The RL curve [P 572-585]

Bars: "Distilled (before RL)", "After offline RL (DPO)", "After online RL (final)". Caption: "The
code/math mean averages seven benchmarks over four sampling seeds. All scores come from our
internal few-shot evaluation at 32 steps per block and can differ from Table 2." [P 584-585].

| Metric | Distilled | After DPO | After GRPO (final) |
|---|---|---|---|
| Code / math mean (%) | 41.4 | 50.8 | 56.8 |
| IFEval (%) | 54.3 | 68.6 | 77.1 |
| MT-Bench (1-10) | 3.7 | 5.0 | 5.7 |
| Chat judge (1-10) | 3.2 | 5.6 | 6.5 |
| SimpleQA wrong (%) | 97.0 | 97.4 | 33.6 |
| Fictitious entity fabricated (%) | 100 | 100 | 10.0 |
| False premise corrected (%) | 0.0 | 0.4 | 99.2 |

Values from P 576-581, in bar order left to right; the prose confirms each ("from 41.4 to 50.8"
[P 530-531], "from 50.8 to 56.8 and IFEval from 68.6 to 77.1" [P 626-630], "97% to 34%" and
"100% to 10%" [P 636-638]). Also in the prose, not in the figure: on PopQA the abstention training
cuts wrong answers from 85.1 percent to 18.1 percent while preserving most correct answers [P
640-644].

### C.12 Figure 8. Training noise-level densities [P 880-900]

Densities of t for the image-diffusion logit-normal(0, 1), the Equation 11 schedule at c in {1,
1.2, 1.4, 1.6, 1.8, 2, 5, 10, sqrt(de)} (legend "ours, c = 1.2" and "c {1, 1.4, 1.6, 1.8, 2, 5, 10,
sqrt(de)}") and "learned (LangFlow), c = sqrt(de)"; the two boundary markers t = 0.19 and t = 0.85
[P 880-900]. Axis ticks only (density 0 to 17.5).

### C.13 Figures 9 to 12. Qualitative examples [P 1264-1450]

Conversations sampled with 64 steps per block and early stopping [P 1265]: a proof that sqrt(2) is
irrational (Figure 9), a false-premise question about a king of Freiburg answered by rejecting the
premise (Figure 10), a multi-turn quadratic-roots conversation (Figure 11), short conversations on
math, code and creative writing (Figure 12). Skimmed; no numbers.

### C.14 Table 9. DPO data [P 1140-1153]

| Environment | Signal | DPO pairs |
|---|---|---|
| Code and math | | 453k |
| Function completion | unit tests in a sandbox | 44.5k |
| Function synthesis | unit tests in a sandbox | 239k |
| Grade-school math | reference answer | 48.6k |
| Competition math | reference answer | 121k |
| Chat | | 748k |
| General chat | LLM judge | 495k |
| Safety | LLM judge | 27.0k |
| Factual QA | gold answer, abstention-aware | 189k |
| Fictitious entity / false premise | refusal / correction | 27.6k / 9.3k |

"Decontaminated preference pairs of the DPO training stage." [P 1140]. Sums: code and math 453.1k,
chat 747.9k, total 1,201k [X]; the table's rounded group totals are 453k and 748k.

### C.15 Table 10. RL environments and settings [P 1276-1289]

"The judge is Qwen3.5-122B-A10B (Qwen Team, 2026)." [P 1276]

| Environment | Reward | RL prompts | Max tok. | KL η_e | t_min_e |
|---|---|---|---|---|---|
| Function completion | fraction of passing unit tests | 64k | 512 | 0.1 | 0.7 |
| Function synthesis | fraction of passing unit tests | 64k | 256 | 0.1 | 0.7 |
| Grade-school math | 1 if the answer is correct, else 0 | 64k | 512 | 0.1 | 0.7 |
| Competition math | 1 if the boxed answer is correct, else 0 | 129k | 1,024 | 0.1 | 0.7 |
| General chat | judge + reward model (Liu et al., 2026a) + length reg. | 72k | 1,024 | 0.15 | 0.4 |
| Factual QA | ±1 for correct / wrong, 0 for abstaining | 13.5k | 1,024 | 1.0 | 0.4 |
| Fictitious entity | +1 abstain, −1 fabricate | 6.7k | 1,024 | 0.5 | 0.4 |
| False premise | +1 correct the premise, 0 abstain, −1 accept | 2.5k | 1,024 | 0.5 | 0.4 |
| Instruction following | 0.7 × satisfied constraints + 0.3 × judge score | 19.6k | 1,024 | 0.5 | 0.4 |

Pool total 435.3k prompts; the four code and math pools alone 321k [X].

---

## D. The post-training recipe in full

Order: SFT (section E) → guidance distillation → flow-map distillation → DPO → GRPO [P 519-557;
C README.md:61-64].

### D.1 Guidance distillation [P 494-497, 519-526]

The SFT teacher samples with self-conditioning guidance, so each of its 128 denoising steps per
128-token block costs two forward passes: 256 forward passes a block [P 495-496; X 128 x 2 = 256].
Teacher defaults: 128 steps per block, guidance scale ω = 1.5 [P 523-524]. A student is taught to
reproduce the teacher's self-conditioned prediction in a single forward pass, halving the cost per
step [P 520-523]. Result: the guidance-distilled model matches its teacher within seed noise on
all four math and code benchmarks [P 525-526; Figure 6].

### D.2 Flow-map distillation (Equation 12) [P 528-549]

A second student, initialized from the guidance-distilled model, is trained to jump directly
between distant nodes of the teacher's 128-step trajectory. The teacher's sampling trajectory
(x_tk)_k is cached; for grid nodes t_i > t_j the student f_θ(·; t_i → t_j) is conditioned on the
target time and jumps from x_ti to t_j. The loss minimizes, over i < j and positions l, the KL
divergence

    L_FM = E_{i<j} Σ_l KL( p̄^{j-1}_l , p^{i→j}_{θ,l} ),                         (12)

where p^{i→j}_{θ,l} = p_{θ,l}(· | x_ti ; t_i → t_j) is the student's jump and p̄^{j-1}_l =
p_{θ̄,l}(· | x_t(j-1), t(j-1)) the teacher's prediction at its last step into t_j [P 535-546].
Result: the distilled model keeps most of the full model's quality at 64 steps and trades more
quality for speed with fewer steps [P 547-549]. The abstract's "speed-ups of up to 13x compared to
the full model" [P 43-44, 119]: the full model is 256 forwards a block, and the 32-step model with
early stopping runs 19.7 forwards a block (6.5 tokens a forward): 256 / 19.7 = 13.0 [X].

### D.3 Stage 1, DPO (Equation 13) [P 519-567, 1123-1236]

Preference pairs [P 558-560, 1185-1194]: for each prompt, completions are sampled from a distilled
model with 32 steps per block, at most one pair (y_w, y_l) is built from them. Code completions run
against unit tests in a sandbox: y_w is the sample that passes all tests, y_l the failing sample
with the highest test-pass fraction. Math completions are checked against the reference answer,
y_l must reach a parsed but incorrect final answer. Chat completions are rated by
Qwen3.5-122B-A10B: y_w a model sample rated at least 7/10 (falling back to the reference answer or
a judge-verified rewrite), y_l a sample rated at most 4/10, a judge-verified corrupted edit, or a
rule-flagged degeneration. All candidate pairs are decontaminated against the downstream and
internal evaluation suites by exact and n-gram overlap, MinHash, code-assertion matching and dense
semantic retrieval.

The loss [P 560-567]: as in Diffusion-DPO, the log-likelihood ratio between policy and reference
is replaced by a difference of training losses; but the model's training loss is the cross-entropy
of Equation 6, not a denoising regression, so the squared error of Diffusion-DPO is replaced by the
energy of Equation 27, and an anchor on the chosen answer is added:

    L_DPO = - log σ( β [ δ_θ(y_w) − δ_θ(y_l) ] ) + λ E_θ(y_w),                (13)

with δ_θ(y) = E_ref(y) − E_θ(y) the energy margin over the reference, β the preference-margin
scale, λ the anchor weight. "We found the anchor loss necessary in order to stabilize DPO and avoid
the likelihood displacement failure (Razin et al., 2025)." [P 527-529]. Offline RL raised the mean
of seven code and math benchmarks from 41.4 to 50.8 [P 529-531].

Derivation (Appendix E.1) [P 1124-1183]. DPO minimizes E ℓ_β(m_θ) with ℓ_β(z) = -log σ(β z) and
m_θ = log π_θ(y_w)/π_ref(y_w) − log π_θ(y_l)/π_ref(y_l) (Equation 23). The intractable
log-likelihood is replaced by a single-pass training loss at a sampled noise level. For a C-token
block y with frozen embeddings e(y) and categorical readout at noise level t in (0, 1], the
per-block cross-entropy energy at a forward-noised state is

    Ê_θ(y; t, ε) = − log p_{θ,t}( y | (1 − t) e(y) + t ε ),    ε ~ N(0, I).          (24)

One (t, ε) is drawn per prompt and reused for every energy that enters the same loss term: policy
and reference, both answers of a DPO pair or all rollouts of a GRPO group, "so that the noise of
the single draw cancels in their differences" [P 1167-1169]. A block's log-likelihood is
approximated by

    log π_θ(y) ≈ − Ê_θ(y; t, ε) = Σ_{l=1..C} log p_{θ,t}( y^l | (1 − t) e(y) + t ε ),    (25)

and summed over blocks, each conditioned on its clean preceding blocks and the prompt. "In fact,
we draw t ≥ t_min to stay above the decodability boundary below which the noisy state alone
determines each token and the energy carries no signal." [P 1177-1178]. Substituting into
Equation 23 gives the one-draw margin

    M̂(t, ε) = [ Ê_ref − Ê_θ ](y_w; t, ε) − [ Ê_ref − Ê_θ ](y_l; t, ε),              (26)

and the objective E over pairs of E over t, ε of ℓ_β(M̂(t, ε)), the preference term of Equation 13
[P 1179-1183].

Implementation [P 1196-1209]: a completion y is split into its blocks {y_i}, i = 1..B, and the
energy is

    E_θ(y) = − (1 / BC) Σ_{b=1..B} Σ_{l=1..C} log p_{θ, s_b^k}( y_b^l | x_b ),
    x_b = (1 − s_b^k) e(y_b) + s_b^k ε_b,                                        (27)

evaluated in one parallel pass over all blocks; s_b^k = 1 − a_b^k (1 − t_b^k) is the backtracked
node from t_b^k ≥ t_min as in the SDE sampler of Equation 21. Expectations over pairs and per-block
draws (k_b, ε_b) give the training objective.

Training [P 1232-1236]: two DPO models, each initialized from and regularized toward its own
frozen flow-map student, then averaged uniformly: a general model over all Table 9 categories with
batch size 1,024 and λ = 0.3, and a chat-focused model on conversational pairs with batch size
128 and λ = 0.15 "to preserve open-ended generation quality". Both use AdamW with learning rate
1e-6, "β = 1", and t_min = 0.4 on a 64-step linear grid, and update all parameters except the token
embeddings. (The text reads "AdamW with learning rate 10−6, β = 1": whether β is the AdamW moment
or the DPO margin scale of Equation 13 is not said; the DPO reading is the plausible one since
Equation 13 defines β as the margin scale. Recorded, not resolved.) Number of DPO steps: not
stated.

### D.4 Stage 2, GRPO (Equation 14, Algorithm 1) [P 549-567, 1238-1262]

Why online: DPO's pairs go stale as the policy drifts; resampling would be expensive; so a second
stage samples new rollouts from the policy after each gradient step [P 537-549]. Each step samples
a group of rollouts per prompt and scores each with a reward from unit tests, reference answers,
constraint checkers or an LLM judge [P 549-551]. The flow model has no tractable log-likelihood,
so log π_θ(y) ≈ − E_θ(y) (Equation 27). The loss:

    L_GRPO = (1/N) Σ_i [ A_i E_θ(y_i) + η k(− δ_θ(y_i)) ],                           (14)

with A_i the advantage of rollout i, N the group size, k(d) = e^d − d − 1 the penalty on energy
drift from the reference, η its weight. "This can be thought of as the one-step estimate of d1
adapted to a flow model. In our preliminary experiments, this was more stable and easier to tune
than Flow-GRPO, which uses the per-step likelihood of an equivalent SDE sampler." [P 556-567].

The clipped objective and why clipping is inactive [P 1239-1250]. With − E_θ in place of log π_θ,
GRPO's clipped objective reads −(1/N) Σ_i min( ρ_i A_i, clip(ρ_i, 1 − c, 1 + c) A_i ) with ρ_i =
exp( E_θold(y_i) − E_θ(y_i) ). Since θ_old generates the rollouts and a single optimizer step is
taken per batch of rollouts, θ = θ_old and ρ_i = 1: the clipping is inactive, and the gradient
(1/N) Σ_i A_i ∇_θ E_θ(y_i) equals that of the first term of Equation 14. The penalty k(d_i) =
e^{d_i} − d_i − 1 on d_i = E_θ(y_i) − E_ref(y_i) is the k3 estimator of the KL divergence
(Schulman 2020) with log π ≈ − E. Its weight η is set per environment (Table 10). Correct or
premise-correcting factual rollouts with positive advantage additionally receive a cross-entropy
anchor λ_a E_θ(y_i) with λ_a = 0.2 (the "factual anchor"). The energy uses the 64-step grid with an
environment-specific floor t_b^k ≥ t_min_e. (k_b, ε_b) is shared across the G = 8 rollouts of a
prompt and between θ and ref.

Algorithm 1, one step [P 1214-1229]:
1. Draw n_e prompts from each environment's pool D_e; the sum over environments is 512.
2. For each prompt x: sample y_1..y_G with the policy of the previous step (G = 8, 32-step SDE
   sampler); r_i = R_e(x, y_i), degenerate answers set to the lowest reward; σ = sqrt( (1/(G−1))
   Σ_j (r_j − r̄)² ); A_i = (r_i − r̄)/σ if σ > 1e−6, else A_i = 0.
3. Per block b, draw grid index k_b (with t_b^k ≥ t_min_e) and noise ε_b, shared within each
   prompt group.
4. E_i = E_θ(y_i) and E_i^ref = E_ref(y_i) by Equation 27.
5. Take one AdamW step on Equation 14 plus the factual anchor.

Training [P 1257-1262]: policy and frozen reference both initialized from the DPO model; token
embeddings kept frozen; 512 prompts a step in total (Table 10 gives rewards and settings); all RL
prompt pools decontaminated as for DPO; unanswerable prompts paired with answerable counterparts
"to prevent blanket refusal"; 1,000 steps with AdamW at learning rate 2e-6; rollouts sampled per
Table 6 with 32 steps per block; the reported model is the last checkpoint, no selection. Rollouts
over training: 512 x 8 x 1,000 = 4,096,000 [X].

### D.5 Post-training training settings, collected

| Setting | Value | Source |
|---|---|---|
| DPO pairs, sampling | distilled model, 32 steps per block | P 1186-1187 |
| DPO models | two, weight-averaged uniformly | P 1232-1233 |
| DPO batch / λ (general) | 1,024 / 0.3 | P 1233-1234 |
| DPO batch / λ (chat) | 128 / 0.15 | P 1234-1235 |
| DPO optimizer | AdamW, lr 1e-6, "β = 1" (see note), t_min 0.4, 64-step linear grid | P 1235-1236 |
| DPO updated parameters | all except token embeddings | P 1236 |
| GRPO group size G | 8 | P 1219, 1255 |
| GRPO prompts per step | 512 in total | P 1217, 1258 |
| GRPO rollouts sampler | 32 steps per block, Table 6 | P 1219, 1261 |
| GRPO advantage | group-normalized; 0 when σ ≤ 1e−6 | P 1221-1222 |
| GRPO optimizer | AdamW, lr 2e-6, 1,000 steps, last checkpoint | P 1260-1262 |
| GRPO frozen | reference (from the DPO model) and token embeddings | P 1257-1258 |
| GRPO energy grid | 64-step linear grid, floor t_min_e per environment | P 1253-1254 |
| GRPO factual anchor | λ_a = 0.2, on positive-advantage correct or premise-correcting rollouts | P 1251-1252 |
| Model averaging | the two DPO models averaged uniformly | P 1232-1233 |
| Distillation steps | student trained for 64- and 32-step sampling; guidance distilled first | P 1069; README 61-62 |

Whether the weight averaging was applied before GRPO (that is, GRPO initialized from the averaged
model) is implied by "initialize the policy and the frozen reference both from the DPO model" [P
1257] but not spelled out; recorded as is.

---

## E. Pre-training, mid-training and SFT settings (Appendix C, Table 3, Tables 4 and 5)

Common to all stages: AdamW with β = (0.9, 0.95), weight decay 0.1, gradient clipping at 1.0 [P
995].

### E.1 Table 3. Training settings per stage [P 939-949]

"Positions per sequence count both the clean and the noisy copy under semi-AR packing."

| | Small-scale (Sec. 4) | Pre-training | Mid-training | SFT |
|---|---|---|---|---|
| Model | 12 x 768, about 360M | 34 x 3584, 56 heads, 8B excl. embedding and head | same | same |
| Block size C | none (full sequence) | 32, variable first block | 32, variable first block | 128 |
| Positions per sequence | 2048 | 4096 | 10,240 | 16,384 |
| Training budget | 10.5B tokens | 0.82T tokens | 200B tokens | 4.7B supervised tokens |
| Learning rate | 3e-4, warmup–stable–decay | 3e-4, warmup–stable–decay | 1.5e-4 → 0, linear | 2e-5, warmup–stable–decay |
| EMA decay | 0.999 | 0.9999 | 0.9999 | 0.999 |
| Self-conditioning p | 0.5 | 0.5 | 0.5 | 0.5 |
| Self-flow | ablated | on | off | off |

From the body text: pre-training ran 500k steps on about 0.82T tokens with blocks of C = 32 and
sequences of up to 2048 tokens [P 458-461]; mid-training raised the sequence length to 5120 tokens
for 200B tokens on a mix built mostly from the Dolmino collection with a small replay of
pre-training data [P 461-469]; SFT started from the mid-trained checkpoint on chat-formatted data
covering code, math, general instruction following and science, 4.7B tokens, block size 128 from
here on [P 486-491]. 0.82T tokens over 500k steps is about 1.64M tokens a step [X]. Global batch
size in sequences, warm-up length, and the number of mid-training and SFT steps are not stated in
the text (a search for "batch" in the paper finds only the DPO batch sizes at P 1233-1234).

### E.2 Table 4. Pre-training data mixture (about 0.82T tokens) [P 1008-1022]

| Group | Source | Weight |
|---|---|---|
| Web | Nemotron-CC v2, high quality | 36% |
| Web | Nemotron-CC v2, high-quality synthetic | 10% |
| Web | Nemotron-CC v2, diverse QA | 8% |
| Web | Nemotron-CC v2.1, high quality | 6% |
| Web | FinePDFs-Edu, English | 3% |
| Code | Nemotron-Pretraining-Code v1, synthetic | 15% |
| Code | Nemotron-Pretraining-Code v2, synthetic | 6% |
| Code | Nemotron-CC-Code v1 | 3% |
| Code | Stack-Edu, from Dolmino | 1% |
| Math | Nemotron-CC-Math v1, 4+ | 9% |
| Math | FineMath-4+ | 2% |
| Math | OpenMathInstruct-2 | 1% |

Sums: web 63, code 25, math 12; total 100 [X].

### E.3 Table 5. Mid-training (200B tokens) and SFT mixtures [P 1024-1048]

Mid-training:

| Group | Source | Weight |
|---|---|---|
| Code | Dolmino Stack-Edu, Python | 2.5% |
| Code | Dolmino Stack-Edu | 5.5% |
| Code | Dolmino CraneCode | 9.0% |
| Code | Nemotron-Pretraining-Code v1 (replay) | 11.4% |
| Math | Dolmino Math | 11.5% |
| Math | Dolmino CraneMath | 5.0% |
| Math | Dolmino MegaMatt | 2.2% |
| Math | Dolmino TinyMATH, MIND / PoT | 1.8% |
| Math | Nemotron-CC-Math v1, 4+ (replay) | 3.0% |
| Math | FineMath-4+ | 3.0% |
| Math | OpenMathInstruct-2 | 5.0% |
| Math | Nemotron-Math v2 | 2.5% |
| Web | Dolmino CC, high quality | 3.0% |
| Web | Dolmino STEM-heavy crawl | 3.0% |
| Web | Nemotron-CC v2 / v2.1, high q. (replay) | 12.6% |
| QA | Nemotron-CC v2.1, diverse QA | 9.0% |
| QA | Dolmino Nemotron synthetic QA | 2.5% |
| QA | Dolmino Wiki-to-RCQA | 1.5% |
| Instr. | Dolmino FLAN | 4.5% |
| Instr. | Dolmino Tülu 3 SFT | 1.5% |

Sums: code 28.4, math 34.0, web 18.6, QA 13.0, instruction 6.0; total 100.0 [X].

SFT:

| Group | Source | Weight |
|---|---|---|
| Code | OpenCodeInstruct | 35% |
| Code | OpenCodeReasoning | 2% |
| Math | Nemotron-Math v2 | 21% |
| Math | OpenMathInstruct-2 | 11% |
| Chat | Nemotron Instruction-Following-Chat v1 | 24% |
| Chat | Tülu 3 SFT mixture | 4% |
| Chat | SmolTalk creative writing | 1.5% |
| Chat | Nemotron safety | 0.2% |
| Science | Nemotron-Science v1 | 1% |

Sums: code 37, math 32, chat 29.7, science 1; total 99.7 as printed [X].

### E.4 Decontamination [P 1000-1003]

Math and code training data decontaminated against the test sets of GSM8K, MATH, HumanEval and
MBPP with 13-gram overlap: a math row is dropped when its problem contains at least 50 percent of
the 13-grams of a test problem; a code row is dropped when it shares any 13-gram with a benchmark
prompt or solution.

### E.5 Sampling configuration per model (Table 6) [P 1062-1069]

| FLUNG | Sampler | Time grid | Steps / block | Block C | SC-CFG ω | T / top-p | Block ends |
|---|---|---|---|---|---|---|---|
| Small-scale (Sec. 4) | ODE | training quantiles | 64 | full sequence | 1 | 1.0 / 0.9 | full grid |
| 1B (Sec. 4.5) | SDE | linear | 128, 64, 32, 16 | 128 | 1 | 0.3 / 0.9 | full grid |
| 8B base (Sec. 5) | SDE | linear | 128 | 32 | 1.5 | 0.3 / 0.9 | full grid |
| 8B SFT teacher (Sec. 5.2) | SDE | linear | 128 | 128 | 1.5 | 0.3 / 0.9 | full grid |
| 8B distilled (Sec. 5.3) | SDE | linear | 64 or 32 | 128 | 1 (distilled) | 0.3 / 0.9 | full grid or ES |

Default generative evaluation: 128 steps per block on a linear time grid, SDE sampler with γ = 5,
temperature 0.3, top-p 0.9, self-conditioning guidance ω = 1.5; distilled models with ω = 1; the
small-scale ablations use a 64-step Euler ODE whose timesteps are drawn from the training noise
distribution so that inference steps shift with the schedule across scales, and the fitted Gumbel
quantiles for the learned schedule [P 1052-1057]. Early stopping: a block stops once the argmax of
its readout over all C positions is unchanged for n = 4 consecutive steps; it commits that argmax
and the next block starts [P 1058-1060].

### E.6 The SDE sampler (Equations 21 and 22) [P 1094-1105]

Each step from grid level t to t' < t first moves the state back to a noisier level t_s:

    a = clip( 1 − γ (t − t'), 0, 1 ),   t_s = 1 − a (1 − t),   x_ts = a x_t + sqrt(t_s² − a² t²) z,   z ~ N(0, I),   (21)

which preserves the marginal of the linear path: x_ts | x0 ~ N((1 − t_s) x0, t_s² I) whenever x_t |
x0 ~ N((1 − t) x0, t² I). The denoiser then predicts x̂0 from (x_ts, t_s), and the state arrives at
t' with fresh noise,

    x_t' = (1 − t') x̂0 + t' ε',    ε' ~ N(0, I),                                 (22)

"except at the last step, which decodes x̂0."

---

## F. Code anatomy of the released model

Three Python files, read in full: `modeling_flung.py` (514 lines), `generation_flung.py` (285),
`configuration_flung.py` (118); plus `config.json` (75), `generation_config.json` (8),
`README.md` (174), `LICENSE` (408, partly), `NOTICE_TOKENIZER` (9). The modeling file describes
itself as a "standalone port of the vfm-chat TextDiT", parameter names matching the release
exactly, "Inference only: SDPA attention, no FlexAttention, no FSDP, no gradient checkpointing, no
REPA projectors, no training losses" [C modeling_flung.py:1-8].

### F.1 `modeling_flung.py`: every class and function

| Lines | Name | What it does |
|---|---|---|
| 10-23 | imports, `LN_EPS = 1e-6` | torch, transformers `PreTrainedModel`, the config and the generation module |
| 27-34 | `_rope(pos, dim, theta)` | builds the 2x2 rotation matrices for rotary position embedding |
| 37-42 | `apply_rope(xq, xk, freqs_cis)` | applies the rotations to queries and keys in fp32 |
| 45-46 | `layernorm_modulation(x, mod_scale, mod_shift, eps)` | (1 + scale) * LayerNorm(x) + shift, the adaLN input |
| 49-50 | `residual_gate(x, gate, output)` | x + gate * output |
| 53-63 | `EmbedND` | RoPE frequencies for any number of axes (one axis here) |
| 66-78 | `GatedActivation` | gelu / gelu_approx / silu / relu on the first half times the second half |
| 81-89 | `MLPEmbedder` | Linear, SiLU, Linear |
| 92-101 | `RMSNorm` | RMS norm with a learned scale, computed in fp32 |
| 104-111 | `QKNorm` | RMSNorm on every query head and key head |
| 114-122 | `SelfAttention` | parameter container only: fused qkv Linear(dim, 3 dim), QKNorm, output projection; no forward of its own |
| 125-134 | `Modulation` | Linear(dim, 3 dim, no bias) on SiLU(vector); returns shift, scale, gate |
| 137-140 | `_sdpa(q, k, v, attn_mask)` | `F.scaled_dot_product_attention`, then merge heads |
| 143-150 | `sinusoidal_time_embedding(t, dim)` | standard sine and cosine embedding of t |
| 153-160 | `TimeEmbedding` | sinusoidal (256 frequencies) then MLPEmbedder to d_model |
| 163-169 | `TextInputHead` | Linear(in_dim, d_model, no bias) |
| 172-179 | `TextOutputHead` | LayerNorm without affine, then Linear(d_model, vocab, with bias): the categorical readout |
| 182-254 | `FlungBlock` | the DiT block: `__init__` 185-224 (two Modulations, attention, SwiGLU MLP with the hidden width rounded up to a multiple of 64, truncated-normal init of the trunk, zero init of the modulations); `_qkv` 226-232 (split qkv, QK norm, RoPE); `forward` 234-254 (modulate, attend with optional past K/V, gate, modulate, MLP, gate; returns the current K/V when asked) |
| 257-266 | `FlungPreTrainedModel` | `config_class = FlungConfig`, `main_input_name = "x_t"`, `supports_gradient_checkpointing = False`, `_no_split_modules = ["FlungBlock"]`, `_init_weights` does nothing (released weights cover every tensor) |
| 269-511 | `FlungModel` | the model: `__init__` 276-355; `from_pretrained` 358-365; `save_pretrained` 367-370; `clean_state_from_ids` 373-378; `_normalized_embed_weight` 380-389; `expected_state_from_logits` 391-397; `_time_cond` 399-407; `rope` 409-417; `_embed_inputs` 419-430; `forward` 433-482; `forward_decode` 484-511 |
| 514 | `__all__` | exports |

What `__init__` builds, in order [C modeling_flung.py:276-355]: checks `rep_mode` in {simplex,
embedding} and `input_norm` in {none, layernorm, rmsnorm}; for `rep_mode = "embedding"` an
`nn.Embedding(vocab_size, embed_rep_dim)` with rows initialized to normalized Gaussian noise when
`embed_init == "sphere"` (292-293); if `self_conditioning`, a `self_cond_proj` Linear(2 * input_dim,
input_dim) initialized to the identity on the first half and zero elsewhere with zero bias (302-311),
so at initialization it passes x_t through and ignores the hint; `input_head` is an Identity because
`embed_rep_dim = d_model = 3584` (314); `time_embed` (315); no `input_norm` (316-321, config
`input_norm: none`); the RoPE embedder on the 64-wide heads (322-325); 34 `FlungBlock`s (326-339);
`norm_out`, a LayerNorm without affine (340); `output_head` (341), zero-initialized because
`zero_init_head` is true (342-344); if `flow_map`: `ref_time_embed` and `flow_velocity_head`
Linear(d_model, input_dim), both zero-initialized (345-351); a refusal to load if
`config.sampler_fixed` differs from the fixed sampler constants (352-353); the generation config
from `generation_defaults` (354).

The SwiGLU hidden width: h = int(((8/3 * 3584 + 63) // 64) * 64) = 9,600 [C modeling_flung.py:205-
211; X].

### F.2 `generation_flung.py`: every function and constant

| Lines | Name | What it does |
|---|---|---|
| 1-11 | docstring | "the IRT vfm-chat serving path, ported 1:1 for one conversation" |
| 26-49 | constants | `BLOCK_SIZE = 128`, `SDE_GAMMA = 5.0`, `TIME_GRID = "linear"`, `T_MIN = 0.01`, `EPS_MIN = 0.001`, `SELF_COND_GUIDANCE = 1.0`, `FLOW_RESIDUAL_SCALE = 1.0`, `EOS_TOKEN_ID = PAD_TOKEN_ID = 151643`, `FIXED_SAMPLER` (a dict of these), `MAX_CONTEXT = 16384`, `END_OF_TURN = "<|im_end|>"`, `EMPTY_THINK`, `OVERRIDABLE = (steps, stable_stop, temperature, top_p, max_new_tokens, seed)`, `FIXED_NAMES` |
| 52-110 | `FlungGenerationConfig` | dataclass of the six overridable settings (56-61); `update` (63-71) rejects fixed or unknown keys; `validate` (73-88); `save_pretrained` (90-93); `update_from_pretrained` (95-110) |
| 113-115 | `time_grid(steps, device)` | `linspace(1.0, T_MIN, steps + 1)`: steps + 1 noise levels from 1 down to 0.01 |
| 118-120 | `noise(x, gen)` | fp32 Gaussian noise from the request's generator |
| 123-129 | `sde_backtrack(x, t, t_next, gen)` | Equation 21: a = clip(1 − γ (t − t_next), 0, 1), s = 1 − a (1 − t), std = sqrt(max(0, s² − (a t)²)); returns a x + std z and s |
| 132-141 | `top_p_mask(logits, p)` | keeps the smallest top-ranked set whose mass reaches p; top-1 always kept; masks the rest to −inf |
| 144-146 | `clean_estimate(model, logits, temperature, top_p)` | x0_hat = expected normalized embedding under softmax(top_p(logits / temperature)) |
| 149-156 | `run_clean(model, ids, positions, caches)` | forwards clean tokens at t = 0, self-conditioned on themselves, and appends their K/V to every layer's cache |
| 159-168 | `prefill(model, prompt, offset)` | runs the prompt chunk by chunk so that chunk ends fall on the 128-token grid shifted by `offset` pad positions |
| 171-208 | `sample_block(...)` | denoises one block from noise; returns the argmax ids and the number of denoising forwards |
| 211-285 | `FlungSamplingMixin` | `render` (214-228, static): chat template to prompt ids; `_autocast` (230-235); `generate` (237-274); `generate_chat` (276-285) |

### F.3 `configuration_flung.py`: every field

`DEFAULT_GENERATION` (15-22) mirrors `generation_config.json`. `FlungConfig(PretrainedConfig)` with
`model_type = "flung"` (25-26) and these defaults (28-57, stored at 58-87): `vocab_size` 151,936,
`d_model` 3584, `depth` 34, `n_heads` 56, `mlp_ratio` 4, `dropout` 0.0, `time_embed_dim` 256,
`rope_theta` 10000.0, `gradient_checkpointing` False ("stored only; the port has no
checkpointing"), `attn_backend` "sdpa" ("stored only; the port always uses SDPA"), `rep_mode`
"embedding", `embed_rep_dim` 3584, `embed_init` "sphere", `embed_scale` 1.2, `freeze_embed` False,
`zero_init_head` True, `swiglu_mult` 8/3, `mlp_type` "swiglu", `linear_bias` False, `trunk_init`
"trunc_normal", `onehot_scale` 1.0, `input_norm` "none", `self_conditioning` True, `flow_map` True,
`generation_defaults`, `sampler_fixed`; `tie_word_embeddings` defaults to False (86). `ARCH_FIELDS`
(90-115) lists the TextDiT constructor fields; `textdit_kwargs()` (117-118) returns them as a dict.
`config.json` on disk matches these defaults and adds `"dtype": "bfloat16"`, `eos_token_id` and
`pad_token_id` 151643, the `generation_defaults` block, the `sampler_fixed` block, and the HF
classification defaults `id2label`/`label2id` (LABEL_0, LABEL_1) and `problem_type: null`, which
this model does not use [C config.json:6-75].

### F.4 Traces

**(1) How a prompt becomes blocks** [C generation_flung.py:276-285, 214-228, 237-274].
`generate_chat(messages, tokenizer)`: `end_id` is the tokenizer's id of "<|im_end|>" (281), which
is 151645 in the shipped `tokenizer.json` [X, added tokens]. `render` checks that the last message
is from the user, applies the chat template with `add_generation_prompt=True`, removes the empty
think block, and tokenizes without special tokens (214-228). `generate` updates the six settings
from overrides (240), requires `flow_map` (241-242), fixes the seed (243), computes the budget
`min(max_new_tokens, MAX_CONTEXT − len(prompt))` (246) and `pad = (−len(prompt)) mod 128` (250):
"the reply starts on the block grid". `prefill` (253) then runs the prompt through the model as
clean tokens in chunks whose ends fall on multiples of 128 in the shifted coordinate: the first
chunk has 128 − pad tokens (since pad < 128), the next ones 128 each, the last one the remainder
(159-168). Each chunk is forwarded at t = 0 with itself as the self-conditioning hint, and its K/V
is appended to a per-layer cache (149-156). The loop (254-265): `start = pad + len(prompt) +
produced`, a multiple of 128; `positions = start .. start + min(128, budget − produced)` (256);
`sample_block` (257-260); the block's ids are appended (261); the loop breaks if the block
contains `end_id` or the budget is reached (263-264); otherwise the committed block is run clean
into the cache (265) and the next block starts. Output: the full ids, the reply cut at the first
`end_id` (267), `n_tokens`, `nfe_per_block` = forwards divided by blocks (272), and the settings.

**(2) How the first block is sized.** At inference the variable first block lives on the prompt
side: the prompt's first chunk is `128 − pad` tokens long so that the reply begins exactly on a
block boundary (250, 164). Generated blocks are always 128 tokens, except the last, which the
budget may cut short (256). In training the first block holds r ~ U{1..C} tokens [P 474], so a
boundary at any offset has been seen. The code's docstring says the same: the prompt is "prefilled
into a per-layer K/V cache in 128-token blocks" and "shifted by offset pad positions" [C
generation_flung.py:3-4, 160].

**(3) How the time grid is built.** `linspace(1.0, 0.01, steps + 1)` [C generation_flung.py:113-
115]: for 64 steps, 65 levels spaced 0.01546875 apart; for 32 steps, spacing 0.03093750 [X]. The
grid ends at 0.01, not 0: the paper says only "linear time grid" [P 1053; Table 6]. The lower
end is a code-only fact.

**(4) The SDE step** [C generation_flung.py:186-205]. For each i: `t, t_next = ts[i], ts[i+1]`;
if t > 0.001 the state is first re-noised upward by `sde_backtrack` (188-189), which implements
Equation 21 exactly: a = min(1, max(0, 1 − 5 (t − t_next))), s = 1 − a (1 − t), std = sqrt(max(0,
s² − (a t)²)), x = a x + std z, and t is replaced by s. On the 64-step grid a = 0.92265625 for
every step: from t = 0.5 the state is pushed back up to s = 0.5387, from t = 0.1 to 0.1696; on the
32-step grid a = 0.84531250, from 0.5 to 0.5773, from 0.1 to 0.2392 [X]. The model is then run
once at (x, s) with `t_ref = t_next` (190-194), the ids are the argmax of its logits (195), and,
unless this is the last step, the clean estimate x0 is formed (201) and the state is moved to the
next level by Equation 22 with fresh noise, `x = (1 − t_next) x0 + t_next z` (202-203). On the last
step the block's ids are returned before any state update (198-199).

**(5) The early stop rule** [C generation_flung.py:185, 195-200, 206-207]. `unchanged` counts the
consecutive steps on which the whole argmax vector equals the previous step's; any difference
resets it to zero. When `stable_stop` is on and `unchanged >= stable_stop` (default 4), the block
returns its current argmax after i + 1 forwards. The committed ids are the raw argmax of the
logits. With n = 4 the earliest a block can stop is after 5 forwards (the first step only sets the
reference), a ceiling of 25.6 tokens a forward [X]; the measured means are 4.8 and 6.5 (Table 2),
that is 26.7 and 19.7 forwards a block [X]. One detail: the fresh noise for the next state is
drawn before the stop check, "drawn before an early stop too (RNG stream)" (203).

**(6) How temperature and top-p act.** Only on the expected clean state, never on the committed
tokens. `clean_estimate` computes softmax(top_p(logits / temperature)) and multiplies it by the
normalized embedding table, scaled by 1.2 (144-146; modeling_flung.py:391-397). The ids that are
committed are `logits.argmax(dim=-1)` of the raw logits (195). Since temperature and nucleus
filtering are monotone, the argmax is the same either way; what they change is the mean: with
temperature 0.3 the top tokens get more weight, so x0 lies closer to the argmax vertex, and top-p
0.9 drops the tail. The state that continues, x0, is a point inside the convex hull of the
radius-1.2 embedding sphere, with norm at most 1.2, while the Gaussian noise it is mixed with has
norm about 59.9 in 3,584 dimensions: at t_next = 0.5 the signal part has norm at most 0.6 and the
noise part about 29.9 [X].

**(7) How EOS ends generation** [C generation_flung.py:34, 38, 238, 263, 267, 281]. Generation
stops after the first block whose argmax contains `<|im_end|>` (id 151645 by default, looked up
from the tokenizer in `generate_chat`), and the reply is cut at its first occurrence. Two
different ids are recorded in the release: `EOS_TOKEN_ID = PAD_TOKEN_ID = 151643` (`<|endoftext|>`)
sits in `FIXED_SAMPLER` and in `config.json` (`eos_token_id`, `pad_token_id`) but is never used to
stop; the stop id is 151645. A `<|endoftext|>` in the readout would not end the reply. The code
never pads, so `pad_token_id` is unused.

**(8) Self-conditioning guidance** [C generation_flung.py:32, 183, 191-194, 201;
modeling_flung.py:302-311, 419-430]. `SELF_COND_GUIDANCE = 1.0`, commented "1.0 = no second
forward pass": the released model is the distilled student, sampled with ω = 1 [P 1069]. What the
code does is plain self-conditioning: the hint is zeros on the first step (183) and the previous
step's x0 afterwards (201); `_embed_inputs` concatenates [x_t, hint], applies `self_cond_proj`,
then no input normalization (419-430). Clean context is forwarded with itself as the hint (149-
156).

**(9) The flow-map conditioning** [C modeling_flung.py:345-351, 399-407, 480-481, 509-510;
generation_flung.py:193, 204-205]. `_time_cond(t, t_ref)` returns time_embed(t) plus
ref_time_embed(t_ref) times the indicator [t ≠ 0]: the model is told both where it is (t) and
where it must land (t_ref = t_next at every sampling step). With `return_flow=True` the forward
also returns `r = flow_velocity_head(h)`. But in the released sampler r is never used: the Euler
jump that would use it, `x = x + ((x − x0) / t + r) (t_next − t)` (204-205), is in the branch
taken only when `t_next <= EPS_MIN = 0.001`, and the grid's last level is T_MIN = 0.01, so the
branch is unreachable under the fixed constants [X; C generation_flung.py:30-31, 115, 202]. The
sampler's docstring (177-179) describes that jump as if it ran. In the release the flow map acts
through the target-time conditioning and the distilled weights, not through a velocity residual.

**(10) What `embed_scale` 1.2 and `embed_init` sphere do** [C modeling_flung.py:288-297, 373-397;
configuration_flung.py:42-43]. `clean_state_from_ids` normalizes each embedding row and multiplies
by 1.2, so every clean position has norm exactly 1.2, the paper's c [P 359]. `expected_state_from_
logits` does the same with the probability-weighted average of normalized rows. The stored table
is raw and learned; the normalization is applied at every use (380-389, cached under no-grad),
which is Equation 9 with c in place of sqrt(de): the model cannot buy signal-to-noise ratio by
growing rows. `embed_init = "sphere"` initializes rows to normalized Gaussian vectors, uniform on
the unit sphere [P 295]; in the release this only matters when the model is built from scratch,
because `_init_weights` is empty and the released weights cover every tensor (264-266). The output
head is a separate Linear with bias, not tied to the embedding table (`tie_word_embeddings:
false`), so the readout is a free head, not nearest-vertex decoding; nearest-vertex is only the
analysis device of Proposition 1.

**(11) What is frozen.** Nothing, at inference: the port has no training path. The config flag
`freeze_embed` is false [C config.json:21] and is stored but never read by the modeling file [X,
search]; the paper says the token embeddings were frozen during DPO and GRPO [P 1236, 1257-
1258]. The released config therefore records the pre-training state of that switch, not the post-
training one.

**(12) Where the code contradicts or refines the paper.** Kept apart on purpose:

| Point | Paper or card | Code |
|---|---|---|
| transformers version | README: "tested with 4.57.6" | config.json: `"transformers_version": "5.13.0"` |
| Dataset licences | README: "with mixture weights and licenses, is in the paper's data appendix" | the paper's Tables 4 and 5 have weights only |
| Stop token | Table 6: "Block ends: full grid or ES"; docstring: stops after the block containing `<|im_end|>` | stop id 151645 in code; 151643 recorded as eos/pad in config and `FIXED_SAMPLER`, unused; a block also ends at the budget |
| Grid lower end | "linear time grid" | from 1.0 to T_MIN = 0.01, with EPS_MIN = 0.001 as a floor elsewhere |
| Flow-map residual | Equation 12 trains jumps conditioned on the target time | target time is fed (`t_ref`); the velocity residual r is computed but unreachable |
| Last step | "except at the last step, which decodes x̂0" (P 1105) | returns the argmax of the readout logits at the last step (195-199), which with an untied head need not equal the nearest vertex of x̂0 |
| Readout | Proposition 1 assumes nearest-vertex decoding over normalized rows | a free Linear head with bias, untied from the table |
| Clean context | "the prompt and preceding clean answer blocks are held fixed" (P 1126) | forwarded at t = 0 with itself as the self-conditioning hint, cached per layer |
| Training machinery | semi-AR block-causal mask, Self-Flow teacher, EMA | none ported; `doc_ids` gives only a document-bidirectional mask (450) |
| Embedding freeze | frozen in DPO and GRPO | `freeze_embed: false` in config.json, never read |

---

## G. What it means for us, ranked by directness

Recall the walls (END_PRODUCT_PATH.md section 0): NCM fundamentals stay; our compute and measured
priors stay; must run and train locally; no full language model from the ground up; follow our
math or offer better. Our writer today: a head on the frozen body's features; for each of 32
levels it outputs a distribution over 4,096 codes for each of the level's units, teacher-forced
on the dictionary's codes of the true page, cross-entropy at every level, one pass covering all
levels; three context arms: span (10 to 25 percent of the page removed and marked), head64, none
[M WRITER_EXP_DESIGN.md section 0]. Level sizes 1, 1, 2, ..., 1024, 5,109 codes a page [M
WRITER_EXP_DESIGN.md section 1]. NCM's own conditioning corruption replaces a fraction of the
conditioning codes by uniform codes [M NCM_DEEP_DIVE.md lines 40-45].

### G.1 Rank 1. The "input gives the answer away" diagnostic, applied to the writer's loss

PROVEN in the paper: a reader that can recover the clean token from the input alone stops
learning; recovery at the noisiest level is the alarm (0.71 in the failure, about 0.04 in the fix),
and the mass must sit where "the readout must fuse partial evidence with the language prior" [P
359-382, 258-280].

MEASURED HERE, in W1's own definitions: in the span arm a contiguous span of 102 to 256 tokens of
a 1,024-token page is removed from the context and the target is the true page [M
WRITER_EXP_DESIGN.md section 3]; the loss `loss_all` is spread over all 5,109 units, `loss_span`
over the units overlapping the span (section 5). So 75.0 to 90.0 percent of the finest level's units
lie outside the span and their answer is in the context [X: (1024 − n)/1024 for n = 102..256];
at a level with 137 units (7.47 tokens a unit) a span covers 13.6 to 34.2 units and the rest are
outside [X]. In FLUNG's vocabulary, `loss_all` puts most of its mass below the boundary.

HYPOTHESIS (H1): at equal steps, a writer trained on `loss_span` (or on a span-weighted loss)
reaches higher code accuracy on span units and higher end-state tokens-right on span positions
than the same writer trained on `loss_all`; the non-span units need little training because their
answer is in the context. Falsifier H1 in section H.

What the "embedding radius" would be for our code embeddings. The formula needs additive Gaussian
noise on rows of fixed norm that point in independent directions. Transposed by arithmetic to our
geometry: for a codebook of 4,096 codes in 384 dimensions, 2 ln|V| = 16.64, r* = 4.170, λ* = 2.856,
and t* = 0.2235 at c = 1.2 against 0.8245 at c = sqrt(384) [X]; for the 151,936-word readout in
384 dimensions, t* = 0.1922 against 0.7953; for the body's 1,536-wide states, 0.1960 against
0.8884 [X]. But our corruption is not Gaussian and not additive: NCM's replaces whole codes by
uniform codes, and W1's span arm removes tokens and marks them. With uniform replacement at rate
ρ, a direct reader of the corrupted input recovers exactly the (1 − ρ) clean positions; there is
no band, the "boundary" is the whole interval and the quantity that matters is different: how much
of level k's target is already determined by the surviving coarser codes. That is a measurement,
not a formula (falsifier H1b). The lesson that does transfer without translation: every vector
that carries the answer into the writer should have a controlled scale. W1 L2-normalizes the body
features (raw norm about 234, read through its direction) [M WRITER_EXP_DESIGN.md section 4; M
NCM_HEAD_PLACEMENT.md section 2], but `recon`, the pooled reconstruction fed to `recon_proj`, is
not normalized; its scale is whatever the codebook produced. HYPOTHESIS (H5): logging and, if it
drifts, normalizing it prevents a quiet version of the paper's failure.

### G.2 Rank 2. The variable first block against our span-authoring question

PROVEN: training with the first block of random length r ~ U{1..C} makes every prompt length end
on a boundary seen in training [P 473-476]; the authors name the open problem themselves: the
model still cannot choose the block size [P 673-680]. Semi-autoregressive generation in FLUNG is
append-only: the context is a clean prefix, the new block is denoised at the end [P 458-473].

Our side: END_PRODUCT_PATH.md section 7.1 makes span authoring "the first design question for the
writer" (88.7 against 8.2 percent chance of a clean result, median 49-token edit against the whole
page, at the dictionary's ceiling) [M]. W1 already randomizes the span's start over every offset
and its length over 10 to 25 percent [M WRITER_EXP_DESIGN.md section 3]: that is the training half
of FLUNG's trick, already in place. Two things FLUNG does not give us: it never infills in the
middle (our context is prefix and suffix with fill-in-the-middle markers, which our body is
trained for and FLUNG is not), and its way of making the reply land on a boundary (shifting the
prompt by up to 127 positions) cannot be copied, because our unit grid is fixed by the codebook.

HYPOTHESIS (H2): the direct transplant of FLUNG's split between "clean context held fixed" and
"block being written" is to feed the true codes of the non-span units as given input and author
only the span's units. W1's inference loop instead writes every unit of every level [M
WRITER_EXP_DESIGN.md section 4]. Because the levels are block-diagonal and talk only through the
running reconstruction, the given units would enter through the pooled reconstruction and the
context term, exactly as NCM's generator consumes its prefix [M NCM_HEAD_PLACEMENT.md section 1].
Falsifier H2. A second, smaller transfer: FLUNG's limitation is an argument for predicting the
span (start and end) as its own level, which NCM_HEAD_PLACEMENT.md section 6 already lists as
level 3; not needed for W1.

### G.3 Rank 3. Unit-test reward environments as the concrete form of the owner's judge

PROVEN: Table 10 [P 1280-1281]: "Function completion", reward "fraction of passing unit tests",
64k prompts, 512 max tokens; "Function synthesis", same reward, 64k prompts, 256 max tokens;
both with KL weight 0.1 and floor t_min 0.7. Table 9 [P 1144-1145]: 44.5k and 239k DPO pairs from
those two environments. Rewards for code and math need no language model: unit tests and reference
answers [P 549-551]. DPO pairs for code: y_w passes all tests, y_l is the failing sample with the
highest test-pass fraction [P 1187-1189]. The online stage raised the code and math mean from 50.8
to 56.8 after DPO had raised it from 41.4 [P 530-531, 626-628].

The owner's idea [OWN]: a data-sets-free engine where a judge runs the generated code and scores
speed and correctness, so the model learns to write proper code; and corrupting correct code
gradually as the training signal. What FLUNG supports in it: an execution-based, graded reward
(fraction of tests passing) gives a group of rollouts something to differ on even when none passes
everything, which is what GRPO needs; and on-policy beats offline for code. What FLUNG does not
support: it is not data-free (64k to 129k prompts an environment, 321k for the four code and math
pools [X]); it has no speed reward; its chat judge is a 122B model that does not run here [P
1276]. The data-free cousin on record is Absolute Zero [M GENERATED_PROBLEMS_AND_JUDGES.md, lines
16 and 40]; complexity judging exists as a tool and not yet as a reward (BigO(Bench) [M, lines 15
and 33]). The owner's gradual-corruption picture [OWN] is the schedule question of section B.8:
where to put the training mass between "mostly right" and "garbage"; the paper's answer is a
measured boundary with most mass on the hard side and thin tails on the easy side [P 359-382].

Our cost reality [M END_PRODUCT_PATH.md section 6.2]: a sample costs 0.2 to 0.5 seconds of writer
and readout, the tests dominate at 5 to 60 seconds a run in Docker, so 240 to 5,800 samples an
hour with 4 to 8 runners; the owner's standing rule is to measure the verification cost per 1,000
episodes before choosing the source. FLUNG's scale: 4,096,000 rollouts of a 7.9B model [X]; at
our recorded throughput that is 29 to 711 days of verification [X], against their 1,000 steps. So
our GRPO, if any, will run on pools of thousands, not tens of thousands. HYPOTHESIS (H4): with a few thousand verified problems and a graded test-pass
reward, GRPO on the writer alone (frozen body) moves pass@1 on held-out problems; otherwise
rejection sampling on verified samples is the fallback, which END_PRODUCT_PATH.md section 6.1
already ranks as step 3 of the ladder.

### G.4 Rank 4. The one-readout proxy and the anchor term, for our GRPO-on-codes plan

PROVEN: Equations 24 to 27, 13, 14, Algorithm 1 [P 1156-1262].

Not needed by us: the proxy exists because a flow model has no tractable likelihood. Our writer is
autoregressive over levels and parallel within a level, so a page's log-probability is an exact
product over levels and standard GRPO applies [M END_PRODUCT_PATH.md section 6.2]. We keep the
exact quantity; this is a case where our math is already the better one.

What transfers:
- Skip groups without variance: advantage 0 when the group's reward standard deviation is at most
  1e−6 [P 1221-1222]. With a binary pass/fail reward and a weak writer most groups are all-fail
  and give no gradient; a graded reward (fraction of tests passing) keeps the variance, which is
  what FLUNG's code environments use.
- Degenerate answers get the lowest reward [P 1220]: for code, a sample that does not parse, does
  not run, or times out.
- Share the random draws within a group: FLUNG draws one (t, ε) per prompt and reuses it across
  the policy, the reference, and all rollouts "so that the noise of the single draw cancels in
  their differences" [P 1167-1169, 1253-1255]. Our analog: if the conditioning corruption or the
  span is randomized during rollouts, use one draw per prompt group so advantages reflect the codes,
  not the corruption.
- No clipping by construction: one optimizer step per batch makes the ratio 1 and the clip
  inactive; the method is REINFORCE with group-normalized advantage [P 1246-1248]. Our recorded
  stabilisers for long agent runs point the same way (clip higher, no KL term, no reward
  standardisation, leave-one-out advantage) [M END_PRODUCT_PATH.md section 6.2].
- The KL penalty k(d) = e^d − d − 1 is the k3 estimator on the energy drift [P 1249-1251]; for us
  the standard per-token KL would play that part, and our notes prefer no KL term.
- The anchor: DPO needs a cross-entropy term on the chosen answer (λ = 0.3 general, 0.15 chat) to
  avoid likelihood displacement [P 527-529, 1232-1235]; GRPO adds it only to correct rollouts with
  positive advantage, weight 0.2 [P 1251-1252]. Our analog is already on the ladder as "replay of
  verified samples" (RLEP) [M END_PRODUCT_PATH.md section 6.2].
- Evaluate the signal where the input does not give the answer away: the code and math floors
  t_min = 0.7 are far above the boundary t* ≈ 0.197 "because below it the noisy state alone
  determines each token and the energy carries no signal" [P 1177-1178, 1280-1283; X]. For us:
  score the writer's log-probability on span units, not on the whole page (the same conclusion as
  G.1, from the post-training side).

### G.5 Rank 5. The failure case as a list of what to log from day one

PROVEN: the three symptoms and their numbers [P 258-280]. Our analogues, as logging requirements
for the writer runs (H5):
- Scale of every carrier: per level, the norm of `recon` (pooled reconstruction), of
  `recon_proj(recon)` and of `ctx_proj(feats)` [M WRITER_EXP_DESIGN.md section 4 for the names].
  Any of these growing while the span loss falls is the paper's first symptom.
- Recovery of the target from the input alone: per level, the token accuracy of the dictionary's
  readout of the cumulative reconstruction through level k − 1, restricted to span positions (how
  much of level k's answer is already in the input). Levels where this is high are "collapsed" in
  the paper's sense; the writer's informative band is where it is low.
- Span accuracy and non-span accuracy reported separately, never one number: W1 already computes
  `acc_all` and `acc_span` [M WRITER_EXP_DESIGN.md section 5]; the diagnostic is the gap between
  them. A run whose `acc_all` rises while `acc_span` stays low is learning to copy the context.
- Fraction of positions changed per step: for a level-autoregressive writer, the number of span
  tokens each level changes in the cumulative readout. A level that changes nothing is a
  candidate to merge with its neighbour, which is the owner's fewer-levels proposal [M
  NCM_SCALE_AND_LADDER.md lines 219-221].

### G.6 Rank 6. Can a 7.9B non-commercial model be a teacher or a body here?

License [C LICENSE:116-117; README.md:152-154]: non-commercial only; commercial use and production
are out of scope. Whether any part of Chintak is meant for commercial advantage is the owner's
call, not stated in the documents read; if it is, the weights are out. Whether model outputs used
as training data fall under the licence is not addressed in the part of the licence read.

Under the walls:
- Wall 2 (hardware): 16.82 GiB in bf16; the 3060 is 4.82 GiB short; the XTX fits it with at most
  about 9,200 tokens of context at 3 GiB spare, and the trained 16,384 does not fit [X].
- Wall 3 (run and train locally): inference on the XTX is plausible (PyTorch SDPA, bf16 autocast
  on the `cuda` device type; nothing AMD-specific in the code; not tested). Fine-tuning is not
  what the release supports: no losses, no training mask, no checkpointing; the paper's own post-
  training used a DPO batch of 1,024 and 512 prompts x 8 rollouts a step.
- Wall 4 (no full model from the ground up): FLUNG is a from-scratch 1T-token model; using it
  would not be training one, but it is a different fundamental (a continuous flow over tokens),
  not NCM.
- Wall 5 (our math): as a body it would feed the writer with the hidden states of a DiT trained
  for denoising, with no causal code context; its base multiple-choice scores trail LLaMA3 8B
  (MMLU 48.65 against 65.45) [P 1083]. As a teacher its code quality after post-training is
  HumanEval 71.7, HE+ 67.1, MBPP 57.7 at 64 steps [P 619], but it is five times our body's size and
  would only be usable in the non-commercial case through execution-verified outputs, the SWE-
  smith pattern already in our ladder [M END_PRODUCT_PATH.md section 6.1].

Verdict: a reference to learn from, not a part of the system.

### G.7 Rank 7. Step distillation, from 32 passes to few

PROVEN: Equation 12 and the Table 2 rows (64 steps 2 tokens a forward, 32 steps 4, within about 2
points), Figure 6 includes a 16-step student, and the 13x of the abstract is 256 forwards a block
against 19.7 [X]. The teacher's cost was the problem: each of its steps was a full forward of an
8B model over the block, twice over because of guidance.

For us [M END_PRODUCT_PATH.md sections 3B and 4]: the writer's 32 passes cost 0.1 to 0.4 seconds
because each pass attends only to its own level's units; the cost sits in the 5,109 codes, not in
the passes; launch overhead is about 1.2 milliseconds a pass. Distillation from 32 passes to few
therefore answers a latency question we do not have. Where the mechanism could still matter
[HYPOTHESIS, H3]: NCM reports that errors accumulate across levels and that intermediate quality is
not monotonic [M NCM_DEEP_DIVE.md lines 49-52]; a student conditioned on a target level and
trained to the teacher's codes at that level would skip the intermediate accumulation. A cheaper
first check is the per-level flip rate of G.5: levels that change nothing can be merged without
any distillation. Guidance distillation has no analogue for us (we use no guidance).

### G.8 Rank 8. Early stopping and the committed readout

PROVEN: n = 4 unchanged steps lifts tokens a forward from 2 to 4.8 and from 4 to 6.5 at a cost of
at most 1.9 points [P 619-620; X]. For us there are no refinement steps inside a level to stop
early, so nothing to transplant unless a refinement loop is added later. The committed readout is
the raw argmax; temperature and top-p shape only the expected state that continues [C
generation_flung.py:195, 201]. If the writer ever carries a soft reconstruction forward (NCM's
"soft decisions" [M NCM_HEAD_PLACEMENT.md section 6]), FLUNG's choice is the same shape: hard
commit by argmax, soft state for the next step.

### G.9 A token-level fact

FLUNG's `vocab.json` is byte-identical to our body's (Qwen2.5-Coder-1.5B): same sha256 prefix
ca10d7e9fb3ed185, 151,643 entries [X, both files hashed]; `merges.txt` differs [X]. The special
ids match ours: `<|endoftext|>` 151643, `<|im_end|>` 151645, the four fill-in-the-middle markers
151659 to 151662 [X, FLUNG's tokenizer.json; M WRITER_EXP_DESIGN.md section 2]. Whether the same
text tokenizes identically under both tokenizers was not tested. Consequence: FLUNG's embedding
table (151,936 x 3,584, radius 1.2) is index-compatible with our token ids, so its learned rows
could be compared with our body's, if ever wanted under the non-commercial licence.

---

## H. Falsifiers: cheap measurements on our side

Each states what is read, what is computed, and which result counts against the hypothesis.

**H1 (G.1): span-weighted loss against all-unit loss.** Pre-check, CPU, arithmetic only: from the
level list, the share of level-k units outside a 102-to-256-token span: at the finest level 75.0
to 90.0 percent; at coarser levels the same minus at most two boundary units [X]. The test itself
is the G2 A/B: two writers, `loss_all` against `loss_span`, equal steps, same cached features;
read `acc_span`, `acc_all`, A_writer on span positions. Against: `loss_all` matches or beats
`loss_span` on span accuracy at equal wall-clock.

**H1b (G.1, G.5): the informative band per level.** CPU with the frozen release (read-only):
64 held-out pages a language from `data/stack_v2/eval_v2.npz`; teacher codes by `z_to_idx`;
cumulative reconstructions by `idx_to_zhats`; readout of `z_hats[k]` for k = 0..31; token
accuracy on span positions (W1's seeded spans) against k. Read: the curve. Against the "mass to
the coarse levels" reading: recovery on span tokens from levels below k is already above 80
percent for most k, which would say the fine levels are doing the identifying and deserve the
mass. Against the leak worry: the curve starts high at k = 0.

**H2 (G.2): given-region transplant.** G2-sized, not CPU: a third arm in which the non-span units
carry their true codes into the reconstruction and only span units are authored, against the
all-authored arm. Against: span accuracy not above the all-authored arm at equal steps, or the
given codes unused (ablate them at test time and see no change).

**H3 (G.7): level merging before any distillation.** CPU with the release: for 64 pages, readout
of `z_hats[k]` against `z_hats[k−1]`, count changed tokens per level. Against the need for
distillation: ten or more levels change fewer than, say, one token in a thousand; those merge
for free. For the need: if most levels still change many tokens, fewer passes cost quality and
only a trained jump could recover it.

**H4 (G.3): unit-test reward at our scale.** The owner's standing measurement first: verification
cost per 1,000 episodes on this machine and in Docker [M END_PRODUCT_PATH.md section 6.2]. Read:
seconds per episode, episodes per day. Scale to compare against: even a small run of 1,000 steps
with 8 prompts a step and 8 rollouts each is 64,000 rollouts, which at the recorded 240 to 5,800
samples an hour is 11 to 267 hours of verification [X]. Against GRPO: the measured cost puts that
run beyond the card's available days, or most groups come back all-fail (zero advantage) once the
easy prompts are exhausted; then rejection sampling on verified samples is the stage, not GRPO.

**H5 (G.1, G.5): the scale and recovery logs.** From the first writer run: per level, the norms
of `recon`, `recon_proj(recon)` and `ctx_proj(feats)`; `acc_span` against non-span accuracy; the
cumulative recovery of H1b. Against the failure case applying to us: none of the norms drifts and
`acc_span` rises at the same rate as non-span accuracy; then the paper's failure is not ours and
no normalization is needed. For: a norm that grows while span loss stalls, with non-span accuracy
near the dictionary's ceiling and span accuracy flat.

**H6 (G.1): does the decodability formula transfer to our codebook?** CPU, numpy: for a few
levels, take the release's code vectors (4,096 x 384), normalize rows, add Gaussian noise at a t
grid, decode to the nearest row, measure recovery against t. Against: recovery stays above 50
percent well past the predicted t* (0.2235 at c = 1.2), meaning the codes are clustered and the
independent-directions assumption fails; then our boundary must be measured, never computed.

**H7 (G.2): leak test for the span arm.** CPU with the body in float32 (6.1 GB) [M
WRITER_EXP_DESIGN.md section 8a] or cached features: `propose()` accuracy on span tokens with the
span removed (arm span) against a control with the span left in. Expected: low against near 100
percent. Against the arm's cleanliness: span-arm accuracy close to the control, which would mean
the markers or the suffix leak the span.

---

## I. Sources: what was read, and what was not

**Paper.** "Towards Training Your Language Flow Model from Scratch". Adnen Abdessaied, Ravichandra
Addanki, Axel Sauer, Dustin Podell, Robin Rombach. Black Forest Labs. arXiv:2612.06003v1 [cs.CL],
3 Dec 2026 (preprint dated December 4, 2026). Text: `cache/papers/2612.06003v1.txt`, 1,455 lines,
read in full in seven pages (references at 704-877 skimmed for names only; qualitative examples at
1264-1450 skimmed). HTML markdown: `~/.hermes/cache/web/arxiv.org-828cec60cb.md`, 611 lines, read
in full; used for wording where the two-column extraction interleaves lines; its math is stripped.

**Hub repository.** `black-forest-labs/flung-8b`, local copy `cache/papers/flung-8b-code/`. Read in
full: `modeling_flung.py` (514 lines), `generation_flung.py` (285), `configuration_flung.py` (118),
`config.json` (75), `generation_config.json` (8), `README.md` (174), `NOTICE_TOKENIZER` (9).
Partly: `LICENSE` (408 lines; lines 1-60 and the lines defining NonCommercial at 116-122 and the
Section 2 heading at 142-148, by search). Tokenizer files: only the added-token ids and count from
`tokenizer.json` (22 added tokens), the entry count and sha256 of `vocab.json` (151,643 entries),
the sha256 comparison of `merges.txt`, and `tokenizer_class`, `eos_token`, `pad_token`,
`model_max_length` and the presence of a chat template from `tokenizer_config.json`. The hub page
and the file listing were fetched once (model card text identical to `README.md`; file sizes from
the hub API: `model.safetensors` 18,064,204,440 bytes).

**The owner's notes, read to position this paper.** In full: `docs/research/END_PRODUCT_PATH.md`
(353 lines; timing numbers in sections 3 to 5, the span-versus-page table in section 7.1, the
supervision ladder in section 6), `docs/design/NCM_HEAD_PLACEMENT.md` (249 lines; the "fresh head
loses the prior" entry 60.5 against 66.0 in section 7, state norms in section 2, the recipe in
section 6), `docs/handoff/WRITER_EXP_DESIGN.md` (341 lines; the writer's structure in sections 3
to 6), `docs/research/GENERATED_PROBLEMS_AND_JUDGES.md` (48 lines). In part: `docs/research/
NCM_DEEP_DIVE.md` (lines 1-60: the NCM definition, sizes, recipe, conditioning corruption),
`docs/design/CODEBOOK_V2.md` (lines 6-16 and 70-98: the ruler, level sizes, 5,109 codes),
`docs/research/NCM_SCALE_AND_LADDER.md` (lines 215-227: the fewer-levels proposal).

**Computed here** (scratch, `~/.hermes/cache/scratch/flung_check.py` and `flung_check2.py`; every
formula is written inline where the result is cited): t*, r*, λ* for both of the paper's widths
and for our codebook, readout and body geometries; the parameter count from `config.json`; bf16
and fp32 sizes; K/V cache per token and the context that fits each card; grid spacing and
backtrack coefficients; forwards per block from tokens a forward; the 13x of the abstract; the
Table 2 deltas; mixture sums; Table 9 and Table 10 sums; GRPO rollouts; the span mass split; the
sha256 of both `vocab.json` files.

**Not read, not done.** The paper's figures as images: Figures 1, 2, 3, 4, 5, 6 and 8 are known
only through the labels that survived text extraction; the per-task values of Figure 5 and the bar
values of Figure 6 are not in this study. The cited papers (Sigma, LangFlow, RePlaid, d1,
Diffusion-DPO, Flow-GRPO, wd1, SPG, Categorical Flow Maps, Discrete Flow Maps, Self-Flow, CDCD,
Analog Bits) were not opened; what is said of them here is the paper's own summary. The model
weights: not downloaded, not loaded, not run; no GPU touched; no service or process started or
stopped. The licence text between lines 61 and 408 beyond the searched passages (attribution
wording, share-alike terms, how "Adapted Material" is defined for model outputs). Whether identical
text tokenizes identically under FLUNG's and our body's tokenizer (`merges.txt` differs). Any
documentation behind the hub's generic vLLM, SGLang and quantization panels. The owner documents
not named above (`FAILURE_LOG.md`, `CEILING_AND_LEVERS.md`, `docs/research/lit/*`, the gym and
harness designs). The paper's µ_ref, batch sizes, warm-up lengths and step counts for mid-training
and SFT: not stated in the text, so not here.
