# Sheet: ib8gTuBLf4w
STATE: complete (transcript read whole, 1,376 lines; paper pdf fetched, pdftotext, read end to end, 2,342 lines)

## 1. The talk
1. id: ib8gTuBLf4w.
2. Title: "S27 | From Interface to Inference: Eliciting Any-Order Inference from Any-Order Models".
3. Channel: Discrete Diffusion Reading Group.
4. Speakers as heard: "Jayun" (first half, FlexMDM) and "Singun/Singan/JM" (second half, LatentMDM) — captions garble names; paper co-first authors are Seunggeun Kim, Jaeyeon Kim, Taekyun Lee, Yuyuan Chen (txt 5).
5. Length: last transcript timestamp 53:00.
6. Upload date: not found (not in transcript).

## 2. The paper
1. Title: "From Interface to Inference: Eliciting Any-Order Inference from Any-Order Models".
2. Authors: Seunggeun Kim, Jaeyeon Kim, Taekyun Lee, Yuyuan Chen, Yilun Du, Sham Kakade, Sitan Chen (UT Austin + Harvard; verified on arXiv abstract page, citation_* meta tags).
3. arXiv id: 2607.26504, v2 dated 9 Aug 2026 (txt 15); preprint, no venue stated.
4. Link: https://arxiv.org/abs/2607.26504; code: github.com/SeunggeunKimkr/genuine-any-order (txt 38).
5. How read: curl of https://arxiv.org/pdf/2607.26504, pdftotext -layout, read end to end in 6 pages (all 2,342 lines), appendix B–E included.

## 3. The idea in plain words
1. Masked diffusion models (MDMs) are trained to predict any masked token under any mask pattern: an any-order interface.
2. But with confidence-based decoding the order collapses to left-to-right (L2R): the model knows WHAT token must appear but not WHERE — positional uncertainty.
3. Fix 1 (FlexMDM): let the model also INSERT tokens during generation, so unmasking no longer fixes a token's final position.
4. Fix 2 (LatentMDM, the main contribution): run masked diffusion over segment-level latent vectors (one per line); choose which segment to reveal next.
5. Result: both models show genuine non-L2R generation; LatentMDM's segment-order search beats L2R/random segment orders.

## 4. TRAINING
1. MDM baseline: mask a uniform random n of L tokens; cross-entropy on the truth at masked positions; unmasking posterior is the unique minimizer (txt 136-148).
2. FlexMDM: corruption = masking AND deletion (two schedules αt insertion, βt unmasking, a=b=1.7, txt 1631-1634); model predicts per-gap log expected insertion count gθ and per-slot posterior fθ (txt 1596-1629, Eq 1 txt 1605-1622).
3. FlexMDM init: Dream-Coder 7B + new insertion head + AdaLN time embedding; full fine-tune, 50k steps, global batch 576, ≈2.6M Python sequences (txt 415-423, 1685-1690).
4. LatentMDM: encoder Eϕ (bidirectional + mean pool) maps each line to one 512-d latent; latent MDM fθ does segment-level masking; small causal AR decoder Dψ reconstructs each segment token by token; all three trained jointly in one stage (txt 447-479, 2141-2159).
5. LatentMDM loss: AR cross-entropy on masked segments' true tokens (teacher forcing within segment), conditioned on the model's own predicted latents for masked slots (txt 464-477, 2204-2209).
6. Self-conditioning on own predictions: none stated; only truth (teacher forcing) at token level in both models. (LatentMDM's decoder sees its own predicted latents during training — a latent-level feedback, txt 464-477 — but no self-conditioning mechanism like diffusion self-cond is stated.)
7. Data: FlexMDM — OpenCodeInstruct (1.85M kept of 5M), rStar-Coder (81K+369K), KodCode-V1-SFT-4o (209K), opc-sft-stage2-educational (118K), ≈2.6M total (txt 1675-1684). LatentMDM — TinyGSM, lines as segments, Ls=16, seg len ≤32 (txt 507-508, 2078-2086).

## 5. INFERENCE
1. MDM: start fully masked (or prompt+mask); each step pick subset S of masked slots, sample tokens there; confidence = max prob / top-2 margin / negative entropy (txt 155-173).
2. FlexMDM: alternate unmasking (top-k confidence, Poisson count of how many) and insertion (Poisson count per gap from gθ, txt 389-399, Alg 1 txt 1967-1996); 512 sampling steps; length cap 768 (HumanEval) / 1100 (MBPP) (txt 1936-1938).
3. FlexMDM extra knobs, all inference-only: time reparameterization lets the insertion schedule change without retraining (ã=2.9 at inference, txt 1644-1674); insertion temperature Tins tempos placement, count-preserving (txt 2016-2028).
4. LatentMDM: all 8 segments start masked; every masked segment tentatively decoded in parallel by the AR decoder; score = length-normalized token log-likelihood; commit top-k (default k=1), re-encode committed segment with Eϕ, repeat (txt 480-493, Alg 2 txt 2178-2202).
5. Early stop / confidence rule: none — both run a full fixed schedule to the end; no stopping rule is stated anywhere.

## 6. THE LOOP
1. LatentMDM: yes — one commit-per-step loop, Ls/k turns. NEW each turn: the just-committed segment, re-encoded and written into the context (txt 489-491).
2. Measured about it: confidence segment choice beats L2R and random segment orders by more than 6% on GSM8K pass@K — same model, only the order policy differs (txt 529-534; Table 7 txt 2262-2268: 45.5 vs L2R 41.3, random 40.3).
3. LatentMDM beats AR, MDM, S-FLM, DUO at matched wall-clock by 5.5% at batch size 1 (txt 535-538).
4. Nothing proven theoretically about the loop; the measured signature is that LatentMDM commits high-mass low-localization tokens that MDM leaves undecoded (Fig 5 right, txt 511-516).
5. FlexMDM "loop": each turn insertion opens new masks (Poisson draw, new noise); measured via tree metrics CBC/RUB/OBW (txt 426-435, D.3 txt 1780-1931).

## 7. EARLY ERRORS
1. MDM: a committed token cannot be reverted (talk 11:24-11:33); positional uncertainty then misplaces it; no repair.
2. FlexMDM: partial repair — insertion lets later steps shift earlier tokens' positions (txt 357-363); but wrong unmasked token values are never revised.
3. LatentMDM: no repair — committed segments are never reworked; committing k>1 segments per turn "can amplify early selection errors" (txt 2286-2289).
4. Self-correction is explicitly left to future work (txt 581-584).

## 8. COST
1. FlexMDM fine-tune (7B): ≈1150 GPU hours = 3 days on 16 H100s; 50k steps, batch 576 (txt 423, 1689-1690).
2. LatentMDM pretrain (125M): ≈3 days on 4×80GB A100s; 500k steps, global batch 256 (txt 509-510, 2216-2217) ≈ 288 A100-hours.
3. LatentMDM sizes: encoder 6.8M, fθ 34.1M + 77.6M tied embedding, decoder 6.8M (Table 8, txt 2300-2324).
4. Inference vs AR: one LatentMDM pass ≈ half the AR latency even with KV caching (txt 536-538); talk said "3.6 times faster" (30:49-30:57) — discrepancy, see 15.
5. FlexMDM inference: 512 steps (txt 1936); no wall-clock vs AR given.
6. Quality lost vs native order: FlexMDM trails Dream-Coder at pass@1 HumanEval by 8.00 points (50.65 vs 58.65, Table 5 txt 1998-2010) and HumanEval+ by 7.28 (46.61 vs 53.89); ahead at pass@16 (+1.22 HumanEval 92.07 vs 90.85; +2.43 HumanEval+ 87.80 vs 85.37); MBPP pass@1 64.70 vs 64.53 ahead only with Tins=0.6; MBPP+ pass@16 behind 1.32 (80.69 vs 82.01); "trails ... by ≤1.6 points at k≥2 on MBPP" (txt 1946-1947).

## 9. KEY NUMBERS (each with pin = paper txt line unless noted)
1. Confidence-decoding collapse: Top-K vs L2R ASTD 0.8320 valid pairs (DiffuCoder-base, HumanEval) vs Random-vs-L2R 0.5583 (Table 1, txt 1276-1279).
2. RL-trained planner still collapses: dUltra Planner-vs-L2R ASTD 0.8962 vs Random-vs-L2R 0.3085 (Table 1, txt 1310, 1314).
3. Positional uncertainty: tokens with high mass m(v) but low LOC stay undecoded; committed tokens have low mass, high LOC (Fig 3, txt 301-331; same on Dream, DiffuCoder, LLaDA, txt 1425-1431).
4. FlexMDM any-order: split-only RUB 0.468 HumanEval / 0.464 MBPP vs Dream-Coder 0.066 / 0.011 — near-zero revisits for the MDM (Table 4, txt 1900-1931).
5. FlexMDM pass@1 HumanEval 50.65 vs Dream-Coder 58.65; pass@16 92.07 vs 90.85 (Table 5, txt 1998-2001).
6. LatentMDM > 6% over its own L2R/random order variants (txt 530-531; Table 7: 45.5 vs 41.3/40.3, txt 2263-2267).
7. LatentMDM + 5.5% over AR/MDM/S-FLM/DUO at matched wall-clock, batch 1 (txt 535-536).
8. LatentMDM latency ≈ 1/2 of AR with KV cache (txt 536-538).
9. Costs: ≈1150 GPU hours (FlexMDM, txt 423); 500k steps, 3 days on 4 A100-80GB (LatentMDM, txt 510, 2216).
10. Tins=0.6 lifts MBPP pass@1 +2.5 over Tins=1 (62.22→64.70, Table 6, txt 2038-2040).

## 10. JUDGING
1. Code: pass@k by unit-test execution, 30-second limit per sample, Dream-Coder grading pipeline (txt 1943-1945).
2. Structure: ASTD/TSED/Coarse — normalized tree-edit similarity of Python ASTs, anonymized identifiers, best-match over 32 L2R reference samples (txt 249-277, B txt 1115-1226).
3. Math: GSM8K zero-shot, greedy; pass@K vs wall-clock on one A100 (txt 2269-2270, 2257-2258).
4. Judge model: none (no LLM judge); judges are unit tests and exact answers.
5. Metric caveats the authors state: generated test-case nodes "may confound" tree metrics, so they sanitize (txt 1890-1894); Dream-Coder baselines sampled at temperature 1.0 for pass@k while FlexMDM uses 0.1 (txt 1938-1942) — an asymmetry to watch; talk adds pass@1 plotted at near-zero temperature vs pass@K at temperature 1 (45:40-47:00).

## 11. LIMITATIONS (authors' own)
1. "More flexible inference procedures require additional design choices and may require extra care to ensure training and sampling stability" (txt 572-574).
2. Mainly Python code; transfer to broader domains, modalities, scales open (txt 574-576).
3. FlexMDM does not uniformly dominate Dream-Coder-7B; headroom small, insertion noise hurts small k (txt 1946-1954); Tins must be tuned per benchmark (txt 2066-2068).
4. LatentMDM needs training from scratch; no pretrained base exists (txt 117-119, 566).
5. Learned unmasking policies: only one public planner checkpoint evaluated; "not an exhaustive evaluation" (txt 341-343).
6. Talk-only: gains of FlexMDM over MDM on Python benchmarks "a bit incremental" (25:31-25:51); latent MDM depends on segmentation, fixed-size chunks drop performance (34:52-35:08) — ablation not in the paper text.
7. RoPE's contribution to L2R behavior not ablated (talk 47:17-47:57).

## 12. FOR OUR DESIGN
1. Verdict: UNTESTED (for the exact claim on our setup), with a split reading: the loop-half is supported inside retrained models; the confidence-stop half is actively undercut for frozen token-level models.
2. Loop-half SUPPORTS: LatentMDM's loop brings NEW information each turn (the committed segment, re-encoded) and gains more than 6% over random/L2R orders of the same model (txt 529-534) — evidence that per-turn new information, not just iteration, drives the gain.
3. Early-stop-half CONTRADICTS for frozen confidence: the paper's core finding is that token-position confidence is exactly what fails (high mass, low LOC, txt 301-331), and even an RL-trained reveal policy stays L2R-like (Table 1, txt 1310); no early-stop rule is ever studied.
4. Mapping to us: our body is fixed-canvas token-level (1,024-token page, codebook levels), so 3.1-3.2 apply directly; our own facts agree — 5/100 coarse codes match the teacher, and its confidence cannot pick the better of 25 drafts (BRIEF items 3, 6).
5. The paper's actionable hint: confidence becomes usable when computed over a coarser object (a whole segment/draft by length-normalized log-likelihood, txt 2241-2253), not per position.
6. Cost of the paper's real fixes is far beyond one 12 GB hour: 7B fine-tune ≈1150 GPU hours (txt 423); 125M pretrain ≈3 days on 4 A100s (txt 2216).
7. Pins for the graded claim: SUPPORT side txt 529-538, Table 7 txt 2262-2268; CONTRADICT side txt 285-331, Table 1 txt 1310-1314, txt 581-584 (no self-correction), BRIEF items 3, 5, 6.

## 13. THE CHEAPEST TEST (no training; ≤1 hour on the 12 GB card; frozen 1.5B body)
1. Probe A (the paper's diagnostic, transplanted): on ~30 held pages with a hole, log per-position max probability and the mass/localization pair (m(v), LOC(v), txt 301-319) over the body's code distribution inside the hole.
2. Prediction to falsify: if the body's hole confidence is dispersed (high mass, low LOC), confidence-based early stop cannot work at token level — the paper says this is fundamental, not a tuning bug.
3. Probe B (LatentMDM's scoring rule without training): rescore the 25 already-drawn drafts of each of the 216 small holes by length-normalized token log-likelihood under the frozen body (the exact segment score of Alg 2, txt 2241-2253) and check against the answer key.
4. Pass condition: LL-argmax picks a better-than-current draft on the 154 holes where a better draft exists (BRIEF item 6: a perfect judge gains 18 points), where the body's own confidence failed.
5. If B passes: adopt length-normalized LL as the judge for each loop turn (read with the hole filled → score → keep or redraw), which is exactly LatentMDM's commit rule minus training; each turn's NEW information is the committed line, as in LatentMDM.
6. If A shows dispersion and B fails: the paper says no training-free decoding policy escapes it (txt 332-344); the fix (insertion head or latent segments) needs training — report UNTESTED-against and stop.
7. Budget: 216×25 forward passes of a 1.5B on ≤1,024-token pages, fp16 ≈ 3 GB weights — fits the hour; no LoRA touch, no GPU conflict beyond one card.

## 14. QUOTES (verbatim, <25 words, pin = paper txt line; one talk pin marked)
1. "this interface-inference gap stems from positional uncertainty" (txt 27-29).
2. "a token v with (1) high aggregated mass ... but (2) low LOC" (txt 317-319).
3. "unmasking no longer commits a token to a specific final position" (txt 357-358).
4. "commit the highest-scoring segment, re-encode it with Eϕ" (txt 489-490).
5. "LatentMDM consistently outperforms both LatentMDM-L2R and LatentMDM-random, by more than 6%" (txt 530-531).
6. "learning a decoding policy alone may be insufficient to escape causal collapse" (txt 339-340).
7. "instead of deciding which token to reveal next we decide which segment ... to reveal next" (talk 30:26-30:31).
8. "flexible inference procedures require additional design choices" (txt 572-573).

## 15. NOT STATED / NOT READ / UNVERIFIED
1. Talk upload date: not found.
2. Speaker names garbled in captions; matched to paper authors only by role, not verified.
3. Talk's "3.6x faster than AR" (30:49-30:57) vs paper's "roughly half the latency" (txt 536-538): unresolved discrepancy; talk may count whole-decode speedup, not stated.
4. Talk's garbled transfer cost "1500 800 hours" (21:30-21:41): paper prints ≈1150 GPU hours (txt 423); talk number discarded.
5. Talk's GSM8K "~60%" pass@K point (39:11-39:16): figure values not extractable from pdf text; unverified (Table 7 gives 45.5 zero-shot at k=1).
6. Talk's fixed-size-segment ablation dropping performance (34:52-35:08): not in the paper text; talk-only claim.
7. Figure panels (Figs 2-5) values not extracted beyond captions; similarity table pins used instead.
8. FlexMDM wall-clock latency vs AR: not stated.
9. No early-stop rule anywhere in paper or talk.
10. Background paper FlexMDM (arXiv 2509.01025) not read beyond search snippets; cited here only as the paper cites it (Kim et al., 2025a).
11. The paper's claim "tested only on Python code generation" (talk 34:20-34:27) vs LatentMDM on GSM8K math: talk understates; paper covers both.
