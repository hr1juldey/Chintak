# 22. docs/outreach/NCM_AUTHORS_CONTACT_RESEARCH.md (234) and PEERS_AND_EVAL_PEOPLE.md (163), both 2 Dec, read first-hand
Rule kept: NO address, handle or phone number from these dossiers is copied here. Only technical content.

## What the dossiers establish (technical)
- The NCM repository (L25-26 of the authors dossier): created 11 Oct 2026, 2,120 stars, 298 forks; training
  code is not public (issue #10); the maintainers are the two co-first authors; no Discord; no Discussions
  tab. Weights and data are in the Hugging Face collection of the lab.
- Issue #30, the independent replication on one 12 GB card (peers dossier L15-28): both stages from scratch
  on TinyStories on a single RTX 3080 Ti, about 100 runs public, a research note v0.2, checkpoints 3.3 GB.
  Findings: data-initialised k-means codebooks halve Gen-PPL (222.8 to 115.4); a retuned short-budget
  recipe 150.7 to 66.3; a 1.39x tokenizer gap against the official tokenizer stays (92.3 against 66.3),
  not explained by batch size, level-0 norm or fp32 encoding; dead-code restarts help only when capped
  early; "looped-generator depth growth ties under a pre-registered 4.7% two-seed rule"; the released model
  measured at 16.58 against the paper's 15.41 and said so. Zero maintainer replies.
- Terminal-Bench (peers dossier L34): arXiv 2601.11868 (ICLR 2026); TB 4.1 (9 Nov 2026) re-graded 4.0 with
  hardened verifiers: "resisting reward hacking, reducing false negatives, improving reproducibility...
  about 1% of rewards flipping": the same genre as our loss-mask freebie. Related: "The Verifier Is the
  Hard Problem"; "Hack-Verifiable Terminal Bench" (2608.22103); "What Makes a Good Terminal-Agent
  Benchmark Task" (2604.28093); "Good Benchmarks" (2607.12217).
- Weaver (NeurIPS 2025, arXiv 2506.18203): "Shrinking the Generation-Verification Gap with Weak Verifiers":
  weak verifiers fused into correctness estimates; our fail-to-pass referee is the strong-verifier corner.
- Tokenizer and concept papers named (peers dossier L83-121): ConceptLM 2602.08984 (70M to 1.5B, 300B
  tokens, continual pretraining on an 8B Llama); HDLM 2510.08632 (NeurIPS 2025: "Next Semantic Scale
  Prediction via Hierarchical Diffusion Language Models", a hierarchical vocabulary of semantic scales with
  a closed-form ELBO; the non-VQ twin of our hierarchy) and its follow-up "Coevolutionary Continuous
  Discrete Diffusion" (ICML 2026); AURORA-LM 2608.02602 (continuous-latent diffusion); Dynamic LCM
  2512.24617 (compression-aware scaling law); H-Net 2507.07955; LCM 2412.08821; ResGen 2412.10208 (RVQ
  tokens, images and speech, not text).
- Open NCM threads with technical content (L96-120): issue #16 (dead-code restart leaves restarted codes
  too large), PR #27 (restart EMA scaling and a warm-up cap), issue #24 (conditioning-corruption
  schedule), issue #23 (flex-attention and query_level0 bugs), PR #20 (EMA cluster sizes), issue #19 (MLX
  port, surrogate masking, prefix-conditioned negatives), issue #26 (reproduction on RTX 5090; AR matches
  at batch 64 and above), PRs #13/#14 (scorer honesty), PR #33 (all-pad prefix NaN), PR #32 (RoPE device),
  PR #18 (stateful tool-use evaluation, `@modN` context residuals, "Level-1 dry-run verifier"), PR #7 (FSQ +
  Jacobi self-correction), PR #25 (MLX/MPS port), PR #29 (CPU/XPU shard), PRs #4/#5/#6 (KV cache, memory
  leak, MPS eval), issue #15 (Mercury-3 comparison).
- Strategic line (L151): "the single densest concentration of exactly-our-peers is not a conference: it is
  the HazyResearch/ncm issue tracker... with zero maintainer responses to any of them."
- Owner's outreach doctrine (both files, top): nationality is a channel property, never a pitch; numbers
  first; English only; "No one has been contacted."
- Infra facts: the arXiv export API returns 403 from this host; arxiv.org abs pages render in the browser.

## For the page
- Nothing architectural beyond what 16 and 17 hold; two items join the evidence list: HDLM (levels as a
  semantic-scale diffusion hierarchy) and the "Level-1 dry-run verifier" idea (a check at the coarsest
  level before the fine work: our plan and gist levels can be verified cheaply before any token is read out).
