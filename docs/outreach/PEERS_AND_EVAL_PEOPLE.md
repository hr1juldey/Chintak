# Closest Peers & Eval-Infrastructure People — Contact Research Dossier

**Prepared:** 2026-12-02, for the Chintak campaign outreach (to be sent after the Dec 3–4 benchmark).
**Scope:** (1) the GitHub user behind HazyResearch/ncm issue #30 (independent 12 GB from-scratch NCM replication), (2) the Terminal-Bench / agentic-coding-eval community (Terminus/Harbor harness, SWE-bench-adjacent), (3) VQ-VAE / residual-quantization **text**-tokenizer researchers 2025–2026.
**Method:** primary sources only — GitHub API, arXiv (abs pages + PDFs), NeurIPS/ICML proceedings, personal sites, lab pages, and the public NCM issue tracker. Every email below is **publicly published at the cited URL**; no address was guessed or constructed. NCM paper authors (Kumbong, Khare, Buchanan, Arora, Mirhoseini, Ré et al.) are **out of scope here** — covered in `NCM_AUTHORS_CONTACT_RESEARCH.md` (same directory).

## Standing doctrine (owner's rule — read before any outreach)

> Nationality is a **channel-property, never a pitch**. The Indian/non-Indian tags in this dossier are factual demographic context for contact-style expectations only. Shared-identity framing is banned from every email and opener. All openers are about the work and the measured numbers only: (1) the loss-mask freebie (62.47% headline vs 37.4% real — padding scored as content), (2) rollouts die at the first code (58/64), (3) the honest retrain with kill gates, (4) deterministic pytest referees (fail-to-pass on real PRs). English only. **No one has been contacted.**

---

## Part 1 — The replication peer: issue #30

### Gianluca Meola (GitHub: janlu89) — Tier A

- **Who:** independent researcher; GitHub name field "GianlucaMeola" (user id 38855735, account created 2018-04-30, 11 public repos; https://github.com/janlu89). Zenodo record lists **no affiliation** (creator "Meola, Gianluca", affiliation null — https://zenodo.org/api/records?q="Training a Next-Concept Model on a single 12 GB GPU"). GitHub profile has no company/location/bio/email. Other repos are solo C#/.NET/Angular/Python personal projects — a lone developer, not a lab. A LinkedIn match is **likely but unconfirmed** (senior back-end developer, Erith UK, Università degli Studi di Napoli Federico II — https://linkedin.com/in/gianluca-meola-77bb0b162; same name + .NET back-end profile matches his repos, but no cross-link proves identity — do not assert).
- **What he did (all public):** opened HazyResearch/ncm **issue #30** on 2026-11-20, "Training both NCM stages from scratch on a 12 GB GPU (TinyStories): results, open tokenizer gap, all runs public" (https://github.com/HazyResearch/ncm/issues/30). Since the training code is not public (issue #10), he wrote his **own training loop** on top of the repo (pinned at c702742) and trained **both NCM stages from scratch** — tokenizer + generator — on TinyStories on a **single RTX 3080 Ti (12 GB)**, with ~100 runs incl. configs, logs, and Gen. PPL measured with the official `eval_shard.py`/`eval_merge.py`. Artifacts:
  - Code + experiment log + research note (v0.2, 2026-11-23): https://github.com/janlu89/ncm-12gb (Zenodo DOI 10.5281/zenodo.24408540 / v0.2 10.5281/zenodo.24478988)
  - Checkpoints (~3.3 GB): https://huggingface.co/janlu89/ncm-12gb (HF account created 2026-11-20, fullname "Gianluca Meola" — https://huggingface.co/janlu89)
- **His measured findings (why he is our closest peer):** k-means (data-initialized) codebooks halve Gen. PPL (222.8 → 115.4); retuned short-budget recipe 150.7 → 66.3; a **1.39× tokenizer gap remains** vs the official tokenizer (92.3 vs 66.3) that batch size / level-0 norm / fp32 encoding do not explain; dead-code restarts help only when capped early (cross-referencing PR #27 and issue #16 — the exact dead-code territory our tokenizer-level findings live in); looped-generator depth growth ties under a pre-registered 4.7% two-seed rule; and he **measured the released model at 16.58 vs the paper's 15.41 Gen. PPL and said so** — the same honest-numbers discipline as our freebie finding.
- **Contact surfaces:**
  - **Email: gianluca.meola89@gmail.com** — published in the repo README: "For replication questions, technical feedback or collaboration: gianluca.meola89@gmail.com" (https://github.com/janlu89/ncm-12gb)
  - GitHub: https://github.com/janlu89 (issue #30 itself — 0 maintainer replies as of 2026-12-02)
  - HuggingFace: https://huggingface.co/janlu89
- **Why them, mapped:** he is the only other person on Earth who has publicly trained both NCM stages from scratch on one consumer GPU with honest numbers — our single-RTX-3060 head-retraining story (finding 3) is a direct peer-to-peer exchange, and our loss-mask freebie + first-code rollout death are exactly the eval-honesty and generator-robustness gaps his 1.39× tokenizer gap story begs for.
- **Origin (factual tag):** Italian-pattern name (Naples education on the likely-unconfirmed LinkedIn match); **not Indian.** No public nationality statement found — tag is inference from name/education only.
- **Tier: A.** Contact-style note: a numbers-first, replication-log-first email will land; he is demonstrably comfortable with public negative results.

---

## Part 2 — Terminal-Bench / agentic-coding-eval community

Context: Terminal-Bench launched 2025-05-19 (Stanford × Laude Institute; arXiv:2601.11868, submitted 2026-01-17, ICLR 2026, 85 authors, lead author Mike A. Merrill; https://arxiv.org/abs/2601.11868). Harbor is the harness (https://harborframework.com, https://github.com/harbor-framework/terminal-bench); Terminus 2 is the neutral agent scaffold. TB 2.0 (2025-11-07) shipped "increased verification"; **TB 4.1 (2026-11-09) re-graded 4.0 with hardened verifiers — "resisting reward hacking, reducing false negatives, improving reproducibility… ~1% of rewards flipping"** (https://x.com/alexgshaw/status/2119872235800568062 quoting https://x.com/ryan_marten). That is precisely our loss-mask-freebie genre of finding: grading bugs that flip reported scores.

### Tier A

**2.1 Mike A. Merrill** — lead author of Terminal-Bench; Stanford CS postdoc with Ludwig Schmidt (Jan–Nov 2025, co-created TB) → **Member of Technical Staff at Anthropic, builds evals** (Nov 2025–present; https://www.alphaxiv.org/@mike-a-merrill); UW PhD 2024; Google Research, Apple Health previously. Why him: TB's whole thesis is end-state-verified terminal tasks; our deterministic pytest referees + the freebie (padding scored as content) is a first-class data point for his eval-validity agenda. Surfaces: **email mchlmerrill@gmail.com** — published in the Contact section of his site https://mikemerrill.io (⚠️ live site is currently a GitHub-Pages 404; email verified in the Wayback snapshot http://web.archive.org/web/20260909124709/https://mikemerrill.io/ which shows "Email: mchlmerrill@gmail.com"); X https://x.com/Mike_A_Merrill; alphaXiv https://www.alphaxiv.org/@mike-a-merrill; OpenReview https://openreview.net/profile?id=~Mike_A_Merrill; Scholar https://scholar.google.com/citations?user=UtBcznsAAAAJ (no verified email there). Not Indian (US). Tier A.

**2.2 Ivan Bercovich** — TB core team (author #6 on the 85-author paper), #3 contributor to the repo (43+ commits); ScOp Venture Capital; wrote the benchmark-methodology line we are living in: "Good Benchmarks" (arXiv:2607.12217), "What Makes a Good Terminal-Agent Benchmark Task" (arXiv:2604.28093), "Hack-Verifiable Terminal Bench: Evaluating Reward Hacking in Terminal Tasks" (arXiv:2608.22103), plus the essay "The Verifier Is the Hard Problem" (https://ivanbercovich.com). Why him: our deterministic-referee findings are his exact research program (verifier hardness, reward hacking, false negatives). Surfaces: **email ibercovich@gmail.com** — published in public git co-author trailers on Terminal-Bench commits, e.g. "Co-authored-by: Ivan Bercovich <ibercovich@gmail.com>" at https://github.com/harbor-framework/terminal-bench-1/commit/c7da25f7a828f1f0644728148b8932cf0937c2dd (also visible on task-directory history pages of laude-institute/terminal-bench); site https://ivanbercovich.com; GitHub https://github.com/ibercovich; X https://x.com/neversupervised; LinkedIn https://www.linkedin.com/posts/bercovich. Name-pattern suggests Eastern-European/Jewish origin; US-based (Denver VC); **not Indian**. Tier A.

**2.3 Ryan Marten** — top contributor to harbor-framework/terminal-bench (406 commits; https://api.github.com/repos/harbor-framework/terminal-bench/contributors), co-creator of Terminal-Bench and Harbor per the Stanford CS329Z guest lecture (https://www.youtube.com/watch?v=7GW-9ug2nvw); Laude Institute; orgs: harbor-framework, VectorInstitute, mlfoundations. Authored the TB 4.1 verifier-hardening release notes (reward hacking, false negatives, reproducibility — https://x.com/alexgshaw/status/2119872235800568062). Why him: the active hands on the harness our "deterministic grading" story speaks to. Surfaces: X https://x.com/ryan_marten; GitHub https://github.com/RyanMarten; site https://ryanmarten.com (redirects to GitHub profile — **no public email found**; use X/issue). US-based. Not Indian. Tier A.

**2.4 John Yang** — creator of SWE-bench (Verified/Multimodal/Multilingual), SWE-agent, SWE-smith, CodeClash, ProgramBench; 2nd-year CS PhD at Stanford (advisors Ludwig Schmidt, Diyi Yang; Princeton MSE previously; https://john-b-yang.github.io). Why him: SWE-bench **is** the fail-to-pass pytest-referee-on-real-PRs protocol our bench is built on; our freebie finding is a SWE-bench-methodology incident report. Surfaces: **email johnby@stanford.edu** — published in the SWE-bench README ("Contact person: Carlos E. Jimenez and John Yang (Email: carlosej@princeton.edu, johnby@stanford.edu)" — https://github.com/swe-bench/SWE-bench); X https://x.com/jyangballin; site https://john-b-yang.github.io; SWE-bench Slack (his stated preferred channels). Korean/Chinese-pattern surname, US-based; **not Indian**. Tier A.

### Tier B

**2.5 Carlos E. Jimenez** — SWE-bench co-creator/co-first author (ICLR 2024 oral), SWE-bench Verified (human-validated subset with OpenAI), EnIGMA/CTF agents; PhD Princeton; now **researcher at Anthropic** (evals) — https://www.carlosejimenez.com, https://sophon.at/people/carlos-jimenez. Why: SWE-bench Verified is the canonical "human-validate the referee" answer to exactly our padding-as-content problem. **Email: carlosej@princeton.edu** — published in the SWE-bench README (https://github.com/swe-bench/SWE-bench). X https://x.com/_carlosejimenez. Not Indian. Tier B (designated contact, but at a frontier lab now).

**2.6 Alexander Wettig** — SWE-bench/SWE-agent co-first author; Princeton PhD (Danqi Chen; data curation, QuRating/OLMo-3/ProLong); "core contributor to the Composer model series at Cursor" per his site (https://codecreator.github.io) — note a conflict: the Stanford CS329Z lecture blurb says he "works on pre-training at Anthropic" (https://www.youtube.com/watch?v=heiGKFgvJvk); his own site is authoritative but possibly stale. Why: SWE-smith co-author — training-data-for-SE-agents, adjacent to our rollout-death finding. **Email: awettig@cs.princeton.edu** — published on his site https://codecreator.github.io. German (grew up in Wolfenbüttel); not Indian. Tier B.

**2.7 Ludwig Schmidt** — assistant professor, Stanford CS + Stanford Data Science; MTS at Anthropic; TB academic advisor; research: empirical evals, datasets, benchmark validity (the exact home of "your metric is lying to you" findings). **Email: ludwigsc@stanford.edu** — published on his page https://people.csail.mit.edu/ludwigs ("E-mail: ludwigsc@stanford.edu"). X https://x.com/lschmidt3. Not Indian (German). Tier B (famous; realistic outcome is a forward to Merrill/Yang — both his people).

**2.8 Alexander G. Shaw** — co-creator of Terminal-Bench and creator of Harbor; founding MTS, Laude Institute; ex-Google; BYU; Mountain View CA (https://github.com/alexgshaw, https://www.alexgshaw.com). Announced TB 2.0 + Harbor (https://x.com/alexgshaw/status/1986911106108211461) and TB 4.1 verifiers (https://x.com/alexgshaw/status/2119872235800568062). **No public email found** — site says "please reach out" with no address; use X @alexgshaw or GitHub. US; not Indian. Tier B.

**2.9 Jon Saad-Falcon** — co-first author of **Weaver** (NeurIPS 2025, "Shrinking the Generation-Verification Gap with Weak Verifiers"; Stanford, Ré lab; https://arxiv.org/abs/2506.18203, https://scalingintelligence.stanford.edu/blogs/weaver). Why: Weaver fuses weak verifiers into correctness estimates — our deterministic pytest referee is the strong-verifier corner of his design space, and our freebie quantifies what a broken mask does to one. **Email: jonsaadfalcon@stanford.edu** — published in the paper abstract header ({jonsaadfalcon, kelly.buchanan, mfchen}@stanford.edu; https://papers.neurips.cc/paper_files/paper/2025/file/715f48023c26ad210321a4c0da67f27c-Paper-Conference.pdf). Tier B.

**2.10 Mayee F. Chen** — co-first author of Weaver; Stanford PhD (Ré lab, weak supervision/data-centric; also thanked in the NCM acknowledgments). **Email: mfchen@stanford.edu** — same Weaver PDF source. Tier B.

**2.11 Dan Austin (GitHub: Danau5tin)** — Principal Software Engineer, Microsoft (Dec 2025–), London; independent agent-RL researcher: GRPO infra scaling to 32×H100 for long-horizon terminal agents, highest-scoring Qwen3 agent on Terminal-Bench (#19 at 13.75% with an untrained 32B; #12 with an orchestrator), hybrid unit-test-verifier + LLM-judge rewards, multi-agent synthetic task pipelines (https://www.danaustin.ai; https://github.com/Danau5tin/terminal-bench-rl). Why: our finding 2 (rollouts die at the first code, 58/64) is his core failure mode of interest; "GPU poor" ethos matches our single-3060 story. **No public email found** (site has no contact address) — X https://x.com/Dau5tin, GitHub https://github.com/Danau5tin. UK-based; not Indian. Tier B.

**2.12 Kelly Buchanan (anchor, already covered)** — Stanford postdoc (Ré/Linderman); Terminal-Bench (ICLR 2026), Weaver (NeurIPS 2025), NCM co-author; the bridge between Part 2 and Part 3 of this hunt. Full dossier incl. **kelly.buchanan@stanford.edu** (https://cap.stanford.edu/profiles/viewCV?facultyId=342794) is in `NCM_AUTHORS_CONTACT_RESEARCH.md` §6 — do not duplicate. Tier: A-quality, cross-referenced here as tier C to avoid double-targeting (one touch, via the NCM email).

### Tier C (eval community)

| Person | One-liner | Surface |
|---|---|---|
| Nicholas Carlini | TB paper co-author; ex-Google; adversarial-evals veteran | no verified public email here; site nicholas.carlini.com |
| Andy Konwinski | Laude Institute founder (Databricks/Perplexity co-founder); TB funder | X @andykonwinski |
| Shunyu Yao | SWE-bench/SWE-agent co-author, Princeton NLP alum | OpenReview; X @ShunyuYao12 |
| Ofir Press | SWE-bench co-author, Princeton NLP | X @OfirPress |
| Karthik Narasimhan | Princeton professor, SWE-bench PI (Indian-origin — name-pattern, unverified; US-based) | Princeton page |
| Steven Dillmann | Terminal-Bench-Science 0.1 project lead (Stanford, 2026-08-27) | https://www.terminal-bench-science.ai/announcement |
| Walker Hughes | harbor-framework builder (76 commits, #2 contributor) | https://github.com/walkerhughes |
| Tommaso Cerruti | TB repo contributor (14 commits) | https://github.com/tommasocerruti |
| Stephen Benjamin | TB repo contributor (17 commits) | https://github.com/stbenjam |
| Kelly Buchanan | anchor cross-ref (see §2.12) | see NCM_AUTHORS doc |

---

## Part 3 — VQ-VAE / residual-quantization text-tokenizer researchers (2025–2026)

Context: our codec is a residual multiscale VQ-VAE (NCM-style). The NCM paper's own related work names the live text-tokenizer/concept-level field (https://arxiv.org/html/2610.14162v1 §2): MEGABYTE, H-Net (dynamic chunking), Large Concept Models, ConceptLM, Dynamic LCMs, HDLM, plus continuous-latent AURORA-LM. Add the people filing tokenizer-level issues on HazyResearch/ncm itself — the densest known cluster of VQ-text-tokenizer practitioners on the planet right now.

### Tier A

**3.1 Yuliang Liu** — first author of **ConceptLM: "Next Concept Prediction in Discrete Latent Space Leads to Stronger Language Models"** (arXiv:2602.08984, 2026-02-09; LUMIA Lab, School of AI, Shanghai Jiao Tong University + Shanghai AI Laboratory): VQ-quantizes hidden states into a discrete concept vocabulary, trains NCP+NTP jointly from 70M to 1.5B params (300B tokens), gains on 13 benchmarks, continual pretraining on 8B Llama. Official code + models: https://github.com/LUMIA-Group/ConceptLM. Why him: the closest published cousin to our codec — a VQ text tokenizer feeding generation, trained from scratch; our tokenizer-level findings (codebook/dead-code, mask leakage) transfer directly. **Email: liuyl03181@gmail.com** — published as the paper's correspondence: "#{liuyl03181, lin.zhouhan} @gmail.com" (https://arxiv.org/pdf/2602.08984; also visible on the repo page https://github.com/LUMIA-Group/ConceptLM). Chinese (SJTU/Shanghai); not Indian; China-based. Tier A.

**3.2 Zhouhan Lin** — corresponding author (‡) of ConceptLM; LUMIA Lab (SJTU School of AI) + Shanghai AI Laboratory; senior author of the OVAL/LUMIA line (incl. "Context-level language modeling by learning predictive context embeddings", 2025). **Email: lin.zhouhan@gmail.com** — published in the same correspondence line (https://arxiv.org/pdf/2602.08984). Why: senior owner of the VQ-concept-tokenizer agenda; escalation-level within the same paper. Not Indian; China-based. Tier A.

**3.3 Cai Zhou** — co-first author of **HDLM: "Next Semantic Scale Prediction via Hierarchical Diffusion Language Models"** (NeurIPS 2025; arXiv:2510.08632; MIT + Microsoft Research; repo https://github.com/zhouc20/HDLM): hierarchical vocabulary, coarse→fine semantic scales, closed-form ELBO; follow-up "Coevolutionary Continuous Discrete Diffusion" (ICML 2026). Why: next-semantic-scale prediction is the non-VQ twin of our concept hierarchy; our level-conditioned loss-mask freebie and first-code rollout death are level-schedule pathologies in exactly his formalism. **Email: caiz428@mit.edu** — published in the paper abstract header "{caiz428, wangchy}@mit.edu, dinzhang@microsoft.com" (https://proceedings.neurips.cc/paper_files/paper/2025/file/3b3d7aafe5f36995a8320059a858e4b9-Paper-Conference.pdf). Chinese (MIT); not Indian. Tier A.

### Tier B

**3.4 Chenyu Wang** — HDLM co-first author (MIT). **Email: wangchy@mit.edu** — same NeurIPS PDF source. Tier B.
**3.5 Kmollo (Kaleb Whybrew)** — opened HazyResearch/ncm **issue #16**: "_restart_dead_codes leaves restarted codes ~1/restart_threshold too large, so they stay dead" (https://github.com/HazyResearch/ncm/issues/16). Why: the exact dead-code-restart pathology class our tokenizer findings hit; a substantive technical exchange partner. Surface: https://github.com/Kmollo (no public email). US-pattern name; not Indian. Tier B.
**3.6 JoshZad (jolteb)** — PR #27 "Fix dead-code restart EMA scaling and add optional warmup cap (#16)" (https://github.com/HazyResearch/ncm/pull/27) — the PR Meola's issue cross-references. Surface: https://github.com/JoshZad (no public email; based Lille, France). Not Indian. Tier B.
**3.7 plant7-arch** — the deepest independent reader of the NCM tokenizer internals: issue #24 (conditioning-corruption schedule, §3.4/App F.3 — the ablation our retrain directly stress-tests), issue #23 (flex-attention + query_level0 bugs on non-default paths), PR #20 (EMA cluster-size initialization) (https://github.com/HazyResearch/ncm/issues/24, /issues/23, /pull/20). Pseudonymous ("I am plant"), no public email. Tier B.
**3.8 Red-fuchs** — issue #19: "Independent MLX experiments: codec port, surrogate masking, prefix-conditioned training (incl. negative results)" (https://github.com/HazyResearch/ncm/issues/19) — a second independent replicator working on masking(!) and reporting negatives. Surface: https://github.com/Red-fuchs (no public email). Tier B.
**3.9 digitaldias (Pedro G. Dias)** — issue #26: reproduction of NCM eval numbers on an RTX 5090/Windows (LM1B medium/large numbers, timing shapes, empty-file findings) (https://github.com/HazyResearch/ncm/issues/26); Chief AI Officer, Tradesolution AS (Sørum, Norway); site https://www.digitaldias.com; X https://x.com/digitaldias. Why: honest-numbers reproduction of released checkpoints. No public email found. Not Indian (Portuguese-pattern, Norway-based). Tier B.
**3.10 zolaski333 (Noah)** — PRs #13/#14: "Fix reconstruction snapshots and preserve text across tokenizer blocks", "Validate evaluation shards and correct malformed-output scoring" (https://github.com/HazyResearch/ncm/pull/13, /pull/14) — evaluation-honesty fixes to the official scorer, same genre as our freebie. Student, Illkirch-Graffenstaden (France); https://github.com/zolaski333 (no public email). Not Indian. Tier B.
**3.11 rira** — PR #33 "guard all-pad prefix masks against SDPA NaNs" + PR #32 RoPE device fix + sampling fast paths (https://github.com/HazyResearch/ncm/pull/33) — **padding/mask correctness in the official code**: the nearest public neighbor to our loss-mask freebie. Pseudonymous; https://github.com/rira (no public email). Tier B.
**3.12 bennett-moore (Bennett Moore)** — PR #18 "Add stateful tool-use evaluation, @modN context residuals, and Level-1 dry-run verifier" (https://github.com/HazyResearch/ncm/pull/18) — NCM-for-tool-use eval design, Raleigh NC; https://github.com/bennett-moore (no public email). Not Indian. Tier B.

### Tier C (tokenizer/concept-level field + NCM community)

| Person | One-liner | Surface / email |
|---|---|---|
| Xingwei Qu | first author, Dynamic Large Concept Models (arXiv:2512.24617; dynamic concept compression, compression-aware scaling law); submitter | arXiv show-email; GitHub/X active |
| Sukjun Hwang, Brandon Wang, Albert Gu | H-Net / "Dynamic Chunking for End-to-End Hierarchical Sequence Modeling" (arXiv:2507.07955, ICLR 2026; CMU) — dynamic hierarchical tokenization | CMU pages |
| Jiajun Liang (+ Ziwei Liu, Chenyang Si et al.) | AURORA-LM, continuous-latent diffusion LM (arXiv:2608.02602, Ascend NPU team) — the non-VQ latent twin | arXiv show-email |
| Holger Schwenk | Large Concept Models (arXiv:2412.08821, Meta FAIR + FBK) — sentence-embedding-space generation; paper submitter | arXiv show-email |
| Jaehyeon Kim, Taehong Moon, Keon Lee, Jaewoong Cho | ResGen, RVQ-token discrete diffusion (arXiv:2412.10208, ICML 2025, Kakao Brain/Yonsei) — RVQ coarse-to-fine but validated on ImageNet + TTS, **not text** (tier-C for modality mismatch) | ICML 2025 (https://proceedings.mlr.press/v267/kim25ab.html) |
| benjamin-asdf (Benjamin Schwerdtner) | NCM issue #21/PR #22 — quadratic level-schedule normalization bug | https://github.com/benjamin-asdf; site benjamin-schwerdtner.de (currently 404 via fetcher); X @SchwBen |
| MikeyBeez (Mike Bee) | NCM issue #10 — "There isn't any code for the training" (the canonical ask our retrain answers) | https://github.com/MikeyBeez (Arkansas, retired IBM Informix architect) |
| ftruter (Fred Truter) | PR #25 — MLX/MPS port of NCM | https://github.com/ftruter; X @J_Fred_Truter (South Africa) |
| dsadawq3 (Rhamz) | PR #7 — FSQ + Jacobi self-correction NCM variant | https://github.com/dsadawq3 |
| gnovelli | PR #29 — CPU/XPU-capable generation shard | https://github.com/gnovelli |
| velaia | PRs #4/#5/#6 — KV-cache, memory-leak, MPS eval fixes | https://github.com/velaia |
| go-hare | issue #15 — Mercury-3 coarse-to-fine comparison | https://github.com/go-hare |

---

## Contact-path ranking (professional fit only; nothing sent)

1. **Gianluca Meola — gianluca.meola89@gmail.com** (published at https://github.com/janlu89/ncm-12gb). Peer-to-peer email after the Dec 3–4 bench: two single-GPU from-scratch replications trading honest numbers. He has zero maintainer replies on issue #30, so a substantive response to US is likely high-value to HIM. Lowest-risk, highest-alignment target; also a natural amplifier (he publishes everything).
2. **Terminal-Bench paper thread (Merrill + Bercovich): mchlmerrill@gmail.com** (https://mikemerrill.io via Wayback snapshot) **+ ibercovich@gmail.com** (https://github.com/harbor-framework/terminal-bench-1/commit/c7da25f7a828f1f0644728148b8932cf0937c2dd). Lead with the freebie: "62.47% headline was 37.4% real — padding scored as content in a deterministic pytest referee" is a TB-4.1-shaped incident (verifiers flipping rewards). Bercovich's "Verifier Is the Hard Problem" is the perfect hook.
3. **John Yang — johnby@stanford.edu** (https://github.com/swe-bench/SWE-bench): our bench is his protocol on a 64M non-AR head; the freebie is a fail-to-pass referee pitfall report. CC-able: Carlos Jimenez (carlosej@princeton.edu, same README) — note he is at Anthropic now.
4. **ConceptLM correspondence — liuyl03181@gmail.com + lin.zhouhan@gmail.com** (https://arxiv.org/pdf/2602.08984): VQ-text-tokenizer peers at 70M–1.5B scale; our tokenizer-level findings + mask bug are directly transferable evidence for their NCP line.
5. **Cai Zhou — caiz428@mit.edu** (NeurIPS 2025 HDLM PDF): level-schedule pathologies in next-semantic-scale prediction.
6. **GitHub replies in-thread** on HazyResearch/ncm issues #16/#19/#26 and PRs #27/#33 (Kmollo, JoshZad, Red-fuchs, rira, digitaldias): public, on-topic, zero-friction — comment after the bench with our measured numbers; these authors are already subscribed to those threads.
7. **Weaver co-first authors (Saad-Falcon + Chen — {jonsaadfalcon, mfchen}@stanford.edu, https://papers.neurips.cc/paper_files/paper/2025/file/715f48023c26ad210321a4c0da67f27c-Paper-Conference.pdf)**: verifier-gap angle; optional CC on the eval email.
8. **X/LinkedIn pointers only (no email):** Ryan Marten (@ryan_marten), Alex Shaw (@alexgshaw), Dan Austin (@Dau5tin) — reply-in-public complements, never the primary ask.
9. **Escalation-level:** Ludwig Schmidt (ludwigsc@stanford.edu, https://people.csail.mit.edu/ludwigs) — expect delegation to Merrill/Yang (both advisee-adjacent); Wettig (awettig@cs.princeton.edu, https://codecreator.github.io) if the Cursor/agent-RL angle becomes the story.

**Channel-property note (only permitted use of demographic tags):** this crowd is almost entirely non-Indian and US/EU/China-based: US (Merrill, Bercovich, Marten, Yang, Saad-Falcon, Moore, Bee, Whybrew), Germany (Wettig, Schmidt, Schwerdtner), France (jolteb, Noah), UK (Meola likely, Austin), Norway (Dias), South Africa (Truter), China (Liu, Lin, Zhou, Wang, Qu, Liang), Korea (Kim, Cho, Hwang), MIT/Stanford/Princeton institutions throughout. The only Indian-origin name-pattern in this set is **Karthik Narasimhan** (Princeton, SWE-bench PI; unverified inference, US-based, tier C) — tag is communication-style context only; the expected style for this entire list is direct numbers-first "straight up yes or no", which is exactly the draft's register. No opener references identity.

---

## Dead ends, conflicts, and open items

- **arXiv export API returns 403 from this host** (both plain curl and browser-UA) — author lists were obtained by rendering abs pages in the browser instead; export.arxiv.org is blocked, arxiv.org is not.
- **mikemerrill.io is live-404** (GitHub Pages unpublished) while Google's index still shows the Contact section. Email verified via the Wayback snapshot (2026-09-09) — **cite the snapshot URL in any draft**; if the site stays down, the arXiv-2601.11868 "view email" link is the fallback (requires arXiv login).
- **Wettig affiliation conflict:** his own site says Cursor (Composer models, RL); the CS329Z lecture blurb says Anthropic (pre-training). Site treated as authoritative, conflict flagged.
- **Gianluca Meola's LinkedIn identity match is unconfirmed** (name + .NET back-end profile + Naples education fit janlu89's repos, but no cross-link). No nationality assertion in any outreach; email comes from the repo README, not the LinkedIn guess.
- **ResGen (Kakao Brain) is RVQ-but-not-text** (ImageNet + TTS) — demoted to tier C for modality mismatch despite method-level closeness.
- **No public emails found** for Ryan Marten, Alex Shaw, Dan Austin, and all pseudonymous NCM issue/PR authors (plant7-arch, rira, Red-fuchs, zolaski333, etc.) — GitHub/X/issue-thread are their only sanctioned surfaces. Do NOT construct addresses.
- **W-Byte/TIGER-style text-VQ searches** via Semantic Scholar hit 429 rate limits; the NCM related-work section + HazyResearch/ncm tracker proved to be the complete-enough map for tier A/B purposes.
- **SWE-bench-adjacent people at frontier labs** (Shunyu Yao, Ofir Press, Carlini) are tier C by reachability, not by relevance.

**Best strategic insight:** the single densest concentration of exactly-our-peers is not a conference — it is the **HazyResearch/ncm issue tracker** (issues #10, #16, #19, #26, #30 + PRs #13, #14, #20, #27, #33): independent small-GPU replication + dead-code + mask/padding + eval-honesty, all in one public place with zero maintainer responses to any of them. Our Dec 3–4 bench output is the missing response to that entire tracker — email Meola + the NCM correspondence authors, then answer the open threads in public with numbers and artifacts.

## Source index (primary URLs)

- Issue #30 + author: https://github.com/HazyResearch/ncm/issues/30 · https://api.github.com/users/janlu89 · https://github.com/janlu89/ncm-12gb · https://huggingface.co/janlu89 · https://zenodo.org/records/24408540 (via API search)
- Terminal-Bench: https://arxiv.org/abs/2601.11868 · https://tbench.ai · https://github.com/harbor-framework/terminal-bench (+ /contributors) · https://www.youtube.com/watch?v=7GW-9ug2nvw · https://x.com/alexgshaw/status/1986911106108211461 · https://x.com/alexgshaw/status/2119872235800568062 · https://aiwiki.ai/wiki/terminal_bench · https://systems-analysis.info/eng/Terminal-Bench
- People: https://mikemerrill.io + http://web.archive.org/web/20260909124709/https://mikemerrill.io/ · https://ivanbercovich.com · https://github.com/harbor-framework/terminal-bench-1/commit/c7da25f7a828f1f0644728148b8932cf0937c2dd · https://github.com/RyanMarten · https://ryanmarten.com · https://www.alexgshaw.com · https://www.danaustin.ai · https://github.com/Danau5tin/terminal-bench-rl
- SWE-bench: https://github.com/swe-bench/SWE-bench (README contact line) · https://www.swebench.com/original.html · https://john-b-yang.github.io · https://x.com/jyangballin · https://www.carlosejimenez.com · https://codecreator.github.io · https://people.csail.mit.edu/ludwigs
- Weaver: https://arxiv.org/abs/2506.18203 · https://papers.neurips.cc/paper_files/paper/2025/file/715f48023c26ad210321a4c0da67f27c-Paper-Conference.pdf · https://scalingintelligence.stanford.edu/blogs/weaver
- Tokenizer papers: https://arxiv.org/abs/2602.08984 (+ https://arxiv.org/pdf/2602.08984 + https://github.com/LUMIA-Group/ConceptLM) · https://arxiv.org/abs/2510.08632 · https://proceedings.neurips.cc/paper_files/paper/2025/hash/3b3d7aafe5f36995a8320059a858e4b9-Abstract-Conference.html · https://github.com/zhouc20/HDLM · https://arxiv.org/abs/2512.24617 · https://arxiv.org/abs/2507.07955 · https://arxiv.org/abs/2608.02602 · https://arxiv.org/abs/2412.08821 · https://arxiv.org/abs/2412.10208 · https://proceedings.mlr.press/v267/kim25ab.html
- NCM paper: https://arxiv.org/abs/2610.14162 (+ HTML §2 related work) · NCM tracker: https://api.github.com/repos/HazyResearch/ncm/issues

*(Dossier generated 2026-12-02 from public sources. Research only — no one has been contacted. Counts — every named individual counted once: 53 people total — tier A: 8, tier B: 16, tier C: 29.)*
