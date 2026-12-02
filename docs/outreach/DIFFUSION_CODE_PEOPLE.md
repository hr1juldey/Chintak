# Diffusion / Non-Autoregressive Code-Generation People — Contact Research Dossier

**Scope:** key people behind the 2025–2026 diffusion-LLM-for-code wave: DiffuCoder (ICLR 2026, Apple + HKU), LLaDA / LLaDA 1.5 (Renmin + Ant), Dream / Dream-Coder / DreamOn (HKU NLP + Huawei), Stable-DiffCoder + Seed Diffusion (ByteDance Seed), the Tsinghua/PKU empirical study, SpecRef (IIIT Hyderabad + Microsoft), Gemini Diffusion / DiffusionGemma (Google DeepMind), Mercury Coder (Inception Labs), and adjacent AR-diffusion-hybrid teams.
**Prepared:** 2026-12-02, for the Chintak campaign outreach (to be sent after the Dec 3–4 benchmark). Complements `NCM_AUTHORS_CONTACT_RESEARCH.md` (Hazy Research / NCM) — no overlap, no duplication.
**Method:** primary sources only — arXiv abs/HTML/PDF, ICLR 2026 proceedings/OpenReview PDFs, ACL Anthology, official GitHub orgs/READMEs, and personal/lab sites. **Every email below is publicly published at the cited URL; none was guessed or constructed.** Obfuscated addresses ("name [at] x (dot) edu") are reported exactly as published, with the de-obfuscation noted. Research only — **no one has been contacted.**

## Standing doctrine (owner's rule — read before any outreach)

> Nationality is a **channel-property, never a pitch**. The Indian-flag tags in this dossier are communication-style tags only (e.g., IIIT-Hyderabad authors are India-based, IST timezone, warm professional style). Shared-identity framing ("fellow Indian", "desi solidarity") is banned from every email, opener, and contact-path decision. Openers are about work and measured numbers only. English only.

## Chintak findings → outreach mapping key

| # | Chintak measured finding (public, github.com/hr1juldey/Chintak) | Why each team below should care |
|---|---|---|
| F1 | Loss-mask freebie: fixed-length padded targets silently inflate teacher-forced evals **62.47% headline → 37.4% real** | Every masked-diffusion code model trains/evaluates on padded fixed-length targets; Dream-Coder already ships a "padding penalty" fix; SpecRef shows post-processing silently breaks non-AR eval |
| F2 | Rollouts die at the first code: **58/64 first-token deaths**; errors do NOT compound — 4/16/64 wrong prefix codes cost **1.3/2.6/13.6 points** | DiffuCoder's AR-ness metrics quantify left-to-right bias; SpecRef's scaffold experiment (0%→20%+) shows baseline failure is structural, not logical |
| F3 | NCM-style corruption + first-code-weighted retrain in flight, pre-registered kill gates | Stable-DiffCoder/Dream-Coder's controlled corruption-vs-AR studies are the same class of experiment; kill-gate discipline is rare and respected |
| F4 | Small-scale honest replication economics on one 12 GB RTX 3060 | Every team above trains on 100–1000+ GPU-class budgets; a verified 12 GB replication story is the credibility wedge |

---

## Quick-reference table (tier: A = would genuinely engage with an independent small-scale replication; B = plausible; C = long shot)

| # | Name | Team | Role | Affiliation | Tier | Published email (source) |
|---|---|---|---|---|---|---|
| 1 | Shansan (Sansa) Gong | DiffuCoder | First author | HKU PhD (Apple MLR intern) | **A** | sansa933@connect.hku.hk (ICLR 2026 paper PDF); hisansas@gmail.com (https://summmeer.github.io) |
| 2 | Yizhe Zhang | DiffuCoder | Co-author, core advising; code-agent/verifier lead at Apple | Apple MLR (Staff RS) | **A** | yizhe_zhang@apple.com (ICLR 2026 paper PDF); yizhezhang10@gmail.com (https://dreasysnail.github.io) |
| 3 | Zhihui Xie | Dream-Coder 7B | First author | HKU PhD (3rd yr, Kong) | **A** | none published (site says WeChat); X/OpenReview/site |
| 4 | Jiacheng Ye | Dream 7B / Dream-Coder | Co-first author | HKU PhD (final yr, Kong+Yu) | **A** | none published; site/GitHub |
| 5 | Lin Zheng | Dream / Dream-Coder / DreamOn | Co-first author | HKU PhD (4th yr, Kong) | **A** | linzheng@connect.hku.hk (https://lzhengisme.github.io/data/cv_linzheng_may2026.pdf) |
| 6 | Shen Nie | LLaDA | First author | Renmin GSAI PhD (Chongxuan Li) | **A** | nieshen@ruc.edu.cn (https://nieshenx.github.io) |
| 7 | Chenghao Fan | Stable-DiffCoder | Project lead + core contributor | HUST + ByteDance Seed | **A** | facicofan@gmail.com (https://github.com/ByteDance-Seed/Stable-DiffCoder README) |
| 8 | Jia Li | Empirical dLLM-code study | Corresponding author | Tsinghua College of AI (Asst Prof) | **A** | jia_li@mail.tsinghua.edu.cn (https://arxiv.org/pdf/2509.11252 + https://lj2lijia.github.io) |
| 9 | Aditi Gupta | SpecRef | First author | IIIT Hyderabad | **A** | aditi.gu@research.iiit.ac.in (https://arxiv.org/pdf/2606.27474; https://aclanthology.org/2026.gem-main.33.pdf) |
| 10 | Neel Mishra | SpecRef | Co-author, public face | Microsoft | **A** | mishraneel99@gmail.com (same sources as above) |
| 11 | Lingpeng Kong | DiffuCoder + Dream family | Senior author / PI (both teams) | HKU Asst Prof (+ GDM per Scholar) | B | lpk@cs.hku.hk (ICLR 2026 paper PDF; https://www.lawtech.hku.hk/people/lingpeng-kong) |
| 12 | Jiatao Gu | DiffuCoder | Core advising | Apple MLR + UPenn Asst Prof | B | none public (X @thoma_gu, LinkedIn) |
| 13 | Ruixiang Zhang | DiffuCoder | Co-author | Apple MLR (ex-Mila, Bengio) | B | ruixiang.zhang@umontreal.ca (https://ruixiangz.me) |
| 14 | Huangjie Zheng | DiffuCoder | Co-author | Apple MLR (Duke PhD, Mingyuan Zhou) | B | none public (X @UnderGroundJeg) |
| 15 | Fengqi Zhu | LLaDA 1.5 | First author (VRPO) | Renmin GSAI | B | none found |
| 16 | Zebin You | LLaDA / LLaDA-V / LLaDA-o | Co-author; length-adaptive dLLM lead | Renmin (PhD/researcher) | B | none found |
| 17 | Chongxuan Li | LLaDA | PI, corresponding author (LLaDA 1.5) | Renmin GSAI Assoc Prof | B | chongxuanli@ruc.edu.cn (obfuscated on https://zhenxuan00.github.io) |
| 18 | Yankai Lin | LLaDA 1.5 | Project leader | Renmin GSAI Assoc Prof | B | yankailin@ruc.edu.cn (obfuscated on https://nlp.csai.tsinghua.edu.cn/~lyk) |
| 19 | Jingyang Ou | LLaDA | Co-author (absorbing-diffusion theory) | Renmin GSAI PhD | B | none found |
| 20 | Rongzhen Wang | LLaDA 1.5 | Co-first author (VRPO) | Renmin GSAI | B | none found |
| 21 | Jiahui Gao | Dream / Dream-Coder | Co-first author | HKU SAAS PhD (final yr) | B | sumiler@connect.hku.hk (obfuscated on https://sumilergao.github.io/jiahuig.hku) |
| 22 | Zirui Wu | DreamOn | Co-first author (code infilling) | Peking University | B | none found |
| 23 | Wen Heng | Stable-DiffCoder | Contributor + supervision | ByteDance Seed | B | none found |
| 24 | Yuxuan Song | Stable-DiffCoder + Seed Diffusion | Project lead (Seed Diffusion) | ByteDance Seed (+ AIR-Tsinghua) | B | none public; engages on HF paper page (user yxsong) |
| 25 | Chengze Li | Empirical study | Co-first author | Nanjing U (Tsinghua intern) | B | 231220004@smail.nju.edu.cn (https://arxiv.org/pdf/2509.11252) |
| 26 | Yitong Zhang | Empirical study | Co-first author | Tsinghua College of AI | B | zhangyt26@mails.tsinghua.edu.cn (same) |
| 27 | Liyi Cai | Empirical study | Co-author | Peking University | B | cailiyi@stu.pku.edu.cn (same) |
| 28 | Ge Li | Empirical study | Senior author | PKU School of CS (Professor) | B | lige@pku.edu.cn (same) |
| 29 | Kushagra Trivedi | SpecRef | Co-author | IIIT Hyderabad | B | kushagra.trivedi@students.iiit.ac.in (paper) |
| 30 | Pawan Kumar | SpecRef | Co-author; repo owner | IIIT Hyderabad | B | pawan.kumar@iiit.ac.in (paper) |
| 31 | Navdeep Jaitly | DiffuCoder | Core advising | Apple → Google DeepMind (Oct 2025) | C | none public (LinkedIn, OpenReview) |
| 32 | Xiaolu Zhang | LLaDA | Co-author | Ant Group | C | none found |
| 33 | Jun Hu | LLaDA | Co-author | Ant Group | C | none found |
| 34 | Jun Zhou | LLaDA | Co-author | Ant Group | C | none found |
| 35 | Chunwei Wu | LLaDA 1.5 | Co-author | Ant Group | C | none found |
| 36 | Ji-Rong Wen | LLaDA | Senior author | Renmin GSAI (exec dean) | C | none listed here |
| 37 | Jianfei Chen | LLaDA 1.5 | Co-author | Tsinghua EE | C | none listed here |
| 38 | Xin Jiang | Dream family | Senior co-author | Huawei Noah's Ark Lab | C | none public |
| 39 | Zhenguo Li | Dream family | Senior, core advising | Huawei Noah's Ark Lab | C | none public |
| 40 | Jingwei Dong | Dream-Coder | Co-author | HKU | C | none found |
| 41 | Xueliang Zhao | Dream-Coder | Co-author | HKU | C | none found |
| 42 | Bo Li | Stable-DiffCoder | Contributor | HUST | C | none found |
| 43 | Sichen Liu | Stable-DiffCoder | Contributor | HUST | C | none found |
| 44 | Jing Su | Stable-DiffCoder + Seed Diffusion | Contributor | ByteDance Seed | C | none found |
| 45 | Xiaoye Qu | Stable-DiffCoder | Supervision | HUST | C | none found |
| 46 | Kai Shen | Stable-DiffCoder | Supervision | ByteDance Seed | C | none found |
| 47 | Wei Wei | Stable-DiffCoder | Supervision | HUST | C | none found |
| 48 | Zheng Zhang | Seed Diffusion | Project co-lead | ByteDance Seed | C | none public |
| 49 | Zhijie Deng (+ Xu Wang et al.) | D2F (SJTU) | AR-diffusion-hybrid dLLM, ICLR 2026 | SJTU DENG Lab | C | repo only |
| 50 | Tong Wu et al. | AR-Diffusion (text, 2023) | NeurIPS 2023 text AR-diffusion | MSRA | C | none found |
| 51 | Stefano Ermon | Mercury Coder | Co-founder & CEO, Inception Labs; Stanford Assoc Prof | Stanford / Inception | C | ermon@cs.stanford.edu (https://cs.stanford.edu/~ermon) |
| 52 | Aditya Grover | Mercury Coder | Co-founder & CTO, Inception Labs | UCLA / Inception | C | adityag@cs.ucla.edu (https://samueli.ucla.edu/people/aditya-grover) |
| 53 | Volodymyr Kuleshov | Mercury Coder / MDLM | Co-founder, Inception Labs | Cornell Tech | C | vk379@cornell.edu (https://bowers.cornell.edu/people/volodymyr-kuleshov) |
| 54–96 | DiffusionGemma team (43 named authors, Google DeepMind — see §7) | Gemini Diffusion / DiffusionGemma | Team roster (closest public proxy for the Gemini Diffusion team) | Google DeepMind (London) | C | none personal; corporate surfaces only |

**Counts: 96 people found · Tier A = 10 · Tier B = 20 · Tier C = 66 (incl. 43 DeepMind team members).**

---

## 1. DiffuCoder — Apple MLR + HKU (ICLR 2026, arXiv:2506.20639)

- **Paper:** "DiffuCoder: Understanding and Improving Masked Diffusion Models for Code Generation" — 7B dLLM on 130B code tokens; introduces **AR-ness metrics** (local/global) and **coupled-GRPO** (+4.4% EvalPlus). Sources: https://arxiv.org/abs/2506.20639 · ICLR 2026 PDF: https://proceedings.iclr.cc/paper_files/paper/2026/file/1a5b00e59818e4be1c89855a8b921903-Paper-Conference.pdf · OpenReview PDF: https://openreview.net/pdf/2d4e45d6796a96524496349f4b1bc6d558746226.pdf
- **Authors + affiliations (ICLR camera-ready):** Shansan Gong¹‡², Ruixiang Zhang¹, Huangjie Zheng¹, Jiatao Gu¹, Navdeep Jaitly¹†, Lingpeng Kong²†, Yizhe Zhang¹† — ¹Apple, ²The University of Hong Kong; ‡ work done during Apple internship; † core advising.
- **Paper-published correspondence line (ICLR camera-ready, p.1):** `sansa933@connect.hku.hk; lpk@cs.hku.hk; yizhe_zhang@apple.com` — the designated contact channel for Gong, Kong, and Yizhe Zhang.
- **Repo:** https://github.com/apple-aiml-research/ml-diffucoder (838 stars, 60 forks, actively maintained; evaluation built on Dream + Qwen2.5-Coder eval harnesses). **HF:** https://huggingface.co/apple/ml-diffucoder-7b-base. Apple ML research post: https://machinelearning.apple.com/research/diffucoder
- **Why they specifically care (mapping):** DiffuCoder's own analysis shows code generation has *lower mean, higher variance in global AR-ness* — "the model tends to produce later tokens first, leaving some early masked tokens un-recovered until much later" (https://arxiv.org/html/2506.20639v2 §4.1). That is the population-level version of our per-rollout finding (F2): 58/64 rollouts die at the first code. Their coupled-GRPO reward pipeline already gates on format + Python syntax before test pass rate — they know eval hygiene decides RL signal quality; our 62.47%→37.4% teacher-forced inflation (F1) is the same class of measurement trap. Their RL training was possible on **21K samples** — small-data post-training economics resonates with our 12 GB story (F4).

### 1.1 Shansan (Sansa) Gong — first author — Tier A
- **Role:** PhD candidate at HKU (advisor Lingpeng Kong), SJTU grad; research intern at **Apple MLR Seattle (2025.01–2025.08)** where DiffuCoder was done. Core contributor to the whole HKU diffusion-LM line (DiffuSeq, DiffuLLaMA, Dream/Dream-Coder/DreamOn, Dream-VL).
- **Contact surfaces:** email (two published, above); personal site https://summmeer.github.io (mailto hisansas@gmail.com); GitHub https://github.com/summmeer; Google Scholar https://scholar.google.com/citations?user=F86VNoMAAAAJ; Semantic Scholar https://www.semanticscholar.org/author/Shansan-Gong/2165001433; DBLP https://dblp.org/pid/320/4745.html; alphaXiv https://www.alphaxiv.org/@shansan-gong.
- **Indian-flag tag:** none — Chinese national, Hong Kong based. (Tag for channel-style only; no identity framing.)
- **Why A:** first author of the exact paper; early-career; two published emails; the correspondence line in the camera-ready names her first.

### 1.2 Yizhe Zhang — co-author + Apple code-agent/verifier lead — Tier A
- **Role:** Staff Research Scientist, Apple MLR, Redmond WA. Builds "systems that close the loop between hypothesis and result: agents that write and run code, the **environments and verifiers** they train against, and post-training" — SWE-Gym, CodeAct, ToolSandbox, ASTRA-bench, SSD; text diffusion line: DiffuCoder, CADD, FS-DFM. Ex-Microsoft Research (DialoGPT), ex-Meta; PhD Duke.
- **Contact surfaces:** yizhezhang10@gmail.com (mailto on https://dreasysnail.github.io — "I am always happy to hear from strong students and researchers interested in **code agents, post-training and self-improvement, latent reasoning, text diffusion**") + yizhe_zhang@apple.com (ICLR 2026 paper); personal site https://dreasysnail.github.io; Twitter https://twitter.com/YizheZhangNLP; LinkedIn https://www.linkedin.com/in/yizhe-zhang-42810534; GitHub https://github.com/dreasysnail; Scholar https://scholar.google.com/citations?user=WDVMfggAAAAJ.
- **Indian-flag tag:** none — Chinese national, US based.
- **Why A:** his site *explicitly invites* outreach on text diffusion + code agents; he owns the verifier/bench side of DiffuCoder, which is exactly our deterministic pytest-referee methodology. Senior Area Chair ICML 2027.

### 1.3 Lingpeng Kong — senior author, PI of BOTH DiffuCoder and the Dream family — Tier B
- **Role:** Assistant Professor, School of Computing and Data Science, HKU (Director of HKU NLP); also affiliated with Google DeepMind (per Scholar profile); ex-GDM research scientist 2017–2020; CMU PhD (Noah Smith / Chris Dyer). Senior author on Dream 7B, Dream-Coder 7B, DreamOn, DiffuCoder, DiffuLLaMA.
- **Contact surfaces:** lpk@cs.hku.hk (published in the ICLR 2026 DiffuCoder camera-ready p.1 and on https://www.lawtech.hku.hk/people/lingpeng-kong); homepage https://ikekonglp.github.io; lab https://nlp.cs.hku.hk + blog https://hkunlp.github.io; Scholar https://scholar.google.com/citations?user=f1hBi5wAAAAJ; lab X https://x.com/hkunlp2020.
- **Why B (not A):** the single most central person in diffusion-for-code, but a busy PI with ~10 students on these papers; realistic best case is delegation to Gong/Ye/Xie/Zheng, who are already A-tier targets.
- **Indian-flag tag:** none.

### 1.4 Jiatao Gu — core advising — Tier B
- **Role:** Assistant Professor (CIS), University of Pennsylvania (since Jul 2025; GRASP Lab, GMLR Lab) + Apple MLR Staff Research Scientist; ex-Meta FAIR. Generative modeling across text/image/video; DART, STARFlow.
- **Contact surfaces:** X https://x.com/thoma_gu; LinkedIn https://www.linkedin.com/in/jiatao-gu-204b2672; alphaXiv https://www.alphaxiv.org/@jiatao-gu. **No public email found** (do not construct one).
- **Why B:** newly-minted professor actively recruiting; core advising on DiffuCoder. Contact path is X/LinkedIn, not email.

### 1.5 Navdeep Jaitly — core advising — Tier C
- **Role:** Machine Learning Research Scientist at Apple (2021–2025), Distinguished Scientist at Apple (Sep–Oct 2025), **Principal Scientist at Google DeepMind since Oct 2025**. PhD Toronto (Hinton); diffusion LM work incl. FS-DFM.
- **Contact surfaces:** LinkedIn https://www.linkedin.com/in/navdeep-jaitly-7b6a671a; OpenReview https://openreview.net/profile?id=~Navdeep_Jaitly1; peopleofsi.com profile. **No public email found.**
- **Indian-flag tag:** likely Indian-origin (Sikh-pattern name; **unverified inference**); US-based (Mountain View). Channel-style tag only.
- **Why C:** just moved to DeepMind; no public email; corporate triage.

### 1.6 Ruixiang Zhang — co-author — Tier B
- **Role:** Research Scientist, Apple MLR (2023–); PhD Mila / U. Montréal (Liam Paull + Yoshua Bengio); Analog Bits (discrete diffusion for binary data, with Geoffrey Hinton); MetaGAN; recent: DiffuCoder, LoopCD.
- **Contact surfaces:** ruixiang.zhang@umontreal.ca (published on his site https://ruixiangz.me — his Mila-era address, still the only one published); X https://x.com/onloglogn; GitHub/Twitter via site; Scholar https://scholar.google.com/citations?user=VQYdApgAAAAJ; alphaXiv https://www.alphaxiv.org/@ruixiang-zhang.
- **Why B:** publicly active on X; diffusion-for-discrete-data pedigree (Analog Bits is an ancestor of masked diffusion); umontreal.ca address may be stale — X is the reliable channel.

### 1.7 Huangjie Zheng — co-author — Tier B
- **Role:** ML Researcher, Apple MLR (2024–); PhD Statistics (Duke, Mingyuan Zhou group — Diffusion-GAN, CARD, Score Identity Distillation); now diffusion-for-code + faster diffusion training.
- **Contact surfaces:** X https://x.com/UnderGroundJeg (posted the DiffuCoder release); OpenReview https://openreview.net/profile?id=~Huangjie_Zheng1; Scholar https://scholar.google.com/citations?user=Vl5wCXsAAAAJ; alphaXiv https://www.alphaxiv.org/@huangjie-zheng. **No public email found.**
- **Why B:** junior Apple researcher, publicly posting; the corruption-schedule/training-efficiency angle maps to our NCM-style corruption retrain (F3).

---

## 2. LLaDA / LLaDA 1.5 — Renmin University GSAI + Ant Group (NeurIPS 2025 oral; arXiv:2502.09992)

- **Paper:** "Large Language Diffusion Models" — 8B masked-diffusion LLM trained from scratch (2.3T tokens), competitive with LLaMA3 8B. NeurIPS 2025 **oral**. Sources: https://arxiv.org/abs/2502.09992 · project page https://ml-gsai.github.io/LLaDA-demo · repo https://github.com/ML-GSAI/LLaDA (4k stars, 291 forks).
- **Authors:** Shen Nie¹, Fengqi Zhu¹, Zebin You¹, Xiaolu Zhang², Jingyang Ou¹, Jun Hu², Jun Zhou², Yankai Lin¹, Ji-Rong Wen¹, Chongxuan Li¹ — ¹Renmin University of China, ²Ant Group.
- **Follow-on:** LLaDA 1.5 (VRPO; arXiv:2505.19223) — Fengqi Zhu*, Rongzhen Wang*, Shen Nie, Xiaolu Zhang, Chunwei Wu, Jun Hu, Jun Zhou, Jianfei Chen (Tsinghua), Yankai Lin†, Ji-Rong Wen†, Chongxuan Li†‡ (project leaders; corresponding). Project page: https://ml-gsai.github.io/LLaDA-1.5-Demo
- **No emails published in the papers** (checked arXiv HTML v3 and repo README). Individual sites carry the published addresses listed below.
- **Why they specifically care (mapping):** LLaDA is *the* evaluation battleground for masked diffusion at scale; its likelihood/NLL-based evals and its fixed-length (max 256/512) inference are exactly where our F1 (padded targets inflate teacher-forced evals 62.47%→37.4%) bites. LLaDA 1.5's VRPO exists because masked-diffusion log-likelihood estimates are high-variance — our measurement discipline (deterministic pytest referees, pre-registered gates) is directly complementary. Shen Nie's "RL for Diffusion Language Models" agenda (on his site) maps to our rollout-death findings (F2).

### 2.1 Shen Nie — first author — Tier A
- **Role:** PhD student, Gaoling School of AI, Renmin (advisor Chongxuan Li); expects to graduate June 2027 **and is openly seeking postdoc/researcher positions**; top-seed research intern at ByteDance (diffusion LMs, Mar 2025–present); prior Ant Group, Sea AI Lab. First diffusion transformer (ViT backbone, CVPR 2023), "Scaling up masked diffusion models on text" (ICLR 2025), LLaDA (NeurIPS 2025 oral).
- **Contact surfaces:** **nieshen@ruc.edu.cn** (published on https://nieshenx.github.io); site https://nieshenx.github.io; GitHub https://github.com/nieshenx; Google Scholar https://scholar.google.com/citations?user=mVaNdrsAAAAJ; alphaXiv https://www.alphaxiv.org/@shen-nie.
- **Indian-flag tag:** none — Chinese national, Beijing based.
- **Why A:** first author of the flagship 8B dLLM; a job-seeking student who benefits from citing independent, honest replication evidence; email published on his site.

### 2.2 Fengqi Zhu — LLaDA 1.5 first author — Tier B
- **Role:** Researcher/PhD, Renmin GSAI; first author of LLaDA 1.5 (VRPO); also "Your absorbing discrete diffusion secretly models the conditional distributions of clean data" (ICLR 2025), LLaDA-MoE, DLLM-Searcher.
- **Contact surfaces:** alphaXiv https://www.alphaxiv.org/@fengqi-zhu; CatalyzeX author page. **No public email found.**
- **Why B:** owns the post-training/alignment line; VRPO's variance problem is adjacent to our measurement findings; no published email though.

### 2.3 Zebin You — co-author; length-adaptive dLLMs — Tier B
- **Role:** Renmin (PhD/researcher, Chongxuan Li group); co-author LLaDA; first author LLaDA-V (CVPR 2026); **LLaDA-o: length-adaptive omni diffusion model** (arXiv:2603.01068) — variable-length generation for diffusion; also masked-image-generation unification (ICML 2025).
- **Contact surfaces:** Google Scholar https://scholar.google.com/citations?user=SO4cpVQAAAAJ; alphaXiv https://www.alphaxiv.org/@zebin-you; ACM profile https://dl.acm.org/profile/99661226152. **No public email found.**
- **Why B:** LLaDA-o attacks fixed-length generation — the exact pathology behind our F1 (fixed-length padded targets); his theory of absorbing diffusion = conditional modeling also connects to why teacher-forced evals inflate.

### 2.4 Chongxuan Li — PI — Tier B
- **Role:** Tenure-track Associate Professor, GSAI, Renmin; LLaDA/LLaDA 1.5 senior + corresponding author; DPM-Solver, ProlificDreamer; NeurIPS oral track record; runs the GSAI-ML group.
- **Contact surfaces:** **chongxuanli@ruc.edu.cn** — published in obfuscated form ("chongxuanli [at] ruc (dot) edu (dot) cn") on his homepage https://zhenxuan00.github.io; Scholar https://scholar.google.com/citations?user=UKMcQn4AAAAJ; alphaXiv https://www.alphaxiv.org/researchers/chongxuan-li.
- **Why B:** PI and corresponding author of the whole line; escalation-level (busy professor), but the group demonstrably publishes evaluation-sensitive follow-ups.

### 2.5 Yankai Lin — LLaDA 1.5 project leader — Tier B
- **Role:** Tenure-track Associate Professor, GSAI, Renmin; LLaDA co-author; LLaDA 1.5 project leader (†); knowledge-graph/LLM researcher.
- **Contact surfaces:** **yankailin@ruc.edu.cn** — published in obfuscated form ("yankailin [at] ruc.edu.cn") on his homepage https://nlp.csai.tsinghua.edu.cn/~lyk; Scholar https://scholar.google.com/citations?user=j8K1FqEAAAAJ.

### 2.6 Others (Tier B/C, brief)
- **Jingyang Ou** (B) — Renmin GSAI PhD; LLaDA co-author; "Your absorbing discrete diffusion secretly models the conditional distributions of clean data" (ICLR 2025) — the theory behind why masked-position-only losses mislead evals; no public email found; OpenReview/alphaXiv profiles.
- **Rongzhen Wang** (B) — Renmin GSAI; LLaDA 1.5 co-first author (VRPO); no public email found.
- **Xiaolu Zhang, Jun Hu, Jun Zhou** (C) — Ant Group co-authors (LLaDA + 1.5); **Chunwei Wu** (C) — Ant Group (LLaDA 1.5); **Jianfei Chen** (C) — Tsinghua EE (LLaDA 1.5); **Ji-Rong Wen** (C) — Renmin GSAI executive dean, senior author. No public emails found for any.

---

## 3. Dream family — HKU NLP + Huawei Noah's Ark Lab (Dream 7B, Dream-Coder 7B, DreamOn)

- **Dream 7B** (arXiv:2508.15487): Jiacheng Ye*, Zhihui Xie*, Lin Zheng*, Jiahui Gao*, Zirui Wu, Xin Jiang, Zhenguo Li, Lingpeng Kong. 7B diffusion LM adapted from Qwen2.5 7B weights; context-adaptive token-level noise rescheduling. Blog: https://hkunlp.github.io/blog/2025/dream · repo https://github.com/DreamLM/Dream · weights https://huggingface.co/Dream-org
- **Dream-Coder 7B** (arXiv:2509.01142, July 2025): Zhihui Xie*, Jiacheng Ye*, Lin Zheng*, Jiahui Gao*, Jingwei Dong, Zirui Wu, Xueliang Zhao, Shansan Gong, Xin Jiang, Zhenguo Li†, Lingpeng Kong†. **First fully open diffusion LLM for code: adapted from Qwen2.5-Coder 7B on 322B tokens**, SFT that "mitigates padding anomalies via random truncation and a **padding penalty**", then RL with verifiable rewards; 21.4% pass@1 LiveCodeBench. Blog: https://hkunlp.github.io/blog/2025/dream-coder · repo https://github.com/DreamLM/Dream-Coder
- **DreamOn** (ICLR 2026, arXiv:2602.01326): Zirui Wu*, Lin Zheng*, Zhihui Xie, Jiacheng Ye, Jiahui Gao, Shansan Gong, Yansong Feng, Zhenguo Li, Wei Bi, Guorui Zhou, Lingpeng Kong — diffusion code **infilling beyond fixed-size canvas** (dynamic, variable-length generation). Blog: https://hkunlp.github.io/blog/2025/dreamon
- **Why they specifically care (mapping):** this is the closest published program to Chintak's architecture: a diffusion model built **on a Qwen-family code trunk**. Dream-Coder explicitly identified and fixed the padding anomaly in SFT (random truncation + padding penalty) — our F1 quantifies the same pathology at head-scale with a 62.47%→37.4% gap; Dream-Coder's RL-with-verifiable-rewards is our deterministic pytest referee setup; DreamOn's "beyond fixed-size canvas" is the generation-side answer to fixed-length padded targets. "Beyond Autoregression: Discrete Diffusion for Complex Reasoning and Planning" (Ye et al., ICLR 2025) is the planning-level version of our F2 (rollouts die at the first code; errors don't compound). **This team is the best single opener for the Chintak story.**

### 3.1 Zhihui Xie — Dream-Coder first author — Tier A
- **Role:** 3rd-year PhD student, HKU (advisors Lingpeng Kong + Qi Liu); MS SJTU; intern at Meta Superintelligence Labs (Summer 2025). Led Dream-Coder 7B (Qwen2.5-Coder adaptation, padding-penalty SFT, RLVR); also critic-RL, POLARIS, DreamOn co-author.
- **Contact surfaces:** site **https://zhxie.site** (mirror https://zhxieml.github.io — "If you are interested in my work or would simply like to connect, feel free to reach out via **WeChat**"; no email published); X https://x.com/_zhihuixie; OpenReview https://openreview.net/profile?id=~Zhihui_Xie2; Scholar https://scholar.google.com/citations?user=Jml8NvkAAAAJ; GitHub via site.
- **Indian-flag tag:** none — Chinese national, Hong Kong based.
- **Why A:** he personally built the Qwen2.5-Coder→diffusion model and fought the padding anomaly; first contact via X or OpenReview since no email is published.

### 3.2 Jiacheng Ye — Dream 7B / Dream-Coder co-first author — Tier A
- **Role:** final-year PhD, HKU CS (Lingpeng Kong + Tao Yu, HKUNLP); co-first author of Dream 7B, Dream-Coder 7B; first author of "Beyond Autoregression: Discrete Diffusion for Complex Reasoning and Planning" (ICLR 2025) and Diffusion of Thoughts (NeurIPS 2024); now driving Dream-VL/VLA and a 35B diffusion LLM (DiffuSpace/Clover-35B preview on his GitHub).
- **Contact surfaces:** site https://jiacheng-ye.github.io; GitHub https://github.com/jiacheng-ye; Scholar https://scholar.google.com/citations?user=gh0CyxgAAAAJ. **No published email found** — contact via site/GitHub.
- **Why A:** the most prolific diffusion-LM student in the Kong group; his "diffusion-vs-AR planning" paper is the conceptual frame our first-token-death data feeds.

### 3.3 Lin Zheng — Dream / Dream-Coder / DreamOn co-first author — Tier A
- **Role:** 4th-year CS PhD, HKU (Lingpeng Kong); co-first author Dream 7B, Dream-Coder 7B, DreamOn; first author of the **reparameterized discrete diffusion (RDM)** theory that Dream builds on; "Self-Infilling Code Generation" (ICML 2024); EvaByte; student researcher at Google DeepMind (Sep–Dec 2025, Joshua Maynez).
- **Contact surfaces:** **linzheng@connect.hku.hk** — published on his CV (https://lzhengisme.github.io/data/cv_linzheng_may2026.pdf); site https://lzhengisme.github.io; GitHub https://github.com/LZhengisme; Scholar https://scholar.google.com/citations?user=3NXH0t8AAAAJ; alphaXiv https://www.alphaxiv.org/@lin-zheng.
- **Why A:** RDM's corruption/reweighting math is the direct theoretical home for our NCM-style corruption + first-code-weighted retrain (F3); published email; early-career.

### 3.4 Jiahui Gao — co-first author — Tier B
- **Role:** 4th-year PhD candidate, HKU SAAS (Statistics; Stephen Lee + Lingpeng Kong); co-first author Dream 7B + Dream-Coder 7B; Diffusion of Thoughts; LLaMA-Pro.
- **Contact surfaces:** **sumiler@connect.hku.hk** — published in obfuscated form ("sumiler(at)connect(dot)hku(dot)hk") on his site https://sumilergao.github.io/jiahuig.hku; Scholar https://scholar.google.com/citations?user=0LzbaZcAAAAJ.

### 3.5 Zirui Wu — DreamOn co-first author — Tier B
- **Role:** Peking University (per Scholar/Dream-Coder listing); co-first author of DreamOn (variable-length diffusion code infilling, ICLR 2026) and co-author Dream 7B/Dream-Coder.
- **Contact surfaces:** no public email/site found; paper repos https://github.com/DreamLM/Dreamon, https://github.com/DreamLM/Dream-Coder.
- **Why B:** DreamOn's variable-length generation is the cleanest published countermeasure to fixed-length padding (F1).

### 3.6 Huawei seniors (Tier C)
- **Xin Jiang** — Huawei Noah's Ark Lab senior researcher on all three Dream-family papers; **Zhenguo Li** — Noah's Ark Lab director-level, core advising (†). Neither has a public personal email; contact path would be via repo issues on https://github.com/DreamLM/* (maintained by the HKU side) — not worth a cold channel.

---

## 4. ByteDance Seed diffusion-code line — Stable-DiffCoder (HUST + ByteDance Seed) and Seed Diffusion

### 4.1 Stable-DiffCoder (arXiv:2601.15892, Jan 2026)
- **Paper:** "Stable-DiffCoder: Pushing the Frontier of Code Diffusion Large Language Model" — block-diffusion **continual pretraining on the AR Seed-Coder 8B checkpoint** (small-block diffusion, block size 4; 1.3T tokens); controlled study showing diffusion training can *exceed* the AR counterpart under identical data/architecture; SOTA among 8B code DLLMs; any-order modeling helps editing/reasoning and low-resource languages. Sources: https://arxiv.org/abs/2601.15892 · PDF: https://arxiv.org/pdf/2601.15892 · repo: https://github.com/ByteDance-Seed/Stable-DiffCoder · ByteDance Seed page: https://research.doubao.com/en/public_papers/stable-diffcoder-pushing-the-frontier-of-code-diffusion-large-language-model
- **Contributions block (PDF §6):** Project Lead / Core Contributor: **Chenghao Fan¹²**; Contributors: Wen Heng², Bo Li², Sichen Liu¹, Yuxuan Song², Jing Su²; Supervision: Wen Heng², Xiaoye Qu¹, Kai Shen², Wei Wei¹. ¹Huazhong University of Science and Technology, ²ByteDance Seed.
- **Why they specifically care (mapping):** Stable-DiffCoder is *an AR-coder checkpoint retrained with diffusion corruption under a controlled budget* — architecturally and methodologically the closest published cousin of Chintak's frozen-Qwen-trunk + NCM-style corruption retrain (F3). Their small-block (size-4) curriculum to keep contexts AR-like is a direct alternative to our first-code-weighted loss. Their "controlled data + compute" methodology is the published analog of our 12 GB honest-economics claim (F4).
- **Contact (published):** repo README — "**If you have any question, feel free to contact 📫 facicofan@gmail.com**" (https://github.com/ByteDance-Seed/Stable-DiffCoder). Models on HF: https://huggingface.co/collections (ByteDance-Seed org).

#### Chenghao Fan — project lead — Tier A
- **Role:** Project lead + core contributor of Stable-DiffCoder; HUST School of CS & Technology (joint with ByteDance Seed).
- **Contact surfaces:** **facicofan@gmail.com** (published in the official repo README, URL above); repo issues; ByteDance Seed publication page.
- **Indian-flag tag:** none — Chinese national.
- **Why A:** designated public contact of an actively-maintained, diffusion-on-AR-trunk code model; a graduate-student-level lead who personally ran the controlled AR-vs-diffusion study.

#### Supporting cast (Tier B/C)
- **Wen Heng** (B) — ByteDance Seed; contributor + supervision; no public email.
- **Yuxuan Song** (B) — ByteDance Seed + AIR-Tsinghua; **project lead of Seed Diffusion** (see below); co-author here; **answers questions publicly on the HuggingFace paper page** (user `yxsong`: https://huggingface.co/papers/2508.02193).
- **Bo Li, Sichen Liu, Jing Su, Xiaoye Qu, Kai Shen, Wei Wei** (C) — contributors/supervision at HUST or ByteDance Seed; no public emails; reachable only via the repo contact address.

### 4.2 Seed Diffusion Preview (arXiv:2508.02193, Aug 2025)
- **Paper:** "Seed Diffusion: A Large-Scale Diffusion Language Model with High-Speed Inference" — discrete-state diffusion LM with **code generation as its experimental domain**; 2,146 tokens/s on H20 GPUs; two-stage diffusion training (pattern filling → logic editing), constrained-order learning, on-policy efficient parallel decoding; new speed-quality Pareto SOTA for code models. Sources: https://arxiv.org/abs/2508.02193 · HTML: https://arxiv.org/html/2508.02193v1 · ByteDance Seed blog: https://seed.bytedance.com/en/blog/seed-research-seed-diffusion-preview-released-a-diffusion-language-model-delivering-breakthrough-2-146-tokens-s-inference-speed · HF: https://huggingface.co/papers/2508.02193
- **Project leads:** **Yuxuan Song¹²³, Zheng Zhang¹³** (alphabetical); core contributors incl. Cheng Luo; contributors incl. Jing Su, Ge Zhang, Wenhao Huang; supervision incl. Mingxuan Wang, Wei-Ying Ma, Ya-Qin Zhang, Yonghui Wu, Hao Zhou. Affiliations: ¹ByteDance Seed, ²AIR-Tsinghua, ³(Shanghai).
- **Why they care (mapping):** their two-stage curriculum ("pattern filling → logic editing") and constrained-order learning are an industrial-scale answer to the structural-vs-logical failure SpecRef and we both measure (F2); the speed story pairs naturally with honest small-scale replication economics (F4).
- **Contacts:** no personal emails published; Yuxuan Song replies on the HF paper page (user `yxsong`) — that is the one live public channel; otherwise the repo/org.
- **Tiers:** Yuxuan Song — B (public, responsive, dual-paper role); Zheng Zhang — C; the rest — team-level C.

---

## 5. "Exploring the Potential of Diffusion LLMs in Code Generation" — Tsinghua + PKU (TOSEM 2026, arXiv:2509.11252)

- **Paper:** first systematic empirical study of diffusion LLMs for code (7 representative dLLMs; HumanEval/MBPP/LiveCodeBench + long-code experiments; findings: promising-but-uneven ability, stronger length extrapolation, practical decoding guidance, future directions). Sources: https://arxiv.org/abs/2509.11252 · PDF (emails on p.1): https://arxiv.org/pdf/2509.11252 · TOSEM just-accepted 2026.
- **Authors (equal contribution *):** Chengze Li* (Tsinghua intern + Nanjing University), Yitong Zhang* (Tsinghua), **Jia Li*† (corresponding)** (College of AI, Tsinghua), Liyi Cai (Peking University), Ge Li (Peking University).
- **Published emails (paper PDF p.1, "Authors' Contact Information"):**
  - Chengze Li — 231220004@smail.nju.edu.cn
  - Yitong Zhang — zhangyt26@mails.tsinghua.edu.cn
  - **Jia Li — jia_li@mail.tsinghua.edu.cn** (also obfuscated on his homepage)
  - Liyi Cai — cailiyi@stu.pku.edu.cn
  - Ge Li — lige@pku.edu.cn
- **Why they specifically care (mapping):** this is the evaluation-of-dLLMs-for-code paper. Their agenda — "factors impacting effectiveness and efficiency, practical guidance" — is precisely where our four findings land: F1 (teacher-forced eval inflation) is a new factor they have not measured; F2 (first-token deaths, non-compounding errors) explains part of their observed pass@1 variance; F4 (12 GB replication) extends their open-science posture (they open-sourced all code/data/results).
- **Per-person:**
  - **Jia Li (Tier A)** — tenure-track Assistant Professor, College of AI, Tsinghua (since Aug 2025); PhD PKU (Zhi Jin, Ge Li); leads Tsinghua AI Agent Group; also DiffuTester (EMNLP 2026), grammar-constrained decoding for dLLMs (Lookahead-then-Verify, arXiv:2602.00612), Evocodebench, aiXcoder-7B. Site: https://lj2lijia.github.io (email published obfuscated: jia_li(at)mail.tsinghua.edu.cn); faculty page https://collegeai.tsinghua.edu.cn/en/People/Full_time_PI/Jia_Li.htm; alphaXiv https://www.alphaxiv.org/@jia-li-7. Corresponding author with a published inbox — the best contact for this team.
  - **Chengze Li (B), Yitong Zhang (B), Liyi Cai (B)** — student co-first authors / co-author with published emails in the paper; realistic secondary contacts.
  - **Ge Li (B)** — Professor, School of Computer Science, Peking University; legendary AI4SE group (aiXcoder, CodeGeeX-adjacent lineage); senior author; email published in the paper PDF.

---

## 6. SpecRef — IIIT Hyderabad + Microsoft (ACL GEM workshop 2026, arXiv:2606.27474)

- **Paper:** "Speculative Refinement: A Hybrid Autoregressive Diffusion Decoding Strategy and Its Behavior Across Benchmarks" — training-free hybrid (Phi-2 2.7B drafter → entropy-guided selective masking → LLaDA-8B refiner); +25.8% absolute accuracy over standalone diffusion on code; **and an evaluation-honesty paper in disguise**: (1) code benchmarks conflate structural discovery with logical correctness (syntactic scaffold lifts LLaDA from ~0% to >20% HumanEval); (2) refinement tension — multi-stage correction degrades already-correct tokens; (3) log-likelihood vs generative evaluation rank models differently; (4) standard Python post-processing (.strip(), textwrap.dedent()) silently breaks code evaluation for non-AR generators. Sources: https://arxiv.org/abs/2606.27474 · PDF: https://arxiv.org/pdf/2606.27474 · ACL Anthology: https://aclanthology.org/2026.gem-main.33.pdf · code: https://github.com/misterpawan/specref-eval
- **Authors + published emails (paper PDF p.1 + ACL Anthology):**
  - **Aditi Gupta** — IIIT Hyderabad, India — aditi.gu@research.iiit.ac.in — **Tier A**
  - **Neel Mishra** — Microsoft — mishraneel99@gmail.com — **Tier A**
  - **Kushagra Trivedi** — IIIT Hyderabad, India — kushagra.trivedi@students.iiit.ac.in — Tier B
  - **Pawan Kumar** — IIIT Hyderabad, India — pawan.kumar@iiit.ac.in — Tier B (owns the GitHub repo as `misterpawan`)
- **Why they specifically care (mapping):** their finding (1) is the mirror image of our F2 — their scaffold experiment shows baseline failure is *structural*; our 58/64 first-token deaths + non-compounding prefix-code damage (1.3/2.6/13.6 pts) is token-level evidence for the same conclusion, from a different (VQ-code, non-diffusion) non-AR system. Their finding (4) is the same genre as our F1 (eval machinery silently inflates/deflates non-AR models). A small independent team publishing evaluation-honesty findings at a workshop is the most likely audience on this list to genuinely engage with a replication. Neel Mishra's acceptance post ends: "**Glad to chat with anyone working on diffusion LLMs or speculative decoding**" (https://www.linkedin.com/posts/neel-mishra-817846167_happy-to-share-that-our-paper-speculative-activity-7456093121010122752-KrYK).
- **Indian-flag tags (communication-style only):** all four carry Indian-pattern names; Aditi Gupta, Kushagra Trivedi, Pawan Kumar are **India-based (IIIT Hyderabad, IST)**; Neel Mishra is at Microsoft (India-based likely, unverified). Zero shared-identity framing permitted; opener = their measured numbers + our measured numbers.
- **Contact surfaces:** published emails above; Neel Mishra LinkedIn https://www.linkedin.com/in/neel-mishra-817846167; GitHub https://github.com/misterpawan (specref-eval repo).

---

## 7. Gemini Diffusion — Google DeepMind (London) + DiffusionGemma technical report

- **Gemini Diffusion:** proprietary experimental text-diffusion model (Aug 2025), "converts random noise into coherent text or code"; ~1,479–2,000 tok/s; HumanEval 89.6% vs Gemini 2.0 Flash-Lite's 90.2%. Sources: blog https://blog.google/innovation-and-ai/models-and-research/google-deepmind/gemini-diffusion · no paper, **no named author list** for Gemini Diffusion itself.
- **Closest public proxy for the team:** the **DiffusionGemma Technical Report** (arXiv:2608.00146, submitted 31 Jul 2026) — the same DeepMind text-diffusion group's open-weights model (fine-tuned Gemma 4 MoE, 25.2B/3.8B active; 256-token blocks; SFT→RL+sampler-distillation; ~1,500 tok/s on one H100; retains AR capability → "a path toward **hybrid diffusion-AR decoding**"). Sources: https://arxiv.org/abs/2608.00146 · model card https://gemma.ai/models/diffusiongemma/model-card · HF https://huggingface.co/papers/2608.00146
- **Named team roster (43 authors, arXiv abs page):** Adrien Ali Taïga, James Assiene, Daniele Calandriello, Rahma Chaabouni, João Gante, Tamara von Glehn, Nate Keating, Chris Knutsen, Martin Kukla, Tianlin Liu, Ivan Lobov, Ofir Nabati, João Gabriel Oliveira, Nicolas Perez-Nieves, Nastasia Prutianova, Bobak Shahriari, **Jean Tarbouriech** (arXiv submitter), Pavel Tyletski, Çağlar Ünlü, Cindy Wu, Glenn Cameron, Jerome Connor, Sertan Girgin, Maarten Grootendorst, Alon Levkovitch, Eliya Nachmani, Omar Sanseviero, Piotr Stanczyk, Quentin Berthet, Andrew Campbell, Clément Crepy, Valentin De Bortoli, **Arnaud Doucet**, Romuald Elie, Alexandre Galashov, Klaus Greff, Alexis Jacq, David Ruhe, Yu-Han Wu, **Sebastian Flennerhag**, **Brendan O'Donoghue**, George Scrivener, Shantanu Thakoor.
- **Why they'd care (mapping):** DiffusionGemma's headline contribution is the **hybrid diffusion-AR path** — Chintak is a working instance (AR Qwen trunk + diffusion-style head writing repo edits); their RL stage ("SD-RL shortens generations") and sampler distillation interact with exactly the step-count/parallelism trade-offs our rollout autopsy measures (F2). Their 10%-of-token-budget fine-tuning recipe is the industrial version of our F4 economics.
- **Contact surfaces:** **no personal emails published**; the team hires via a London "Research Scientist, Gemini Diffusion" posting (https://www.hiredinai.com/ai-research-scientist-jobs/research-scientist-gemini-diffusion-at-google-deepmind-cb3874b7). Public channels: the Google blog, the arXiv/alphaXiv page (https://www.alphaxiv.org/abs/2608.00146), HF paper page, and X posts by team members (e.g., the launch thread shout-outs). Jean Tarbouriech (ex-Mila) is the arXiv submitter and a reasonable first public @; Arnaud Doucet and Bobak Shahriari are the senior names.
- **Tier C** for all 43 (corporate triage, no published personal addresses). A GitHub issue on the DiffusionGemma repo or an alphaXiv comment are the realistic public touchpoints.
- **Indian-flag tags:** none of the 43 flagged; several Indian-pattern surnames exist in the roster (e.g., Nachmani? no — Eliya Nachmani is Israeli; **Rahma Chaabouni** Tunisian; treat all as unverified/none). No identity angle, as always.

---

## 8. Mercury Coder — Inception Labs (commercial diffusion LLM, code-first product line)

- **What:** Mercury Coder (Feb 2025) was the first commercial-grade diffusion LLM, launched code-first; Mercury line now at 1,000+ tok/s with $50M seed (Nov 2025, Menlo Ventures). Company: https://inceptionlabs.ai. Sources: https://aiwiki.ai/wiki/mercury_inception · https://www.aitechscene.com/companies/inception-labs
- **Founders (all three co-founders are public professors with published emails):**
  - **Stefano Ermon (C)** — Co-founder & CEO; Associate Professor of CS, Stanford (diffusion-modeling pioneer). **ermon@cs.stanford.edu** — published on https://cs.stanford.edu/~ermon (and CV: https://cs.stanford.edu/~ermon/papers/cv.pdf; also ermon@stanford.edu on https://csd9.sites.stanford.edu/people/stefano-ermon).
  - **Aditya Grover (C)** — Co-founder & CTO; Assistant Professor, UCLA CS (MINT lab). **adityag@cs.ucla.edu** — published on https://samueli.ucla.edu/people/aditya-grover and (obfuscated) on https://aditya-grover.github.io. Indian-origin (**unverified inference**; US-based) — communication-style tag only.
  - **Volodymyr Kuleshov (C)** — Co-founder; Joan Eliasoph Assistant Professor, Cornell Tech; **MDLM co-author** ("Simple and Effective Masked Diffusion Language Models", with Subham Sahoo — the SEDD/MDLM lineage under all the teams above). **vk379@cornell.edu** — published on https://bowers.cornell.edu/people/volodymyr-kuleshov.
- **Why they'd care (mapping):** Mercury's value proposition is code speed + quality; eval honesty (F1/F2) and honest small-batch replication economics (F4) are commercially relevant, and Kuleshov's MDLM is in the citation lineage of LLaDA/DiffuCoder/Dream. But all three are company executives now — Tier C (long shot; Ermon/Grover/Kuleshov inboxes triaged). Scholar profiles: Ermon https://scholar.google.com/citations?user=7WdNQ4YAAAAJ… (via Stanford page), Grover https://scholar.google.com/citations?user=oOhnPUgAAAAJ, Kuleshov https://scholar.google.com/citations?user=RY_t8XAAAAAJ.

---

## 9. "AR-Diffusion" — dead-end documentation (do not chase)

The task list named "AR-Diffusion" among diffusion-LM-for-code teams. Findings after four targeted searches:
1. **No 2025–2026 paper titled "AR-Diffusion" for code generation is findable.** Queries on the exact phrase ("Utilizing Unified Mask-Discrete Diffusion for Auto-Regressive Code Generation") return no matching arXiv record.
2. The name resolves to three *different* real things:
   - "AR-Diffusion: Auto-Regressive Diffusion Model for Text Generation" — MSRA, NeurIPS 2023, arXiv:2305.09515 (Tong Wu, Zhihao Fan, Xiao Liu, Yeyun Gong, … Nan Duan, Wei-Zhu Chen) — **text, not code**; authors are not code-diffusion people. Tier C, not worth outreach. Source: https://arxiv.org/abs/2305.09515
   - "AR-Diffusion: Asynchronous Video Generation with Auto-Regressive Diffusion" — ByteDance, CVPR 2025, arXiv:2503.07418 — **video**, not code. Source: https://arxiv.org/abs/2503.07418
   - The AR-diffusion-*hybrid-for-dLLMs* line that IS real and current: **D2F — "Diffusion LLMs Can Do Faster-Than-AR Inference via Discrete Diffusion Forcing"** (SJTU DENG Lab, ICLR 2026, arXiv:2508.09192; authors Xu Wang, Chenkai Xu, Yijie Jin, Jiachun Jin, Hao Zhang, Zhijie Deng; repo https://github.com/SJTU-DENG-Lab/Discrete-Diffusion-Forcing). Block-sequential + intra-block-diffusion generation on LLaDA/Dream. **Tier C for outreach** (efficiency-focused, not code-specific; no published emails; Zhijie Deng is an SJTU professor, contactable via the repo).
3. The arXiv ID in the outreach list, **2508.09148, is the "Motif 2.6B Technical Report"** (Motif Technologies) — an AR foundation model, not AR-Diffusion, not diffusion at all. Do not use that ID in any email.

**Recommendation:** drop "AR-Diffusion" as a target; the Chintak-relevant AR-diffusion-hybrid people are already covered elsewhere in this dossier (DiffusionGemma's hybrid path, SpecRef's AR-drafter + diffusion-refiner, D2F as a C-tier bonus).

---

## 10. Other adjacent diffusion-LM-for-code work noted while hunting (not dossier entries)

- **DreamOn** and **Dream-Coder** are covered in §3 (same HKU team).
- **"Constrained Code Generation with Discrete Diffusion"** (arXiv:2605.16829) — intervention/remasking for constraints; no major-team contact surface. Source: https://arxiv.org/abs/2605.16829
- **"Diffusion is a Code Repair Operator and Generator"** (arXiv:2508.11110) — small paper. Source: https://arxiv.org/abs/2508.11110
- **Fast-dLLM / Fast-dLLM v2** (Cornell: Chengyue Wu et al.) and **S2D2** (self-speculation decoding) — decoding acceleration for dLLMs, general-purpose; not code teams. Not included.
- **LLaDA 2.0 / WeDLM / SDLM / LLaDA-MoE** appear as baselines in Stable-DiffCoder's tables; LLaDA-MoE (arXiv:2509.24389) is Fengqi Zhu/Zebin You et al. — same Renmin camp as §2.
- **DiffuGrader / DiffuTester** — DiffuTester is Jia Li's group (§5, EMNLP 2026).

---

## 11. Contact-path ranking (professional fit only; no identity angle)

1. **Email the DiffuCoder correspondence line (paper-published): sansa933@connect.hku.hk (Gong), yizhe_zhang@apple.com (Y. Zhang), lpk@cs.hku.hk (Kong)** — source: ICLR 2026 camera-ready p.1 (https://proceedings.iclr.cc/paper_files/paper/2026/file/1a5b00e59818e4be1c89855a8b921903-Paper-Conference.pdf). Gong + Yizhe Zhang both have personal published addresses as backup (hisansas@gmail.com, yizhezhang10@gmail.com — their sites). Yizhe Zhang's site explicitly invites text-diffusion + code-agent email. Best single team for findings F1+F2+F4 (AR-ness, rollout RL, verifiers).
2. **Email the Dream-Coder trio (HKU): linzheng@connect.hku.hk (published, CV PDF); Zhihui Xie and Jiacheng Ye via X (@_zhihuixie) / site contact** — their model is the Qwen2.5-Coder-adapted diffusion code model with a published padding-penalty fix; the Chintak architecture parallel is exact. Best team for F1+F3.
3. **Email the SpecRef team: aditi.gu@research.iiit.ac.in + mishraneel99@gmail.com (CC kushagra.trivedi@students.iiit.ac.in, pawan.kumar@iiit.ac.in)** — all four addresses published in the paper (https://arxiv.org/pdf/2606.27474). They publish evaluation-honesty findings at workshop scale and have publicly invited diffusion-LLM discussion. Best team for F1+F2 as *independent confirmation* — frame as "we hit the same wall in a different non-AR system; want to compare notes?"
4. **Email Chenghao Fan: facicofan@gmail.com** (published in the Stable-DiffCoder README) — controlled diffusion-vs-AR retraining study; best for F3+F4. Backup: GitHub issue on ByteDance-Seed/Stable-DiffCoder.
5. **Email Jia Li: jia_li@mail.tsinghua.edu.cn** (published in paper + homepage) — the empirical-study corresponding author; best for a "new factor your study should measure" angle on F1. Co-author emails (Chengze Li, Yitong Zhang, Liyi Cai, Ge Li) are in the same PDF for CCs.
6. **Email Shen Nie: nieshen@ruc.edu.cn** (published on his site) — LLaDA first author; best for the eval-inflation angle on the most-cited 8B dLLM. Escalation within the same team: Chongxuan Li (chongxuanli@ruc.edu.cn, obfuscated on his homepage) and Yankai Lin (yankailin@ruc.edu.cn, obfuscated on his homepage).
7. **Public-channel complements:** alphaXiv threads (DiffuCoder https://www.alphaxiv.org/abs/2506.20639, DiffusionGemma https://www.alphaxiv.org/abs/2608.00146), GitHub issues on apple-aiml-research/ml-diffucoder, DreamLM/Dream-Coder, ByteDance-Seed/Stable-DiffCoder, ML-GSAI/LLaDA, misterpawan/specref-eval (all actively maintained), and X mentions (Gong, Zhang, Xie, Gu, Jaitly, H. Zheng, R. Zhang are all on X).
8. **Long-shot escalations only:** Mercury founders (§8) and DeepMind DiffusionGemma team (§7) — published emails exist for the Inception trio but expect corporate triage; the DeepMind team has no personal emails at all.

**Email-send order for Dec 3–4 (suggested):** DiffuCoder line → Dream-Coder trio → SpecRef team → Chenghao Fan → Jia Li → Shen Nie. All six waves are numbers-first; no identity framing anywhere.

---

## 12. Indian-flag tags — status (communication-style tags ONLY, per standing doctrine)

| Person | Tag | Basis | India-based? |
|---|---|---|---|
| Aditi Gupta | Indian-pattern name; IIIT Hyderabad affiliation (paper) | https://arxiv.org/pdf/2606.27474 | **Yes** (IST) |
| Kushagra Trivedi | Indian-pattern name; IIIT Hyderabad affiliation (paper) | same | **Yes** (IST) |
| Pawan Kumar | Indian-pattern name; IIIT Hyderabad affiliation (paper) | same | **Yes** (IST) |
| Neel Mishra | Indian-pattern name; Microsoft (paper) | same | Likely (unverified) |
| Navdeep Jaitly | Sikh-pattern name — **unverified inference** | LinkedIn profile only | No — US (Mountain View) |
| Aditya Grover | Indian-pattern name — **unverified inference** | UCLA profile only | No — US (Los Angeles) |

Everyone else in this dossier: Chinese nationals (HKU/Renmin/HUST/Tsinghua/PKU/ByteDance/Huawei teams — HK/Beijing/Wuhan/Shanghai based), or US/European (Apple, DeepMind, Inception, Microsoft). **Count: 4–5 Indian-tagged (3–4 India-based, all in the SpecRef team), zero of whom may receive any shared-identity framing.** The only permitted use: style expectations (IST working hours for the IIIT-H trio; formal-warm tone) and nothing else.

---

## 13. Verification ledger — every published email + exact source URL

| Email | Person | Published at (exact URL) |
|---|---|---|
| sansa933@connect.hku.hk | Shansan Gong | https://proceedings.iclr.cc/paper_files/paper/2026/file/1a5b00e59818e4be1c89855a8b921903-Paper-Conference.pdf (p.1) |
| hisansas@gmail.com | Shansan Gong | https://summmeer.github.io (mailto link) |
| lpk@cs.hku.hk | Lingpeng Kong | ICLR 2026 PDF (above) + https://www.lawtech.hku.hk/people/lingpeng-kong |
| yizhe_zhang@apple.com | Yizhe Zhang | ICLR 2026 PDF (above) (p.1) |
| yizhezhang10@gmail.com | Yizhe Zhang | https://dreasysnail.github.io (mailto link) |
| nieshen@ruc.edu.cn | Shen Nie | https://nieshenx.github.io |
| chongxuanli@ruc.edu.cn | Chongxuan Li | https://zhenxuan00.github.io (obfuscated: "chongxuanli [at] ruc (dot) edu (dot) cn") |
| yankailin@ruc.edu.cn | Yankai Lin | https://nlp.csai.tsinghua.edu.cn/~lyk (obfuscated: "yankailin [at] ruc.edu.cn") |
| linzheng@connect.hku.hk | Lin Zheng | https://lzhengisme.github.io/data/cv_linzheng_may2026.pdf |
| sumiler@connect.hku.hk | Jiahui Gao | https://sumilergao.github.io/jiahuig.hku (obfuscated: "sumiler(at)connect(dot)hku(dot)hk") |
| ruixiang.zhang@umontreal.ca | Ruixiang Zhang | https://ruixiangz.me |
| facicofan@gmail.com | Chenghao Fan | https://github.com/ByteDance-Seed/Stable-DiffCoder (README contact line) |
| 231220004@smail.nju.edu.cn | Chengze Li | https://arxiv.org/pdf/2509.11252 (p.1, v3) |
| zhangyt26@mails.tsinghua.edu.cn | Yitong Zhang | https://arxiv.org/pdf/2509.11252 (p.1, v3) |
| jia_li@mail.tsinghua.edu.cn | Jia Li | https://arxiv.org/pdf/2509.11252 (p.1) + https://lj2lijia.github.io (obfuscated) |
| cailiyi@stu.pku.edu.cn | Liyi Cai | https://arxiv.org/pdf/2509.11252 (p.1) |
| lige@pku.edu.cn | Ge Li | https://arxiv.org/pdf/2509.11252 (p.1) |
| aditi.gu@research.iiit.ac.in | Aditi Gupta | https://arxiv.org/pdf/2606.27474 + https://aclanthology.org/2026.gem-main.33.pdf |
| mishraneel99@gmail.com | Neel Mishra | https://arxiv.org/pdf/2606.27474 + https://aclanthology.org/2026.gem-main.33.pdf |
| kushagra.trivedi@students.iiit.ac.in | Kushagra Trivedi | https://arxiv.org/pdf/2606.27474 + https://aclanthology.org/2026.gem-main.33.pdf |
| pawan.kumar@iiit.ac.in | Pawan Kumar | https://arxiv.org/pdf/2606.27474 + https://aclanthology.org/2026.gem-main.33.pdf |
| ermon@cs.stanford.edu | Stefano Ermon | https://cs.stanford.edu/~ermon (+ CV PDF) |
| adityag@cs.ucla.edu | Aditya Grover | https://samueli.ucla.edu/people/aditya-grover (+ https://aditya-grover.github.io, obfuscated) |
| vk379@cornell.edu | Volodymyr Kuleshov | https://bowers.cornell.edu/people/volodymyr-kuleshov |

**24 published email addresses, each with its exact source URL. No address was guessed, constructed, or taken from an aggregator.** (RocketReach/ZoomInfo-style scraped contacts were seen during research and deliberately excluded.)

---

## Source index (primary URLs)

- DiffuCoder: https://arxiv.org/abs/2506.20639 · https://arxiv.org/html/2506.20639v2 · ICLR 2026 PDF: https://proceedings.iclr.cc/paper_files/paper/2026/file/1a5b00e59818e4be1c89855a8b921903-Paper-Conference.pdf · OpenReview: https://openreview.net/pdf/2d4e45d6796a96524496349f4b1bc6d558746226.pdf · repo: https://github.com/apple-aiml-research/ml-diffucoder · Apple ML post: https://machinelearning.apple.com/research/diffucoder
- LLaDA: https://arxiv.org/abs/2502.09992 · https://arxiv.org/html/2502.09992v3 · project: https://ml-gsai.github.io/LLaDA-demo · repo: https://github.com/ML-GSAI/LLaDA · LLaDA 1.5: https://ml-gsai.github.io/LLaDA-1.5-Demo · arXiv:2505.19223
- Dream family: Dream 7B https://arxiv.org/abs/2508.15487 (PDF https://arxiv.org/pdf/2508.15487) · https://hkunlp.github.io/blog/2025/dream · Dream-Coder https://arxiv.org/abs/2509.01142 · https://hkunlp.github.io/blog/2025/dream-coder · https://github.com/DreamLM/Dream-Coder · DreamOn https://arxiv.org/abs/2602.01326 · https://hkunlp.github.io/blog/2025/dreamon
- Stable-DiffCoder: https://arxiv.org/abs/2601.15892 · https://arxiv.org/pdf/2601.15892 · https://github.com/ByteDance-Seed/Stable-DiffCoder · https://research.doubao.com/en/public_papers/stable-diffcoder-pushing-the-frontier-of-code-diffusion-large-language-model
- Seed Diffusion: https://arxiv.org/abs/2508.02193 · https://arxiv.org/html/2508.02193v1 · https://seed.bytedance.com/en/blog/seed-research-seed-diffusion-preview-released-a-diffusion-language-model-delivering-breakthrough-2-146-tokens-s-inference-speed · https://huggingface.co/papers/2508.02193
- Empirical study: https://arxiv.org/abs/2509.11252 · https://arxiv.org/pdf/2509.11252 · Jia Li homepage https://lj2lijia.github.io · Tsinghua faculty page https://collegeai.tsinghua.edu.cn/en/People/Full_time_PI/Jia_Li.htm
- SpecRef: https://arxiv.org/abs/2606.27474 · https://arxiv.org/pdf/2606.27474 · https://aclanthology.org/2026.gem-main.33.pdf · https://github.com/misterpawan/specref-eval · Neel Mishra LinkedIn post: https://www.linkedin.com/posts/neel-mishra-817846167_happy-to-share-that-our-paper-speculative-activity-7456093121010122752-KrYK
- Gemini Diffusion / DiffusionGemma: https://blog.google/innovation-and-ai/models-and-research/google-deepmind/gemini-diffusion · https://arxiv.org/abs/2608.00146 · https://gemma.ai/models/diffusiongemma/model-card · https://huggingface.co/papers/2608.00146 · job posting (team location): https://www.hiredinai.com/ai-research-scientist-jobs/research-scientist-gemini-diffusion-at-google-deepmind-cb3874b7
- Mercury / Inception: https://inceptionlabs.ai · https://aiwiki.ai/wiki/mercury_inception · Ermon https://cs.stanford.edu/~ermon · Grover https://samueli.ucla.edu/people/aditya-grover + https://aditya-grover.github.io · Kuleshov https://bowers.cornell.edu/people/volodymyr-kuleshov
- AR-Diffusion dead-end sources: https://arxiv.org/abs/2305.09515 (text, 2023) · https://arxiv.org/abs/2503.07418 (video, CVPR 2025) · D2F https://arxiv.org/abs/2508.09192 + https://github.com/SJTU-DENG-Lab/Discrete-Diffusion-Forcing · arXiv 2508.09148 = Motif 2.6B (https://arxiv.org/pdf/2508.09148)
- Personal sites: https://summmeer.github.io · https://dreasysnail.github.io · https://nieshenx.github.io · https://zhenxuan00.github.io · https://jiacheng-ye.github.io · https://zhxie.site · https://lzhengisme.github.io (+ CV PDF) · https://sumilergao.github.io/jiahuig.hku · https://ruixiangz.me · https://ikekonglp.github.io · https://nlp.csai.tsinghua.edu.cn/~lyk · https://lj2lijia.github.io

*(Dossier generated 2026-12-02 from public sources only. Research only — no one has been contacted. Nationality appears solely as communication-style channel tags per the owner's standing doctrine; openers must lead with work and measured numbers.)*
