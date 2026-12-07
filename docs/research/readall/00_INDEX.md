# 00. READ-EVERYTHING index and page state (Mon 7 Dec 2026, updated 10:25 IST)

Owner's orders: "Read everything"; "You have to read all the research papers"; "Make it coherent: matrix
dimensions have to be coherent, weight transfers and projection transfers have to make sense."

## How the reading went
- Two delegations were sent (d602a5de: 10 readers; 27679df7: 2 readers). Ten of twelve died on HTTP 429
  within a minute. Two delivered: `paper_ncm_plus_ultraterminal_jump_dory.md` and `10_chronicles_1_8_bench.md`.
  Everything else was read first-hand, slice by slice, and pinned here. No re-dispatch into the rate limit.

## Sheets in this directory (first-hand unless marked)
| sheet | source, read whole |
|---|---|
| 01x_flung_firsthand, _2.._5 | docs/research/FLUNG_LANGUAGE_FLOW_STUDY.md (1,457) |
| 02x_ncm_paper_1..4 | cache/papers/2610.14162.txt (the NCM paper, 2,429) |
| 05x, 05y, 05z | END_PRODUCT_PATH (353); NCM_SCALE_AND_LADDER (292); CEILING_AND_LEVERS (108) + CODEBOOK_LEVEL_ANALYSIS (217) |
| 06a, 06b, 06c | docs/research/FAILURE_LOG.md (800) |
| 06d, 06e, 06f, 06g | chronicle 009 (510), 010 (122), 011 (328) |
| 07a, 07b, 07c..07h | NCM_HEAD_PLACEMENT + ARCHITECTURE_SURGERY; CODEBOOK_V2 + TRAINING_PIPELINE_V2; AST_REPRESENTATION; DATA_AND_STORAGE_PLAN + GYM_SKILL_SYSTEM; ARCHITECTURE.html; GYM_DESIGN; HARNESS_CONTROL_PLANE; FEEDER_INTERLEAVE |
| 08a, 08b, 08c, 08d | DIFFUSION_CODE_PEOPLE + CHINTAK_OPEN_QUESTIONS_RESEARCH; FAILURE sheets; PLAIN_WORDS + CHINTAK_RESEARCH_ARTICLE; OPEN_QUESTIONS_FOR_COLLABORATOR + EDIT_ENV_SWE_REBENCH_V2 |
| 09x, 09y | WRITER_EXP_DESIGN (341); KOLKATA_ARCHITECTURE_BRIEF (140) |
| 10 (delegate) | chronicle README + 001 to 008 + docs/bench/2026-12-03-rulings.md (449; the only file in docs/bench) |
| 11x | WRITER_EXPERIMENT_V2 (180); KOLKATA_CODEBOOK_SPEC (262) |
| 12_dimensions.txt | every number of the proposal, computed by a tool |
| 13_the_proposal.md | the design, closed to the shape (the page's source of truth) |
| 14 | MOLT_STUDY (224) |
| 15 | NCM_ATTRIBUTION_PROTOCOL (121); NCM_DEEP_DIVE (201) |
| 16 | lit/ncm_level1_paper, level3, level4 (57 + 57 + 76) |
| 17 | lit/ncm_verified_read (112); lit/ncm_repo_read (142); NCM_OUTSIDE_TESTS_VIDEO (61) |
| 18 | lit/ncm_repo_readme (136); lit/ncm_blog (83); lit/molt_code_read (130) |
| 19 | gates/GATES.md (204); gates/RETENTION_GATE (51); CODEBOOK_THREE_QUESTIONS (137) |
| 20 | DECISION_TREES_PL003 (118); PROMOTION_CONTRACT (106); GENERATED_PROBLEMS_AND_JUDGES (48) |
| 21 | PLAN_APPEND_48 (188); ULTRATERMINAL_STUDY (136); JUMP_RESEARCH (129); DORY_4B_BODY_ASSESSMENT (132); the live ladder from runs/codec_v2/config.json |
| 22 | outreach/NCM_AUTHORS_CONTACT_RESEARCH (234); PEERS_AND_EVAL_PEOPLE (163); no address copied |
| paper_ncm_plus_ultraterminal_jump_dory.md (delegate) | L262-446 read |

## Read this morning without a sheet of their own
- cache/papers/2612.06003v1.txt (FLUNG) lines 155-304 and 1050-1074 first-hand (method, failure case,
  sampler, early stopping); the rest is covered by the study read whole (01x).
- docs/reviews/2026-11-27_external_v2.md (31): "NCM has NO remasking; likelihood is exact (per-level
  product); plain GRPO replaces coupled-GRPO"; the harness self-test trio found three real bugs.
- docs/study/dlm_course/notes/01 (57) and notes/03 (110): the LLaDA recipe (t uniform a sample, Bernoulli(t),
  loss on masked positions scaled by 1/t and by answer length, all-ones attention, remask s/t or low
  confidence, canvas = the edit region, 5 steps the floor).
- The live run at 09:44: step 222,752; 1,824,784,384 tokens; lr 8.04e-05.

## Not read line by line, and why (the owner can overrule)
- docs/study/dlm_course/notes/02 (64) and the 18 raw transcripts (about 270 KB): course material, not
  research papers; notes 01 and 03 carry the laws GATES.md quotes.
- docs/outreach/HAZYRESEARCH_EMAIL_DRAFT (102), DEVTO_SERIES_OUTLINE (56); docs/social/* (devto 001-007,
  STORYBOARD, video_script): drafts of posts, no architecture content.
- docs/research/RECONSTRUCTION_SAMPLES, CURVE_FIT_TO_TUESDAY_NIGHT, HYBRIDAGENT_VS_NCM: written by me this
  weekend; their facts are in the session record.
- cache/papers/2610.18861v1.txt (HybridAgent, 3,430): studied whole on 6 Dec into HYBRIDAGENT_VS_NCM.md.

## Page state
- Target: docs/design/NEXT_ARCHITECTURE.html (being written).
- House style: reuse docs/design/ARCHITECTURE.html (07e) so the two pages sit side by side.
- Design closed in 13_the_proposal.md; costs in 12_dimensions.txt; constraints the page must not
  contradict: 10 (closing section), 19, 20.
- Head default on the page: the TIED code head (recon_proj 384 -> 1,536 at the input, its transpose
  at the code head, a bias and a log-temperature a level, 0.86M); untied 1.45M = first fallback; the
  per-level form (28.51M) is the ablation. New weights 3.23M + LoRA 31.7M.
- PUBLISHED 10:23 IST @22a4080: the page docs/design/NEXT_ARCHITECTURE.html; notes 12 + addendum as
  docs/research/NEXT_ARCHITECTURE_DIMENSIONS.txt; sheet 13 + addendum as
  docs/research/NEXT_ARCHITECTURE_PROPOSAL.md; chronicle 012.
- Skills: impeccable (main, craft-floor, animate) and design-taste-frontend reloaded this morning.
