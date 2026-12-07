# 06a. FAILURE_LOG.md, first-hand, slice 1 (L1-260)

Purpose (L3-8): porting the NCM tokenizer (arXiv 2610.14162) to code editing at about 1/50 of the paper's
compute; the failure modes are findings. Entry format: belief -> action -> measurement -> root cause -> fix -> lesson.
Rule for the architecture page: nothing proposed may repeat an entry below.

- F1 (L12-23) news codebook on code: 1.5% window-exact round trip; `def`->`author`, `bool`->`Last`, `False`->`05`.
  VQ codebooks are domain-locked: mechanism transfers, vocabulary does not. Fresh codec per domain.
- F2 (L25-37) parse_hunks dropped hunks at file boundaries: every episode had incomplete hunk lists. The
  harness must self-test against its own oracle.
- F3 (L39-49) the 0.0/50 chain: stale editable install, single-hunk splice made the task impossible, canvas not
  load-bearing. Canvas-holdout protocol; valid control 8% (4/50). "A 0.0 result is a bug until proven otherwise."
- F4 (L51-61) fake capacity arm: both arms were the same model (60.63M): n_layers was the head count. Verify the
  experimental unit differs; param-count asserts.
- F5 (L63-74) the 144M explosion: VQ loss -> 1e10 at about 2.6k steps, token-exact 68.6 -> 0. Cause: LR 16x too
  hot for batch 64 (paper 5e-4 at batch 4,096; sqrt-scaled to 64 = 6e-5; we ran 1e-3) plus noisy EMA codebook
  statistics at small batch. Bigger batch is stabilising, not destabilising.
- F6 (L76-84) numbers stated from memory are numbers invented.
- F7 (L86-92) a metric without its n is a mood, not a measurement.
- F8 (L94-100) curve fits as false confidence: three fits agreed from the same 12 noisy points. "Extrapolation
  tells you where; only diagnostics tell you why."
- F9 (L102-112) trainer edits landed with syntax checks only -> launch law: no job over 30 minutes without green
  tests and a tiny-config smoke.
- F10 (L114-124) accumulation is not a codebook fix: the EMA codebook update happens in the forward pass per
  micro-batch. Per-micro-batch decay 0.999375 (16 micro-updates = one 0.99 update). Know which update path each
  mechanism lives on.
- F11 (L126-136) the gate was miscalibrated: the paper's own tokenizers read 99.79 / 99.86 / 98.79 percent at
  token level (XSum, LM1B, WMT14), about 90 to 93.5 percent at window level.
- F12 (L140-157) window size inherited: 53,128 functions, 141 gold edit middles: function median 157 tokens
  (p90 621); gold edit median 153 tokens (p90 401). At 48 tokens 6.4% of edits fit one window (median edit
  needs 3.19 windows); at 128 tokens 38.3% one window, 82.3% two. Owner ruling 2026-11-27: stay at 48 for that
  campaign; window scale-up is a later stage.
- D1 (L163-168) small-batch codebook collapse: the paper's 60.63M recipe at 1/64 batch gives 9 to 39% codebook
  utilisation against the paper's 62 to 90%: 60 to 85% of each level dead.
- D2 (L170-174) the error mass is the rare-token tail: 90% of token mismatches are tokens of corpus frequency
  below 1e-4. "Errors are an identity problem, not a structure problem."
- D3 (L176-178) domain shift is reversed: our 9-repo dialect reconstructs better (71.6%) than random Stack
  windows (61.2%).
- D4 (L180-182) contamination present but tiny: 9/500 eval windows are literal corpus rows.
- D5 (L184-185) 5.5% exact duplicate rows in the Stack sample (2.28M of 41.67M windows).
- D6 (L187-199) corrected batch statistics: window-exact 71.6 -> 90.55 (+19 points in 7.7 h), token-exact 99.75%;
  codebook utilisation stack mean 28.9 -> 50.7%. Chain: batch statistics -> codebook health -> rare-token
  coverage -> window fidelity.
- F14 (L201-210) successive legs overwrote the shared results file: archive per leg at completion.
- F15 (L212-221) GPU preflight threshold below the machine's idle baseline (~1,526 MiB): a guard must be
  measured against the idle floor.
- D7 (L223-230) the corrected recipe's ceiling on 48 tokens: 0.9055; 9,000 more updates bought nothing. Same-
  recipe continuation is exhausted; gains need mechanism levers.
- D8 (L232-242) retention: 53.2% of gold edits round-trip perfectly (75/141); per-episode token-exact mean
  99.59%; worst tail: single-window edits decoding to 0% on rare-token identifiers (D2).
- F16 (L244-258) retention reassembly tail bug (backed-up final window emitted its first tokens); fixed; D8 was
  a lower bound.
