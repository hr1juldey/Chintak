# EMAIL DRAFT — to the HazyResearch NCM team

Status: DRAFT v1 (2026-12-01, prepared while diagnostics finish).
Numbers marked [PENDING] finalize after the Dec 3-4 bench. Send AFTER
the bench, not before - the first email should carry final numbers.

TO (verified 2026-12-02, addresses published in the paper PDF p.1:
"Correspondence to {kumboh, iskhare}@stanford.edu"):
  kumboh@stanford.edu (Hermann Kumbong, co-first author, NCM repo
  maintainer - 20 commits)
  iskhare@stanford.edu (Ishan S. Khare, co-first author, NCM repo
  maintainer)
The two co-first authors are the primary contacts: they built NCM AND
maintain the code. Simran Arora / Chris Ré are escalation-level only
(after ~2 weeks of silence, if ever). Plato's Key (Cheng/Liu/Yau/Ré,
same lab) is cited in the email body but is NOT a recipient.

Contact dossier for every author: NCM_AUTHORS_CONTACT_RESEARCH.md
(this directory). Repo: github.com/HazyResearch/ncm (active; issue #30
is a from-scratch 12 GB GPU replication - strong precedent that our
setup is on-topic for them).

---

Subject: Independent small-scale replication of NCM on repository code
editing - four measured findings you may find useful

Hi,

I'm an independent researcher working alone on a single RTX 3060
(12 GB). For the past months I have been building an NCM-style system
for repository-level Python code editing - a 64M-parameter
non-autoregressive generator that emits codec code indices for real
pull-request edits, conditioned on frozen Qwen2.5-Coder-1.5B trunk
latents, decoded by a VQ codec, graded by deterministic era-pinned
pytest referees (fail-to-pass on real PRs).

Your Next-Concept Modeling paper (arXiv:2610.14162) is the closest
published relative of this architecture, and your conditioning-
corruption ablation (Appendix F.3) directly shaped our next training
run. I am writing because we ran a diagnostic night on our trained
model and produced four measurements that sit in territory your paper
flags as open - and I would value your read on them.

1. Fixed-length target padding silently inflates teacher-forced evals.
   Our targets are padded to a fixed 4-window length; the padding
   region was marked as content by the loss mask. Measured: 39 of 64
   validation episodes average 49% pad positions; the pad region scores
   99.1% accuracy while real content scores 37.4%. The blended headline
   metric read 62.5%. Anyone training NCM-style generators on
   fixed-length padded targets can have half their exam be free points
   without noticing. [verified tonight, reproducible]

2. Free-decode failure decomposes as a cold-start problem, not error
   compounding. On 64 held-out episodes, 58 rollouts first diverge at
   code position 0 and none survive past position 2. Yet a prefix-
   corruption probe shows recovery is nearly free: 4 injected wrong
   codes cost 1.3 points of subsequent accuracy, 64 wrong codes cost
   13.6. Errors do not snowball; the opening is the wall. This argues
   against scheduled-sampling-first interventions and for training the
   start specifically.

3. The opening distribution collapses to habits. Real edits begin
   with 84 distinct first codes across 128 episodes; the model produces
   21, one covering 25% of all episodes. Decoded to text, its solo
   openings are whitespace or generic import blocks.

4. Oracle-latent test: we built latents that trivially contain the
   gold patch (task + gold text through the same frozen writer and
   pooling) and re-ran free decode. [PENDING - 54 of 64 episodes
   measured, zero rescue so far; final number after the run completes
   tonight]. If it holds, the head is failing to read its conditioning
   at the opening even when the answer is present - which makes your
   corruption training (and its rate schedule) the single most
   interesting knob for us.

Everything is reproducible: the repo (dated commits per finding), the
model on Hugging Face (riju279/chintak), and per-finding result JSONs.
Two questions, if you have the time:
(a) In your conditional-generation experiments, did you observe
    start-of-sequence failures of this shape, or is this specific to
    flat single-level heads trained on fixed-length targets?
(b) Would you predict conditioning corruption at a mean rate near
    0.25 (your ablation's moderate regime) to move a cold-start
    deficit, given that our recovery-after-corruption is already
    strong?

No ask beyond your read. If any of this is useful to you, use it - the
chronicle and failure log are public.

[Name]
[Repo URL] / [HF URL]

---

## Pre-send checklist

- [ ] oracle final number replaces [PENDING]
- [ ] bench (Dec 3-4) numbers: pl001 vs leg3, content-scored, McNemar
- [ ] links live and anonymous-browsable (repo + HF)
- [ ] send from the personal address; plain text, no attachments
- [ ] if no reply in ~2 weeks, one polite follow-up, then drop
