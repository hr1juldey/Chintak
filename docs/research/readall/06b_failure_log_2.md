# 06b. FAILURE_LOG.md, first-hand, slice 2 (L261-530)

- D9 (L260-289) full retention, option B: raw keep-arm 44.6% (37/83) was a mis-specified denominator (38 stale
  F2P node ids, 8 harness crashes). Gold-verified subset: strict 34/40 = 85%, keep 37/37 = 100%; the 6 strict
  failures are the rare-token tail. Writer-FIM control on the same subset 16% (4/25). Owner ruling B-then-A:
  PASS -> freeze the codec, build the nib SFT harness.
- Maintenance law (L292-293): every failure gets an F-entry at fix time; every diagnostic a D-entry at
  measurement time; no entry without a commit.
- F17 (L295-325) SFT trained a copier: gold fed unshifted as the AR input. decode_exact 0.766 was copy fidelity,
  top5 0.9996 meant the answer was in the input. Teacher-forced metrics cannot distinguish copy from generation:
  any AR trainer is validated by a FREE-DECODE path before its teacher-forced numbers mean anything.
- F19 (L329-372) task-blind trainer: task latents loaded, never assigned to the dataset (5.2 GPU-hours).
  decode_exact 0.0000 with train accuracy 96% is a missing input, not a small model. Arithmetic: per-code
  accuracy 0.4 over 40+ codes is 0.4^40 = 1e-16, so exact is pinned to zero until per-code is about 0.93.
  "Loaded is not delivered": assert every tensor at the point of use; falsifier and trainer share one data path;
  a preflight walks every model input before a long run.
- F20 (L376-408) impossible ruler: decode_exact demanded all 800 codes: p^800 (p = 0.99 -> 0.03%; p = 0.999 ->
  45%). A metric that needs N independent successes is p^N: compute the floor before trusting zeros; pair every
  exact metric with its per-position accuracy.
- F21 (L412-457) unbounded mining: 454 GB of clones for 163 MB of episodes (2,700:1); disk at 95%; pl001 died on
  an MLflow flush. Storage guard: disk floor 100 GB checked before every clone; partial clones; transient by
  construction (delete in finally); per-repo cap 1.5 GB; starve gate (mine only while the bank is under 2x
  trained). The bank held 17,309 episodes, 0 trained.
- F22 (L459-497) the freebie mask: filler trained to 99.1% while real content ran 37.4%; 39/64 validation
  episodes about 49% filler; every absolute score before 2026-12-01 was inflated. A loss mask is part of the
  instrument. Exposed only by decoding the text and looking at it.
- F23 (L499-518) the nib head lost to the nearest random direction: an unnormalised tied distance over 151,936
  embeddings; state norm 45 at the tool position and 127 one position later; random CJK tokens won at 17.55
  nats against END at 17.27. Fix: cosine form, both sides L2-normalised, learnable temperature from 0.05.
  "A tied head over a frozen table inherits the table's geometry, not the trunk's alignment."
- F24 (L520-530) embedding hub: END was 0.94 along the mean direction; the Qwen table is anisotropic (norm of
  the mean of the normalised rows 0.415); hub tokens ('.py', '0', '/') dilute the gradient. (Continues in
  slice 3.)
