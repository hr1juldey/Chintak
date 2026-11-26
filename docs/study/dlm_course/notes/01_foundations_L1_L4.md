# DLM course study notes — batch 1: foundations (L1–L4)

Source: Dr. Raj Dandeek (Vijara), "Diffusion Language Models" course, 18 videos +
master talk. Studied in course order. These notes = what I actually learned, not a
transcript.

## L1 — Introduction
Course promise: build a small **diffusion-based language model fully from scratch**
(no library), then compare it head-to-head with an AR model built the same way.
Journey-style: the teacher learned it the hard way and reproduces the learning path.

## L2 — The founding observation
- AR LLMs: predict tokens left→right, one at a time (Karpathy: "most LLMs are
  clones as far as the core modeling approach goes").
- Diffusion LLM: tokens appear **all at once, filling the screen** — exactly like
  image denoising. The GIF that motivates the whole course: left AR, right diffusion.
- Dye-in-liquid demonstration: forward process = slowly stirring dye in (noise);
  reverse = the dye RECOVERS its original configuration. Reversibility exists ONLY
  because noise is added slowly and sequentially. Small noise per step is the whole
  secret — stir fast and the process is irreversible.

## L3 — Generative AI through a probabilistic lens
- Image → pixel grid → flatten → one vector. 128×128 = 16,384-dim **pixel space**.
- A dataset of images = a cloud/manifold in that space; ~99% of the space is
  garbage/noise; real images live in a tiny high-probability region.
- **Generative modeling = fit a predicted distribution as close as possible to the
  true distribution, then sample from it.** ChatGPT image gen = sampling from the
  fitted manifold of "Chinese symbol" images.
- Key move for us: **"the purpose of a diffusion model is to find the underlying
  probability distribution" — nothing in that is image-specific.** Same purpose
  applies to text.

## L4 — How image diffusion actually works
- **Forward diffusion (noising):** take clean data, sequentially add noise per a
  **noising schedule** (e.g. Gaussian), until fully noised.
- **Training:** at arbitrary noising levels t, an ML model (U-Net for images)
  learns to **predict the noise that was added**. Subtract predicted noise → clean
  image. Repeatedly applied → walks any noise into the high-probability region.
- **Reverse diffusion (denoising):** generation happens HERE, not in noising.
- Three defining components: (1) noising process/schedule, (2) noise-prediction
  model, (3) denoising process for generation.
- The researcher's question that founded the field: **why should these three
  characteristics apply only to images? Why not text?**

## How this lands on Chintak (my read, to be refined as the course deepens)
- The "predict the noise, not the data" trick is the same trick the NCM codec
  exploits at the token level: coarse-to-fine levels ≈ noise levels, each level
  refines the previous. NCM = "denoise 200 codes into 48 tokens" in effect.
- The course's slow-stirring law maps to our G4 loop design: refinement steps must
  be DAMPED (small steps), else the reverse process is irreversible — direct
  theoretical support for damped sub-stepping over aggressive jumps.
- The probabilistic-lens framing justifies the gym's reward design: "graduating
  toward the better way" = sampling from a sharper conditional distribution
  p(diff | codebase, rules, tests, execution) as feedback rounds accumulate.

Next: L6–L9 (ARM from scratch: intro, architecture, data/transformer blocks,
attention) — the baseline we must understand before the diffusion replacement.
