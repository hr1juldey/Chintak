# Custom kernels for the training of the codes: what is saved, and what is still to measure

12 December 2026. THE QUESTION IS OPEN. Nothing here says a custom kernel helps. It says what is on
record, what this machine is, and what the smoke must save so the question can be answered by a number.

## The question (the owner, 12 Dec, about 21:10)

"can we or should we or whether we use a custom kernel function that expedites the training of our
codes ... figure out if custom kernels will actually help in training. This does not change the way we
are actually doing the current gym design. It is below that."

## What was already on record

1. `docs/handoff/KOLKATA_CODEBOOK_SPEC.md`, lines 199 to 233 (6 Dec). It was written for Kolkata's
   AMD card, and it says so: "unverified on their card".
   - "Our code touches CUDA in these places and no others (no `torch.compile`, no Triton, no
     flash-attention import, no xformers)."
   - "Stock PyTorch on RDNA3 runs the unfused math path: the whole score matrix is materialised."
   - "AMD's official flash backends ship CDNA-only kernels. An AOTriton path ... got 1.9 times slower."
   - "`torch.compile` and Triton. We use neither. Do not add them on ROCm."
   That advice is for an AMD card. It does not bind this machine, which is NVIDIA.
2. `docs/handoff/WRITER_EXPERIMENT_V2.md`, lines 20 to 22: "No flash-attention (the body loader
   disables PyTorch's flash SDPA kernel)".
3. The register held no line on kernels before this page.

## This machine, measured 12 Dec 21:20 IST by tool

1. NVIDIA GeForce RTX 3060, 12,288 MiB. Driver 595.104.02.
2. torch 2.15.0 with CUDA 13.2. No HIP.
3. The attention backends torch reports: flash ON, memory efficient ON, cuDNN ON, math ON.
4. One attention of 1,024 units, 4 heads of 64, in half precision, with its backward, allocated
   10 MiB at the peak. The unfused way would hold one score matrix of 16 MiB for that shape. So
   the fused kernel is already the one in use on this card.

## The finding: the old writer ran without the fast kernel

`scripts/writer_exp/body.py:46` calls `torch.backends.cuda.enable_flash_sdp(False)` when the big
body is loaded. That switches the fused attention off for the WHOLE process, not only for the body.
So the old writer, and every experiment that loaded the body, ran their attention the unfused way on
a card that has the fast one. The printer never loads the body: it loads the codebook only. It keeps
the fast kernel. That is a difference it gets for free, and the printer trainer must never call that
loader.

## What is NOT saved, because it does not exist yet

1. A profile of a printer step. There is no printer step on the card yet.
2. A baseline pace for the printer. The only paces on record are the old small trainers': rung 1
   0.487 seconds a step of 8 pages, rung 2 1.684 seconds (their `summary.json`).
3. Any measurement of a custom kernel here. None was ever written or tried.

## What the smoke saves for the kernels (cheap then, impossible later)

1. `runs/<run>/baseline/profile_step.json`: one step under `torch.profiler`, the time a kernel and
   its share, with the commit's hash.
2. `runs/<run>/baseline/loss_one_batch.json`: the loss on one fixed batch, before any kernel. A
   kernel must give it again to single precision.
3. `pages_a_second` of the first window, in the row and in MLflow. It is the number a kernel beats.

## How the question is answered, in this order

1. Read the profile: where the time goes. The tied head's logits (units by 4,096 codes), the
   cross-entropy, attention, the corruption, the Python between kernels.
2. What is already cheap: the codebook and the reader are frozen and cached. A generator of the
   paper's size is mostly plain matrix products, where the vendor's library is near the card's peak.
3. Try in order of cost: `torch.compile` on the step (no kernel to write, and this is an NVIDIA
   card, so the AMD warning does not apply). Then a Triton kernel for the ONE op that profiles
   worst. Then one fused cross-entropy.
4. Each is judged by measured seconds a page against the baseline, and by its loss on the fixed
   batch agreeing to single precision. A kernel that is faster and differs is refused.
5. The honest prior: a tenth to a half is plausible. A many-fold gain is not, unless the profile
   shows the time is not in the matrix products at all. The profile decides.

## The first reading, 12 Dec 23:03 IST (the smoke gave its pace)

1. The pace to beat: 1.0866 pages a second on the card, at the smoke's size (8 pages an update, compile
   off), 85.6M parameters. MEASURED (`runs/printer_smoke/summary.json`), not projected.
2. The profile: one printer step on the card, 8 pages. Plain matrix products take 54 percent of the
   card's time, attention's backward about a tenth, copies about six. No ONE kernel stands out to write
   by hand. MEASURED.
3. What a gain is worth at this pace. The paper's smallest teaching is 109 days. A tenth saves 11 days,
   two tenths save 22, three save 33. So the question is worth more than it looked this morning, and no
   kernel turns 109 days into days. SUMS from the measured pace.
4. The bigger lever is not a kernel. Nothing says the pace at a larger update is the smoke's. At twice
   the pace the smallest teaching is 54 days; at four times, 27; at eight, 14. SUMS, NOT measurements.
   The size of the update and `torch.compile` are to be measured first: neither needs a kernel written.
5. So, in the owner's order (the gym first, the kernels below it): the next thing to measure is the pace
   by size of update, with the compile off and on. A kernel is judged after that, against the best of them.

Where the readings are: `runs/printer_smoke/summary.json` (the pace) and `runs/printer_smoke/baseline/`
(the profile of the complete smoke). The first, crashed smoke's profile is kept in
`~/.hermes/cache/scratch/printer_card_profile_crashed_2203/` (scratch: it does not survive a cleanup).
