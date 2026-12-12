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

## The second reading, 12 Dec 23:28 IST (the probe on the card: the owner said "probe 15 mins or more")

Eight short runs at the paper's model size, each training the same 96 pages, the pace read from every step
after the first. The rows and the logs are in `runs/printer_probe/`. Two runs of one setting differ by about
four percent (the smoke 1.0866, its twin in the probe 1.0488), so a gain under that is no gain.

| setting | pages a second | card memory at its highest | the paper's smallest teaching |
|---|---|---|---|
| 8 a batch, compile off | 1.0488 | 6,880 MiB | 113.0 days |
| 8 a batch, compile ON | 1.2187 | 6,862 MiB | 97.2 days |
| 12 a batch, compile off | 1.0637 | 8,854 MiB | 111.5 days |
| 12 a batch, compile on | about 1.10, falling from 1.146 to 1.097 | 8,850 MiB | 107.8 days |
| 16 a batch | one step at 1.086, then out of memory | 10,068 MiB | none |
| 32 a batch | out of memory at once | none | none |
| 8 a batch, 32 an update | 1.0625 | 6,896 MiB | 111.5 days |

1. THE COMPILE is the one cheap gain: 16 percent, at no memory. With the same seed and the same pages its
   loss agrees with the uncompiled run to about a part in a thousand at every step.
2. THE BATCH is not a lever. Twelve fits and gains about one percent. Sixteen dies on memory at its second
   step, and its one step gained three and a half. Thirty-two dies at once. The card is computing, not
   waiting.
3. THE UPDATE SIZE is not a lever for training. Thirty-two pages an update train at the same pace as eight.
   It only decides how often a run stops to examine and to save.
4. A batch of twelve WITH the compile is slower than eight, and falls as it runs: nine gigabytes in play
   beside the compile's own buffers. Eight a batch and the compile on is the setting.
5. THE CEILING, MEASURED. The card's fastest matrix product on this machine: 24.8 trillion operations a
   second at 8,192 square, and 22.8 at the printer's own sizes. COUNTED, not measured: a page costs the
   generator 13.13 trillion (10.95 in matrix products, 2.18 in attention) with all 48 levels and backward.
   So this model, with every level, can never pass 1.74 to 1.89 pages a second on this card, and that only
   if nothing else ran and every call hit its fastest. The compiled run stands at 1.2187.
   ANSWER TO THE KERNELS QUESTION: no kernel multiplies this pace. The whole distance left is under a
   half, and no kernel takes all of it. One or two tenths, as the first reading said.
6. THE LEVER THAT IS NOT A KERNEL. Levels 33 to 48 hold 76.2 percent of a page's positions, 76.2 percent of
   the matrix products and 85.2 percent of the attention, and they are no part of the sketch. A printer
   asked for levels 1 to 32 only would cost, by the same count, 34 to 53 percent of a page (the share of
   the frozen encoder's frame in a step is NOT measured), so about 2.3 to 3.6 pages a second: AN ESTIMATE.
   That is not the paper's recipe. It is a choice, and it is the owner's.
7. What a day buys, at the best measured setting: 105,296 pages. Two days 210,591; three days 315,887.
   The paper's smallest teaching is 97.2 days; 500,000 pages are 4.75 days.
