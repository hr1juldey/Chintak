# 07b. CODEBOOK_V2.md (206 ln, 2026-12-04) and TRAINING_PIPELINE_V2.md (102 ln)

Read first-hand. Line refs = the document's own lines. [M] measured on the RTX 3060 unless stated; [D] owner decision.

## CODEBOOK_V2.md: the design gate of the live codebook
- L6-16 [D 20:25] Ruler: accuracy is judged on the END STATE of a fix. A 1,024-token window where most code was
  right and something corrupted: after the system worked on it, the window is 100% right or it is not. A window
  that was right and got changed is a corruption and counts as a failure. Targets: 80-90% of windows minimum,
  92-95% target, 99% ideal. The codebook alone cannot fix: its half is "keep without corrupting" (encode a
  correct window, decode, identical), reported hourly as the share of held-out windows 100% identical. The
  "fix" half is measured later, with the writer, on broken-to-fixed pairs judged by tests.
- L18-24 Shape: block 1,024 tokens (GPT-2 at first; 50,304 word list) covering 93.9% of non-test Python
  functions. Schedule D [D]: 32 levels growing about 1.25x: 1, 1, 2, 2, 2, 3, 4, 5, 6, 7, 9, 12, 15, 18, 23, 29,
  36, 45, 56, 70, 88, 109, 137, 171, 214, 268, 335, 419, 524, 655, 819, 1,024 codes = 5,109 codes a block;
  4,096 codes a level; reference VQ-VAE, 384 wide, 1 decoder block, 111M parameters.
- L28-32 Data: The Stack permissive subsets, Python, Rust, C; windows cut inside one file, never across files;
  held-out files make the evaluation set; one tokenizer process gives 5.5M tokens/s, the GPU takes 28k.
- L36-40 Training: bf16 math with fp32 master weights and fp32 codebooks (2.2x, parity over 150 steps);
  micro-batch 32 with a chunked loss accumulated to 256 blocks a update (v1 used 64 windows and flattened
  early: batch statistics matter); 27,786 tokens/s = 10 hours per billion tokens.
- L44-46 Measurement: hourly, on a fixed held-out set: windows 100% identical, tokens identical, tokens
  changed that should have stayed. Stops by itself at the ideal target, or after 12 h without improvement.
- L60-75 Architecture, exact: token embedding 50,304 x 384 (19,316,736); position embedding 1,024 x 384
  (393,216); encoder transformer layers NONE (lookup, dropout 0.1, GroupNorm(8, no scale), dropout 0.25);
  code vectors 32 levels x 4,096 x 384 updated by EMA decay 0.99, not gradients (50,331,648); Phi convs one
  Conv1d(384, 384, kernel 3) a level, blended half and half (14,168,064); level-0 down and up: a cascade of 5
  strided convs each, stride 4, 1,024 positions down to 1 (5,902,080); decoder ONE transformer block, width
  384, 6 heads, QK-norm, inner width 1,536, no positions (1,774,592); output layer 384 -> 50,304 logits a
  position (19,316,736). Total 111,203,456; gradient-trained 60,871,808 (54.7%). v1 for comparison: 60.6M,
  9 levels, 48 tokens.
- L76-85 How a window is compressed: the encoder gives 1,024 vectors of 384 numbers. Each level pools what is
  still unexplained to its resolution, picks the nearest of its 4,096 code vectors at every pooled position,
  spreads the result back to 1,024 positions, smooths it with its own conv, adds it to the running
  reconstruction and subtracts it from the remainder. The decoder turns the summed vectors into token logits
  through one transformer block. During training, with probability 0.5, the decoder is given only the first
  few levels, so every prefix learns to decode on its own (nested dropout). The last five passes add 84, 105,
  131, 164 and 205 codes.
- L87-98 Cost [M]: 65.4 GFLOP forward a block: code search 16.1, decoder block 5.2, output layer 39.6, Phi
  convs 4.5. One training step 8 blocks = 1.57 TFLOP: 0.295 s bf16 = 5.3 TFLOP/s reached (the card does 21.2
  on one big multiply: one quarter used). Speed 27,786 tokens/s bf16; 20,516 TF32; 12,720 fp32. Memory and
  power 7.85 GB and 133 W bf16; 8.89 GB and 166 W fp32, of 12 GB and 170 W. Throughput 100M tokens an hour,
  2.4 billion a day; the paper's 61.7 billion budget is 26 days. Data 1.4 GB of parquet a day; a 10 GB local
  buffer is a week. Checkpoint 648 MB weights + EMA state; 1,135 MB with optimizer moments.
  "Write side, later: the writer decides 5,109 codes per block in 32 passes."
- L100-111 Readout depth [D 22:45, ten layers]: 1 layer width 384: 111,203,456 params, 26,403 tokens/s,
  7.85 GB, 5.42B tokens in 57 h; 10 layers width 384: 127,174,784 params, 19,338 tokens/s, 9.64 GB, 3.97B
  tokens in 57 h; 10 layers width 768: about 291M, does not fit 12 GB at batch 4 with the plain loss (over
  11.6 GB). Gradient-trained of the 10-layer 384 variant: 76,843,136.
- L120-149 Tokenizer [D ~22:55, the body's, not GPT-2's]: Qwen2.5-Coder: 151,665 tokens, model vocabulary
  151,936. On 4,000 real Python files: characters per token 2.17 (GPT-2) vs 3.919 (Qwen); lines of code in a
  1,024-token window 60 vs 108.4; characters 2,222 vs 4,014; tokens for the same code 1 vs 0.554; functions
  that fit one window 93.9% vs about 97.7% (estimated). Cost, 10-layer readout, bf16, batch 8, chunked CE:
  GPT-2 vocabulary 127,174,784 params, 19,338 tokens/s, 9.64 GB; Qwen vocabulary 205,228,160 params, 10,796
  tokens/s, 7.36 GB; characters of code per second 41,963 vs 42,301 (the switch is free in code coverage per
  second and buys one tokenizer for body, codebook and writer). Plain unchunked loss: Qwen fits only at batch
  2 (8,402 tokens/s); Liger fused loss slower (6,217 tokens/s).
- L151-167 Mixture, batch, readout source [D 23:20 on the owner's "you decide"]: tokenizer check on 3,000
  files a language (chars per token GPT-2 vs Qwen): Python 2.18 vs 4.089, Rust 2.068 vs 3.695, C 2.195 vs
  3.226; lines per 1,024-token window 60.0/112.5, 63.5/113.4, 68.8/101.1; Qwen tokens relative to GPT-2 0.533,
  0.56, 0.68. Mixture by tokens Python 50, C 35, Rust 15 (natural shares 52, 42, 6). Micro-batch 8 blocks
  (10,796 tokens/s at 7.36 GB; 12 blocks 10,551 at 8.55 GB). Gradient accumulation 32: 256 blocks, 262,144
  tokens a update (v1 3,072; the paper 4.2 million), an update every 24 s. Readout layers 10. Corpus about 51
  billion Qwen tokens; 37 days at 0.93 billion a day sees two thirds once.
- L169-175 Readout source: a raw new decoder, random start. The body's own decoder (Qwen2.5-Coder-1.5B: width
  1,536, 28 layers, RMSNorm, rotary, SwiGLU, 46.8M parameters a layer, the same 151,936 vocabulary) cannot be
  the readout: widened to 1,536 the codebook passes one billion parameters; behind 384-wide adapters about 9x
  slower if trained and about 3x slower frozen; it would tie the codebook to one body. "The body's decoder
  stays where it is strong: as the body, and as the borrowed weights for the writer."
- L177-194 Other tokenizers, chars per token (Python / Rust / C, mean): Qwen2.5-Coder 4.089/3.695/3.226 (3.670);
  Llama 3 4.168/3.848/3.381 (3.799); Phi 4 (3.796); StarCoder2 (3.219); SantaCoder (3.194); Gemma 2 (3.088);
  DeepSeek-Coder-V2-Lite (2.978); Mistral-Small (2.832). Qwen's is the best of the code specialists. It stays.
- L202-206 Still open then: "GPU exclusivity until Monday: waiting on the owner's collaborator (a 7900 XTX
  branch; that card has no CUDA, so nothing in this pipeline may depend on CUDA-only kernels). Inference speed
  of the body and writer: not measured."

## TRAINING_PIPELINE_V2.md
- L3-7 [D 2026-12-04 23:25, 23:45] orders: design the whole pipeline, visible in MLflow, continue until a power
  cut or a manual stop, easy resume; the 20 GB buffer never used except on a network issue, replenished and
  replaced. "Fix everything, test everything, smoke test the whole thing, then fire it with MLflow running
  and let the codebook train until stopped."
- L20-48 Data road: stream first, three languages at once, one producer thread a language
  (bigcode/the-stack-dedup, revision 17cad72c886a), tokenized with Qwen2.5-Coder, 1,024-token blocks that
  never cross a file; buffers of 8,192 blocks; mixture decided block by block; reserve 20 GB read only when
  fewer than 8,192 blocks are buffered AND no download succeeded for 20 minutes, then replaced file for file;
  held-out ruler: one file in 256 by content hash never trains, 256 windows a language, frozen; nothing
  skipped, nothing repeated on resume.
- L50-55 One block: in-file windows of 1,024 tokens; packed blocks (short files and tails joined with
  end-of-text) at most one in three; files under 40 characters, over 400,000, or with control characters dropped.
- L57-66 Training as fired: 205,228,160 parameters; 32 levels x 4,096 codes; Qwen2.5-Coder vocabulary; readout
  10 layers width 384 random init; micro-batch 8, 32 micro-batches a update (262,144 tokens, 24 s); bf16 over
  fp32 weights; AdamW 3e-4 after 500 updates of linear warm-up then 1/sqrt(update); weight decay 0.1 on
  matrices only; clip 1.0. Smoke 23:52 [M]: 10,615 tokens/s, 7.9 GB, first loss 12.13; 0.92B tokens a day.
- L68-83 What keeps it alive: no end (--steps 0); restarts from its last checkpoint (6 quick failures, then
  exit); nurse cron every 5 minutes; boot guard @reboot; checkpoint once an hour [D 2026-12-05; it was every
  10 minutes, 326 GB of writes a day], also at every measurement, on stop and on SIGTERM; two alternating
  slots; user service with a 40 GB limit; streaming only, the feeder waits under 20 GB free; loss guard
  (non-finite skips the update; loss above 3x its best for 3 updates halves the learning rate); the launcher
  refuses to start while another program holds more than 2.5 GB of the card.
- L85-94 MLflow :5020 (experiment chintak.codec-v2, one run for the whole training); live page :8768.
- L96-102 Proven before launch: 5 CPU tests; GPU smoke 400 steps; kill -9 during the smoke, relaunch: resumed
  at the last checkpoint, same MLflow run, lost 60 s.
