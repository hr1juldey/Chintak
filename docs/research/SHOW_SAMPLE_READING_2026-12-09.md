# What the body writes at step 10,000: the first --show sample (9 December 2026)

Every number is tagged by how it is known:

- MEASURED: read from the run's own files.
- READING: what I make of measured text.
- GUESS: not tested yet.

## 1. How it was made (MEASURED)

1. The run stopped by itself at 11:55:44 on red line RL-2, at step 10,000.
2. At 12:07:37 a judge-only pass ran from a copy of the checkpoint. Its folder is `runs/writer_show`. That is a debugging folder, not a run. The live run was not touched.
3. The pass wrote three pages: Python, C, Rust. Each is a judge page that was never served to the trainer.
4. The pass judged exactly what the real judge found at step 10,000: gain 0.745, level 32 right 49.4, free writing 21.29.
5. The teacher's codes read back as the truth on all three pages: 100 percent.
6. The file: `runs/writer_show/examples/show_step_10000_20261209T121502.txt`. It is not in git (the `runs` folder is ignored).
7. A first attempt failed. It was started in offline mode, and the trainer asks the Hub for its data list even when it only judges. The pass needs the network, like the trainer.

## 2. What the pages show (MEASURED)

1. Tokens right in the hole: body 22.27 percent on the Python page, 27.34 on the C page, 17.97 on the Rust page.
2. Python page. The truth is the body of a residual block: `self.conv1 = SpectralNorm(nn.Conv2d(...`, then `def forward(self, input, condition=None):` and `out = self.activation(out)`. The body writes `out = = self self if self self`, `(self,, x x):` and many lines of `self ... = ...`.
3. C page. The truth is an enum: `CLI_MOD_DESC_HDR_VERSION_ERROR = 8863,` and so on. The body writes lines of `NAME = 88XX,`. Its first number is right (8863). Most of the others are wrong.
4. Rust page. The truth is a list of `use` lines and three `const` lines. The body writes `use ...;`, `::`, `;` and comment words (`TODO`, `prelude`, `benchmark`) in the right places.
5. On the C page, the second name reads `REQUEST_VERSION_AXIS` after level 32 and `enumSTRUCTIONS` at level 40. The truth is `CLI_MOD_DESC_ENT_VERSION_ERROR`.

## 3. My reading (READING)

1. The body has the shape and not the names. The shape: indentation, the line pattern (`self.x = y`, `name = number,`), brackets, topic words. The names are wrong.
2. The shape is there by level 32. In "THE PICTURE DEVELOPING" the text after level 32 already has the skeleton on every page.
3. The fine levels, 33 to 40, do not sharpen it. They swap one wrong name for another.
4. This agrees with the judge table. Levels 28 to 33 carry gain: +0.90 to +3.36 nats at step 10,000. Levels 35 to 40 sit at zero: −0.21 to +0.21.
5. The body's own codes equal the teacher's on 5.49 percent of positions in this pass. That number has been flat near 5.5 since step 1,000.

## 4. What it may mean for the design (GUESS, to be tested)

1. Free writing is flat near 21 percent because the fine levels are sampled, not written. They add noise to a coarse picture that is already half right.
2. A loop with an early stop on confidence might stop near level 32 today. The picture would then be no worse and no better.
3. What is missing is the fine levels conditioned on the body's own coarse codes, not on the teacher's. That is the own-codes gap.

## 5. Reproduce

Only when no trainer is running, ten minutes after it stopped, with the card at or under 50 C:

    cd ~/Documents/code/Chintak && mkdir -p runs/writer_show/ckpt && cp runs/writer_v1/ckpt/state.pt runs/writer_show/ckpt/
    uv run python scripts/writer_exp/writer_train.py --out runs/writer_show --judge-only --show 3 --no-mlflow > runs/writer_show/show.log 2>&1; echo EXIT=$?

The network stays on. Do not set `HF_HUB_OFFLINE`.
