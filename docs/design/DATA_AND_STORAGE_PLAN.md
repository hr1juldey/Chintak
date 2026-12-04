# Data and storage plan, for codebook v2 and the runs after it

Written 2026-12-04 20:40 IST at the owner's request: "first build the whole plan. How will you
scale the data? How will you scale the storage? What part should be downloaded there, what part
here?" Measured numbers are marked M, estimates E, unknown U.

## 0. The fact everything else follows (M)

The trainer is the slow part, not the network.

| | Rate |
|---|---|
| Trainer D in 16-bit eats | 100 million tokens per hour = 2.40 billion per day |
| That is, in parquet | 61 MB per hour, 1.4 GB per day (M: 1.68 billion tokens per GB of parquet, 0.466 tokens per character, 3.6x compression) |
| Slowest link measured tonight | 0.3 MB/s (Hugging Face single connection, NAS upload) = 1.1 GB per hour |
| Hugging Face with three files at once | 12.9 MB/s (M, 20:32): 109 GB in 2.4 hours |
| Ratio | even the slowest link delivers 18 times what the trainer can eat |

So: never download everything, never tokenize to disk, never let the trainer talk to the network.

## 1. How much data each goal needs (M: 1.68 billion tokens per GB)

| Goal | Tokens (from measured speed) | Parquet | Download at 12.9 MB/s |
|---|---|---|---|
| Monday checkpoint, 59 hours of D | 5.9 billion | 3.5 GB | 5 minutes |
| One week of D | 16.8 billion | 10 GB | 13 minutes |
| The paper's whole budget, 26 days of D | 61.7 billion | 37 GB | 49 minutes |
| All three languages | 183 billion tokens (non-dedup), 92 billion (dedup) | 109 GB, 55 GB | 2.4 hours, 1.2 hours |

The whole non-deduplicated Stack is 76 days of training for D; the deduplicated one 38 days.

## 2. What is stored where

| Store | Holds | Size | Why there |
|---|---|---|---|
| Hugging Face | the source files | 109 GB or 55 GB | not ours. Can be slow or refuse. Never the trainer's direct source |
| NAS, `/work/chintak/data/stack/` | one permanent copy of every parquet file we have used, plus the manifest | grows with use: 3 GB by Monday, 1.2 GB a day after | downloaded once, shared with the collaborator, survives our power cuts |
| This machine, `data/stack_v2/` | rolling cache of the newest parquet files, cap 40 GB | at most 40 GB | the trainer reads only local files |
| RAM | ring buffer of tokenized blocks, 10 to 30 minutes of training | 0.1 to 0.3 GB | the GPU never waits |
| Nowhere | a tokenized copy of the corpus | would be 880 GB | made on the fly: one core tokenizes 5.5 million tokens per second (M), the trainer needs 28 thousand |
| NAS, `/work/chintak/codebook-v2/` | every best checkpoint, the eval set, receipts | 300 MB per best | the slow link is fine for a few files an hour |
| Hugging Face model repo | every best checkpoint | 300 MB per best | fast restore |
| This machine, `runs/codec_v2/` | two checkpoint slots and the best | under 1 GB | everything else is pruned |

Local disk has 565 GB free (M). The plan never needs more than about 45 GB of it.

## 3. The flow

One feeder process: lists the source, picks the next files in priority order, downloads (Hugging
Face first, NAS second), checks size and sha256 against the manifest, hands the file to two
tokenizer processes, which cut 1,024-token blocks inside single files and push them into the RAM
ring buffer. The trainer pulls blocks from the buffer only. When the cache is over its cap the
feeder deletes the oldest consumed file, never the last 12 hours of data. If the buffer holds less
than two minutes of work, the trainer saves a checkpoint and waits.

## 4. Order and mixture

Python first (47.3 GB, the editing domain), then C (54.1 GB), then Rust (7.3 GB). The deduplicated
Stack is preferred (55 GB for all three, fewer near-duplicates) and needs the owner's one-time
approval on Hugging Face. The non-deduplicated Stack works today. Blocks are taken round-robin
from whatever has arrived, each block carries its language, and the hourly report gives accuracy
per language.

## 5. The evaluation set

Before training starts, 2,000 files are chosen by hash and held out. Their blocks are tokenized
once (about 8 MB) and stored in the repository, on the NAS and on Hugging Face. Every hourly
evaluation uses exactly these blocks, so every checkpoint is judged on the same ruler.

## 6. Reliability

- Hugging Face slow or refusing: the feeder falls back to the NAS copy.
- NAS slow or down: the local cache carries at least 12 hours by rule.
- Power cut: download resumes from partial files, the trainer resumes from the newest checkpoint
  slot, the buffer refills.
- Integrity: a manifest with size and sha256 per file. Every block knows its file and offset.
- Space guards: cache cap 40 GB, stop if free disk drops under 80 GB, checkpoints pruned to two
  slots and the best.

## 7. Who does what, on which machine, and in which memory cage

- Seeding the NAS: best done by the NAS box itself or the collaborator's machine, straight from
  Hugging Face. At 13 MB/s that is 2.4 hours for 109 GB. From this machine at 0.3 MB/s upload it
  would take 4 days, so seeding from here is the wrong direction (U: night-time speed).
- This machine: trains. Uploads only bests, documents and receipts.
- The collaborator's 7900 XTX branch reads the same parquet from the NAS. The data path is plain
  parquet plus the GPT-2 tokenizer, with nothing CUDA-only in it.
- Memory cage (M, 20:35): every background job the agent starts runs in its own systemd scope with
  a hard limit of 4 GB of RAM. The token-count probe was killed at 4.1 GB (exit 137). So the
  trainer, the feeder and the tokenizer workers must be started outside that cage:
  `systemd-run --user --unit <name> -p MemoryMax=40G <launcher>` (tested: the new scope showed
  40 GB), or from cron as the old tmux pages are. The reboot guard runs under cron and is not
  limited. Budget inside the cage anyway: buffer under 0.3 GB, workers under 1 GB each.

## 8. Measured, estimated, unknown

Measured: trainer rate 27,786 tokens/s. Hugging Face 0.3 MB/s on one connection at 20:28 while a
test file from another CDN came at 15.8 MB/s in the same minute, and 12.9 MB/s at 20:32 with three
files at once. NAS upload about 0.3 MB/s. Tokenizer 5.5 million tokens/s per process. One Python
parquet file of 228 MB holds 101,228 files, 0.82 billion characters, about 0.38 billion tokens.

Estimated: the language split of tokens (Python, C and Rust were not sampled separately).

Unknown: Hugging Face speed under a sustained one-hour download. NAS speed in the download
direction. Whether the NAS box can reach Hugging Face fast.

## 9. Decisions for the owner, and what he decided by 22:15

1. Dataset: the deduplicated Stack, 55 GB. Approved by the owner on Hugging Face at about 21:55.
2. Seeding: the NAS box fills itself, run by the owner's collaborator or his agent. Instructions
   are in `/work/chintak/README.txt` on the NAS and in `nas_seed_kolkata.sh`. The owner does not
   want Mumbai to seed; Tailscale is installed and logged in here, but the box is in another
   Tailscale network and has not been shared yet.
3. Local buffer: 10 GB, the owner's order. Mumbai downloads about 10 GB of the Stack, which is a
   week of training data, and nothing more. Everything else stays on the NAS.

## 10. The link as it is tonight (M, 20:40)

This machine has no Tailscale on it. The NAS name resolves to public internet addresses and the
service sits on port 10000, one of the three ports Tailscale Funnel can expose. So the box in
Kolkata is reached through Tailscale's public relays, not Airtel to Airtel. Round trip 125 ms.
Measured upload 0.16 to 0.3 MB/s. That path is fine for documents, checkpoints and the trainer's
61 MB an hour, and useless for moving 100 GB.

| Route | Speed | 100 GB | 55 GB deduplicated |
|---|---|---|---|
| Kolkata box downloads from Hugging Face itself | 12.9 MB/s, measured here on Airtel tonight, assumed same there | 2.2 hours | 1.2 hours |
| Mumbai to Kolkata on tonight's path | 0.16 to 0.3 MB/s, measured | 4 to 7 days | 2 to 4 days |
| Mumbai to Kolkata with Tailscale installed here, direct, 100 Mbps uplink | 12.5 MB/s, line rate | 2.2 hours | 1.2 hours |
| Same, if the uplink is 10 Mbps | 1.25 MB/s | 23 hours | 12 hours |

Seeding: `nas_seed_kolkata.sh` sits next to this file in `/work/chintak/docs/`. Someone on that
machine installs the `hf` command, logs in once with a read-only token, and runs one line. The
data then crosses the internet once, at that machine's own line speed. Seeding from Mumbai is
the fallback and needs Tailscale on this machine first.

Mounting the NAS as a network drive needs three things, none of which the agent can do alone.
First, Tailscale on this machine: one install command, and it needs the owner's password for
sudo. Second, a standard share on the box: Samba or NFS exporting only `work`, which also
enforces the owner's rule at the file system level, about ten minutes with sudo on that box.
Third, the mount here: Files, Other Locations, `smb://cachyos-x8664.tail4d094c.ts.net/work`,
which needs no sudo. Once mounted, scripts write straight to the share. Until then agents use
the server's own HTTP interface, which works today for small files.

Local footprint: 10 GB cache is a week of training data at 1.4 GB a day. With checkpoints and
code the whole local use stays under 12 GB, inside the owner's 100 GB.
