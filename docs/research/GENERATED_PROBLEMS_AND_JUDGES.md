# Generated problems with a judge: what exists for training a code writer

2026-12-05. Owner's request: "find what is there in this shape", meaning fresh generated coding
problems with an execution judge, for training. Research only: nothing downloaded, no licence
file opened. [paper] = read today in the abstract or the repository page.

## What was found

| Name | What it is | Size | How correctness is checked |
|---|---|---|---|
| X-Coder, arXiv 2601.06953 | synthetic tasks, solutions and tests only; SFT then RL | not stated in the abstract | dual verification of solutions and of test outputs |
| rStar-Coder, arXiv 2505.21297 | new competitive problems synthesised from curated ones with oracle solutions | 418K problems, 580K verified long-reasoning solutions | three-step input synthesis, mutual verification of outputs |
| KodCode, arXiv 2503.02951, ACL 2025 | function-level questions, algorithmic to package-specific | KodCode-V1 listed at 384K questions | solution run against its own unit tests |
| TACO, arXiv 2312.14852 | real competition problems, not generated | 25,443 train, 1,000 test, 1.54M verified Python solutions | about 52 tests per training problem; topics and difficulty labels |
| BigO(Bench), arXiv 2503.15242, Meta | a tool that infers time and space complexity of any Python function from profiling | 3,105 problems, 1,190,250 labelled solutions; test sets of 311 and 308 problems | runtime and memory measured over input sizes, no oracle model |
| Absolute Zero, arXiv 2505.03335 | one model proposes tasks and solves them, no external data | not stated in the abstract | a code executor validates the task and the answer |

## Numbers worth keeping

- [paper] X-Coder-14B: 67.5 percent avg@8 on LiveCodeBench v5, 63.4 on v6, more than 40 points over
  its base model, trained on synthesised artifacts only.
- [paper] rStar-Coder trained Qwen models from 1.5B to 14B. Our body is a 1.5B Qwen.
- [paper] BigO(Bench): models are worse at generating code that meets a complexity target than at
  predicting the complexity of given code. The reward was never given for that at training time.

## What it means for us

1. Every one of them judges the way we do: run the code, read the tests. No learned judge.
2. Fresh generation is routine practice in three of them. "Generate, do not reuse the famous
   hundred" is how the field already works.
3. Tests are the weak point everywhere. Two of them built extra verification only for tests,
   because generated tests are noisy.
4. Complexity judging exists as a tool and not yet as a training reward. That is an open slot.
5. None of them is an NCM. The training side is public and solved. The concept side is ours.

## Where each would sit in our ladder

- KodCode-style short functions: the first writer stage, one page, a clear yes or no.
- rStar-Coder or X-Coder style: the harder stage, long reasoning, several pages.
- BigO(Bench): an optional second judge, "runs and is not slow".
- Absolute Zero: later, when rollouts are cheap enough.

## Not checked today

- Licences, download sizes, file formats.
- Overlap of these problem texts with our The Stack pages.
- The 1.5B rows of the rStar-Coder tables, which sit in the paper body.
- How much of each dataset is Python.
