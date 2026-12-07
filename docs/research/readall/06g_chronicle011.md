# 06g. chronicle/011-the-end-marker-was-never-alone.md (328 ln, 2026-12-03/04), first-hand

## The head as built that night (L20-31, L318-328)
- Body: the frozen Qwen2.5-Coder-1.5B BASE trunk; reads the harness conversation once per turn; last-layer
  states are cached, so no training step runs the body.
- Head ("nib"): cross-attends to those states and decodes the next action as FOUR LEVELS in the trunk's own
  vocabulary: tool, path, old text, new text, each closed by an END marker. Ladder: nib-S 4 layers (43.3M)
  proves the plumbing; nib-L 16 layers (153.4M) the v1 default; nib-XL 25 layers (238.3M) after.
- Last line of the state of the art then: "Nothing in it is yet better than an ordinary language-model agent,
  and the looped, self-correcting decode the design is named for is NOT BUILT: the head is a plain
  left-to-right decoder at present."

## Six runs, six measured causes (L52-86)
- unnormalised head -> cosine head -> bucketing -> centred table -> END weight 0.2 and temperature >= 0.030 ->
  position-in-level embedding -> the marker itself. Three fixes real, none the main one.
- The main one: in the BASE table `<|im_end|>` is the same row as `<|im_start|>`, the box/quad/video specials
  and thousands of untrained Thai tokens (cosine 1.000); 89,409 of 151,936 tokens have a neighbour above 0.5.
  A direction shared with thousands of rows is a tie: the argmax lands on an arbitrary twin and exact accuracy
  flips 0 -> 0.69 -> 0 while the loss keeps falling. The nib's marker became `<|fim_middle|>` (nearest other
  token 0.434). Run 7 at step 200: tool top-1 0.87, level-1 exact 0.87, CE 0.64 against 4.3 before.
- Law: before training any head tied to a frozen vocabulary, print the target tokens' nearest neighbours.

## Bugs only running a stage can find (L88-110)
- The cache materialised [T, 151,936] logits and died on CUDA OOM; the body-only forward fixed it.
- Random batches padded to the longest edit wasted about 5x; length-bucketed, token-budgeted batches gave
  about 1,590 target tokens/s.
- Eval above ln(V) is a wiring alarm. Smoke every stage that has never executed, including the report writer.

## Teacher and verifier (L112-159)
- Teacher glm-5.3-flash through the real Pi Durable harness at 1 request/s on four workers: 787 episodes
  attempted, 566 distinct, 457 pass (80.7%), 17.1 turns an episode, 26.3M input and 2.4M output tokens; 473
  passing trajectories against a 1,000 threshold.
- The verifier died from 00:32 to 09:12 (rc = 137, cause unknown): about 1,500 verification attempts lost, on
  the order of 350-400 usable episodes, a larger loss than every teacher outage combined.
  Law: "the faucet gets a heartbeat too": a pipeline's slowest stage is the one nobody watches.
- Verifier rate then: 178 episodes an hour, 43% passing.

## The exam: behaviour yes, content no (L161-222)
- Paired exam, 23 locked episodes, judged by the fail-to-pass tests:
  nib-S (43M head): judge pass 0; 236 tool calls (bash 139, edit 97) over 23 episodes; an edit in 20/23;
  11.3 turns; parse after episode 1.0; clean stop 1.0; explore before first edit 1.0; bash after the last edit
  0.50; 425 s an episode (the repo's tests).
  Trunk with its own LM head: judge pass 0; 0 tool calls; 1.0 turn; twenty times `Done.` or prose; 20 s an
  episode. Teacher-forced on the first action token over 951 validation turns it scored 0.000 (the base model
  was pretrained fill-in-the-middle and has never seen this action format).
- What the nib wrote: a well-formed call every turn, each starting plausible and degenerating within about
  forty characters. Bash commands averaged 2,080 characters because END never came; 43% syntactically valid;
  of 29 edits the path existed 48% of the time and the old text matched the real file 0 of 29.
- Free-running, each level from its own output (120 validation turns):
  tool: 1.0 tokens, END 1.000, exact 0.817; path: 1.4 tokens, END 1.000, exact 0.883; old text: 9.9 tokens,
  END 0.867, exact 0.850; new text: 75.0 tokens, END 0.067, exact 0.042 (teacher-forced 0.042 too).
  "Short levels generate as well as they are teacher-forced. The long level does not generate at all: it
  degenerates into repetition (`Optional, Optional, Optional, ...`)."
- Why training was short: a 43M head over cached states; the split is 6,277 actions, about 0.58M target
  tokens, 92% of them free-text edit levels; about five passes; the run stopped because the data ran out.
- Data hygiene: the teacher's commands carry this machine's absolute work-tree paths.

## For the architecture page
1. Long free text written left to right in the body's vocabulary is the weak link (exact 0.042, no END): the
   page of code must be written as codebook CODES level by level, not as a left-to-right token string.
2. Behaviour (tool, path, loop shape) is learned fast and cheap by a small head on cached body states; content
   is not. Split the two: plan levels (tool, file, span) and a page writer (codes).
3. The looped, self-correcting decode is still to be built: that is the body rung of the proposal.
