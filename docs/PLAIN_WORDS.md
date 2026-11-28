# Chintak in plain words — read this when context is lost

*(One ask — "show me the plain words doc" — brings this back. Last updated
2026-11-28, during the retention run.)*

## The people and the parts

- **Chintak** = this project. Goal: teach an AI to *edit* code the way a
  developer does — read the task, change a few lines, keep everything else.
- **The writer** = a big ready-made code model (Qwen2.5-Coder-1.5B) we
  borrowed, frozen. It already knows Python. We never retrain it — it's the
  hired expert.
- **The codec (the "stenographer")** = a small model (60M) we trained. It
  converts code into short *concept codes* (shorthand) and back. Why: editing
  shorthand is much cheaper than editing full text. Currently ~90% of chunks
  come back perfect, ~99.7% of individual tokens survive.
- **The nib** = the editor brain, NOT BUILT YET. It will read the shorthand +
  the task description and write the edited shorthand. That's the next big
  build.
- **The gym** = the referee. After any edit, we run the project's real tests.
  Tests pass = the edit was real. No hallucination survives this.

## Words you'll see in my reports

- **Window (48 tokens)** = the chunk size the stenographer works in — roughly
  1–2 lines of code.
- **Window-exact / token-exact** = how often a whole chunk comes back perfect
  / what fraction of individual words survive.
- **Retention run** = the real-world test: take a genuine edit from a real
  open-source project, compress→decompress it through the stenographer, paste
  it into the project, run the project's own tests. Tests pass → the code was
  "retained". *This is what's running right now (Nov 28).*
- **Strict arm / keep arm** = strict: stenographer output used as-is, no
  safety net. Keep: any chunk that comes back wrong gets the original text
  pasted back (the safety net the final system will have anyway).
- **Protocol skip** = an episode we can't measure fairly (edit touches test
  files, or multiple places at once). Counted separately — NOT a failure.
- **The gate (0.80)** = the pass mark, written down BEFORE seeing numbers:
  80% of measurable episodes must still pass their tests in the keep arm.
- **Leg** = one training session (codec legs 1, 2, 3 are done).
- **MLflow (localhost:5020)** = the live dashboard. Every experiment shows its
  numbers while it runs. Chintak lives there; Drishyam is on 5000.
- **F-entry / D-entry** = our public mistake-and-measurement diary
  (docs/research/FAILURE_LOG.md) — F = a bug we caught and fixed, D = a
  measured discovery. It becomes the paper's honesty section.
- **F16 (today)** = our *measuring tape* stitched edit-endings together wrong
  when the length didn't divide evenly by 48. Found by the 3-episode warm-up,
  fixed, regression-tested. Meaning: yesterday's "53% of edits survive" was
  pessimistic — reality is somewhat better.
- **The delta bench (Dec 3–4)** = the final exam: our full system vs a dumb
  baseline (writer alone, passes 8% of tasks) on the same 160 tasks. Beat it
  clearly = the concept works. Don't beat it = publishable negative result.
- **The plan file** = `.hermes/plans/2026-11-28_112824-chintak-b-then-a-nib.md`
  — the step-by-step plan the current work follows.

## Where things stand (as of this doc's date)

**2026-11-28 update: the survival test PASSED.** On the fair exam (episodes
with a working answer key): stenographer round-trip with safety net = 100%,
without safety net = 85%, hired-expert-alone baseline = 16%. Both beat the
80% pass-mark. Next: freeze the stenographer, build the nib (editor brain),
first real exam Dec 3–4. The full nib plan + "what if it fails" playbook:
`.hermes/plans/2026-11-28_112824-chintak-b-then-a-nib.md` (sections "Nib
training design" and "Failure playbook").
