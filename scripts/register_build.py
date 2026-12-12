"""Build docs/REGISTER.md: the list of every question already answered, so no test is repeated.

Read this before proposing any test (the owner's no-repeat law, 12 Dec 2026).
Rebuild:  uv run python scripts/register_build.py
Add a line to ANSWED the same day a test gives its number. Never edit REGISTER.md by hand.
"""
import subprocess
import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
OUT = DOCS / "REGISTER.md"

# (date, the question, the answer, where the evidence is). Only numbers read from a file or a run.
ANSWERED = [
    # --- the reader: codebook and readout ---
    ("26 Nov", "Does the paper's model run here?", "Yes. ROUGE-L 29.58 against their 29.57.", "docs/gates/GATES.md"),
    ("Nov", "Does the paper's news codebook work on code?", "No. Replaced by our own.", "FAILURE_LOG F1"),
    ("3 Dec", "Codebook v2 exam: code in, code back?", "Python 99.30, C 98.69, Rust 99.68 of 100 tokens exact.", "docs/design/CODEBOOK_V2.md"),
    ("4 Dec", "Codebook v1 on edits: round trip and ceiling?", "53 of 100 gold edits exact; ceiling about 90.5 with the corrected recipe.", "FAILURE_LOG D7, D8, D9"),
    ("5 Dec", "What is wrong in a nearly perfect page?", "Nine of ten wrong tokens are names.", "docs/research/CEILING_AND_LEVERS.md"),
    ("11 Dec", "True codes through level 32 alone, through all 40?", "85.43 of 100 tokens; all 40 read 99.", "ONE_PAGE item 34"),
    ("11 Dec", "What does one wrong sketch code cost?", "About 0.8 points. 25 wrong of 100 read 64.93.", "ONE_PAGE, 11 Dec 11:10"),
    # --- the plain text road: token by token, no codebook in the writing ---
    ("3 Dec", "A plain text model on 49 real tasks, with the verifier?", "0 of 49 pass, both protocols. 6 of 100 outputs parse as code.", "memory of 3 Dec 15:20, fair LM reference"),
    ("4 Dec", "The plain comparison baseline.", "Built. Four defects at its first launch. Its result is not in the log.", "FAILURE_LOG F35"),
    ("8 Dec", "The text path, taught (T1).", "One token in five. Ruled outside the system.", "docs/design/LEDGER_2026-12-12.md"),
    ("9 Dec", "The plain body alone on the judge's 256-token holes?", "13.13 of 100. The same body through codes: 21.29.", "docs/research/MAP_CHECK_2026-12-09.md"),
    ("10 Dec", "Plain body in small holes, 25 tries (Test P).", "A better draft exists on 154 of 216. It cannot pick: 36.3 against 38.6.", "ONE_PAGE item 7"),
    ("11 Dec", "Plain body in 256-token holes, one try and 25 tries.", "One try 20.99 on 18 holes; best of 25: 26.45. Confidence and agreement pick nothing (20.18, 19.21).", "ONE_PAGE item 28"),
    ("11 Dec", "A text draft laid under the writer?", "11.33. Not a sketch.", "ONE_PAGE, 11 Dec 11:10"),
    # --- the writer inside the system: it writes codes ---
    ("29 Nov", "First nib, taught by SFT.", "It learned to copy. 0 of 9 tasks.", "FAILURE_LOG F17; chronicle 001"),
    ("29 Nov", "Three models, three zeros.", "The harness, not the models.", "FAILURE_LOG F19, F20; chronicle 002"),
    ("4 Dec", "The second design (END marker, nib head).", "Collapses of its own.", "FAILURE_LOG F23, F24, F25"),
    ("8 Dec", "Soft vectors against decoded text for handing codes to the body?", "Text ahead: level 32 at 14.14 against a floor of 1.28.", "skill chintak-writer, rules, item 11"),
    ("9 Dec", "Can the head hold pages it is shown?", "8 pages after about 40 passes.", "docs/research/MEMORISE_CHECK_2026-12-09.md"),
    ("9 Dec", "Writer of record, step 11,000, free writing on judge holes.", "21.19 of 100. Gain 0.774. Level 32: 50.89.", "PREDICTOR_LADDER_RESULTS section 1"),
    ("10 Dec", "The writer's own coarse codes against the teacher's.", "5 of 100 equal.", "ONE_PAGE item 1"),
    ("10 Dec", "More steps of the same lesson (the control).", "Flat: 21 to 20.", "ONE_PAGE item 2"),
    ("10 Dec", "One lesson a page (Check 3).", "21 to 23. The gate was 8 points: fail.", "ONE_PAGE item 3"),
    ("10 Dec", "The sketch taught alone (Check 5).", "Fail. Free writing fell 21 to 12.", "ONE_PAGE item 4"),
    ("10 Dec", "Noise on its own codes (Check 4).", "21.29, 20.35, 19.66, 19.21: fail.", "ONE_PAGE item 5"),
    ("10 Dec", "The writer draws 25 tries (Test C).", "0 of 600 beat the first answer. Best 16.15 against 20.28.", "ONE_PAGE item 6"),
    ("11 Dec", "The writer draws at 1.0, 0.75, 0.5, 0.25.", "Best of 25: 16.15, 19.74, 22.79, 23.96. A blind pick gains at most 0.49.", "ONE_PAGE section F"),
    ("11 Dec", "The loop given its own last text.", "21.47, 21.48, 21.48, 21.50: flat.", "ONE_PAGE, 11 Dec 11:10"),
    ("11 Dec", "The writer's fine levels on a true sketch.", "81.72: its finishing costs 3.71.", "ONE_PAGE item 34"),
    ("12 Dec", "Small fresh nets with the coarse codes handed (r1, r1g, r1b, r2).", "No gate fired. Level 32: 47.8 to 57.3. Free writing 25.3 to 26.7. Finest four levels 0.6 to 7.3. Still rising. Taught Python pages only.", "PREDICTOR_LADDER_RESULTS"),
    ("12 Dec", "B: from nothing, no true code handed (b2).", "1.58 of 100 tokens on 48 unseen holes; 0 of 48 exact. 3.01 of 100 on 54 untaught lessons. 1,046 steps.", "runs/e2e/b2/summary.json"),
    ("12 Dec", "Eight lessons shown about a hundred times (overfit1).", "Not held: loss 9.71 to 4.47; 0.99 of 100 on judge holes.", "runs/e2e/overfit1/summary.json"),
    ("12 Dec", "One lesson, 300 steps (overfit2).", "Ended by hand as a repeat of the 9 Dec memorisation test. No reading.", "docs/design/CHECKPOINT_2026-12-12.md"),
    ("12 Dec", "A plain text road as a new road?", "Already run: 3 Dec, 8 Dec, 11 Dec (the lines above). Not new.", "CHECKPOINT section F"),
    # --- what the paper itself did ---
    ("8 Dec", "Holes exact by size, first sample (the writer of its first night; 16 to 256 tokens).", "39, 25, 15, 8 and 3 of 100 holes exact. The teacher-forced rate is flat at every size (83 to 90): the fall is compounding alone. A median real edit (49 tokens): about one hole in five. Tokens right 60.7 at 16-token holes, 50.7 at 32, 34.9 at 64.", "MORNING_REPORT_2026-12-08 item 36"),
    ("8 Dec", "Is the true token of a wrong hole token elsewhere on the same page? (the pointer's ceiling)", "Yes, for 81 of 100 wrong tokens. A perfect pointer lifts tokens right to about 90 at 16, 32 and 64-token holes.", "MORNING_REPORT_2026-12-08 item 37"),
    ("12 Dec", "The writer that writes CODES, read by hole size (16 to 256 tokens). Gate 1 of the plan of 12 Dec.", "FAIL. Tokens right 22.14, 22.40, 21.09, 20.83, 20.85 at 16, 32, 64, 128, 256: flat, a smaller hole does not help it. The text writer of 8 Dec read 60.7, 50.7, 34.9 at 16, 32, 64. Control at 256: 20.85 against 21.19 on record.", "docs/research/CODES_BY_HOLE_SIZE_2026-12-12.md"),
    ("12 Dec", "Is the fast attention kernel in use in our trainers?", "On this card (an RTX 3060, torch 2.15, CUDA 13.2) it is on by default and works: an attention of 1,024 units with its backward allocated 10 MiB. The big body's loader switches it off for the whole process (scripts/writer_exp/body.py:46), so the old writer and the body experiments ran without it. The printer loads only the codebook, so it keeps it. Whether a custom kernel helps the training is NOT answered: no profile of a printer step exists yet.", "docs/design/CUSTOM_KERNELS_2026-12-12.md"),
    ("12 Dec", "Does a trainer here run the Next Concept Modeling paper's training recipe as written?", "No. The nearest has the paper's shape (built from nothing, a distance head over the frozen codebook, attention inside one level, teacher forcing, AdamW 0.9 and 0.95, clip 1.0, peak 3e-4 falling to a tenth) and none of its teaching: no code corruption, 13 levels asked (28 to 40) and only the hole's units, 3.5M or 25.8M parameters against 88 to 120M, 16,000 or 32,000 pages seen against 10.24M at the paper's smallest, 6,240 clean local pages, weight decay 0 against 0.1, no dropout against 0.1, warm-up 100 against 500 to 1,000, no compile, a hard walk against soft decisions.", "docs/design/PRINTER_AGAINST_THE_PAPER_2026-12-12.md"),
    ("3 Dec", "Can this machine run a real task's tests, fail on the base code and pass on the gold fix? (our own mined tasks, not SWE-rebench)", "Yes. Verifier v10 judged 17,309 mined episodes (403 passing gold at the first 949). The judge was shown to fail on the base and pass the gold on the 49 load-bearing. A task's 16 tests ran in 51 seconds. An agent passed 1 of 5 (click 1551, 11 turns). pl006 with 4 tries: 1 of 28 parsed and passed. The agent harness gym/pi_harness holds 781 jobs of 3 and 4 Dec (glm-5.3-flash 680, nib-codes 42, dory 26, trunk-base 23). Lines 397 to 452.", "docs/chronicle/009-self-conditioning-judged-at-the-end.md"),
    ("3 Dec", "What is the paper's predictor?", "No ready-made model. A small net, 88 to 120M, built from nothing, head tied to the codebook.", "docs/research/lit/ncm_verified_read.md"),
    ("12 Dec", "Teaching size: the paper against ours.", "Its smallest saw 10.24 million examples; our largest 32,000. 320 times more.", "LEDGER section 6"),
    ("12 Dec", "The printer on the card with the live gym: does it run end to end, and at what pace? (the smoke)", "Yes. 12 steps; an edit of its file taken at the next window; both phases entered by the door; ended complete. 1.09 pages a second at the smoke's size (8 pages an update, compile off, 85.6M parameters). At that pace the paper's smallest teaching takes 109 days, 500,000 pages 5.3 days, and our largest run so far (32,000 pages) 8 hours. Its learning numbers are no reading: 96 pages seen, the needle 0.45 to 0.79 of 100.", "runs/printer_smoke/summary.json"),
    ("12 Dec", "A build green on its own tests: what do adversarial tests find on it, and do its tests catch a wrong printer?", "More than ten faults that an unattended run could have met, each fixed with its test kept (an alarm sent back to its first rung by a window without an exam; a warm-up the file named and nothing read; a metric nobody writes; a phase marked entered while its settings were refused; an example file reporting lessons it could not serve). Then five wrong copies of the printer: five of five turned tests red, the unbroken copy green first. The one copy that gives the same numbers was seen only by the two tests that watch the head's calls. The check found a fault of its own: the count of asked units was cut at every chunk's edge (4 at one chunk size, 6 at another).", "tests/mutation_check.py; tests/test_printer_adversarial.py"),
    ("12 Dec", "The pace by batch, by update size and by compile (the probe on the card: the owner's 'probe 15 mins or more').", "Eight short runs at the paper's model size, the same 96 pages each. The compile is the one cheap gain: 1.2187 pages a second against 1.0488, 16 percent, no more memory, the same loss to a part in a thousand. The batch is not a lever: 12 a batch gains about one percent, 16 dies on memory at its second step, 32 at once. The update size does not change the training pace. The card's fastest matrix product measured at 22.8 to 24.8 trillion a second; a page counted at 13.13 trillion for the generator with 48 levels. So this model cannot pass 1.74 to 1.89 pages a second here, and no kernel multiplies it. At the best setting a day buys 105,296 pages, the paper's smallest teaching 97.2 days, 500,000 pages 4.75 days. Levels 33 to 48 hold three quarters of the work and none of the sketch: asked for levels 1 to 32 only, a page would cost 34 to 53 percent (an estimate: the encoder's share of a step is not measured). The reading is in the kernels note's second reading; the probe's own rows and logs are in runs/printer_probe/.", "docs/design/CUSTOM_KERNELS_2026-12-12.md"),
    ("13 Dec", "Can a run start from B (the sketch alone, levels 1 to 32) and switch to A (every level) online, by its file, with no stop? (the owner, 12 Dec, 23:35)", "Yes: built, tested, and proven on the card. The setting is signals.ce_codes.top_level: 32 the sketch alone, 48 every level, not written every level (the paper's way). A phase raises it through the same door as a fix. A hand edit must go in the ENTERED phase's own table: elsewhere the door refuses it and says so, because the phase's setting would win. The exam walks every level whatever the lesson asks (the coarse levels never look at the fine ones), so the needle is one quantity on both sides. On the card, under a compiled run of 12 updates: the lesson asked levels 1 to 32, a phase's budget switched it to 48 at step 8, exit 0, card memory unchanged. B trains at 4.231 pages a second against 1.2187 for every level. In B the hole's tokens read low: the fine levels are not taught yet.", "tests/test_printer_integration.py"),
]
# Asked, never answered. A proposal may live only here.
OPEN = [
    "Is this method exact on code at the paper's size of teaching? Nobody has published it.",
    "Several samples with the TESTS choosing, then training on the keepers (the plan's third rung): read once on 3 Dec for one plain model (pl006, 4 tries: 1 of 28 parsed and passed). Never for a writer in the system, and never with training on the keepers.",
    "The SWE-rebench-V2 container set on this machine (the owner's chosen test of 5 Dec): never pulled here, and Kolkata's K1 never reported. Is it needed, now that our own 625 judged episodes are here?",
    "The paper's soft blend on today's 32-level writer, read on its own. Planned in week one for the old four-level head; a reading was not found.",
    "Does the paper's recipe, run as written, write the sketch of unseen code (80 of 100 codes at levels 1 to 32)? The smoke of 12 Dec gives no reading: 96 pages. At the best pace measured on this card (the probe of 12 Dec, the compile on) the paper's smallest teaching is 97 days of card, and two or three days buy 211,000 or 316,000 pages. The size and the days are the owner's to say. The owner said them (12 Dec, 23:35): one full week, B for the first two or three days, then A (configs/gym.week_2026-12-13.toml). Until that run gives a number: open.",
]


def h1(path: Path) -> str:
    for line in path.read_text(errors="replace").splitlines()[:40]:
        if line.startswith("# "):
            return line[2:].strip()
    return "(no title)"


def git(args: list[str]) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout


def main() -> None:
    short = {"docs/research/": "R/", "docs/design/": "D/", "docs/gates/": "G/"}
    one_page = "docs/design/ONE_PAGE_FOR_THE_ROAD_2026-12-11.md"
    ladder = "docs/research/PREDICTOR_LADDER_RESULTS_2026-12-12.md"
    ledger = "docs/design/LEDGER_2026-12-12.md"
    lines = [
        "# THE REGISTER: every question already answered. Read it before you propose a test.",
        "",
        f"Built {datetime.datetime.now():%d %b %Y %H:%M} IST by `scripts/register_build.py`. Do not edit by hand:",
        "add the line to that script and rebuild.",
        "",
        "THE RULE (the owner, 12 Dec 2026): after any context loss, read this before designing or running any",
        "test. A new test names the line here it is nearest to, and says why it is not that line. A test keeps",
        "the name of its question. A reading that cannot move the product is called a side reading.",
        "",
        "Where the names point: ONE_PAGE is `" + one_page + "`; PREDICTOR_LADDER_RESULTS is `" + ladder
        + "`; LEDGER is `" + ledger + "`; FAILURE_LOG is `docs/research/FAILURE_LOG.md`; CHECKPOINT is",
        "`docs/design/CHECKPOINT_2026-12-12.md`; MORNING_REPORT_2026-12-08 is `docs/handoff/MORNING_REPORT_2026-12-08.md`.",
        "",
        "## 1. Answered. The reader: codebook and readout",
        "",
    ]
    heads = ["## 1. Answered. The reader: codebook and readout", "## 2. Answered. The plain text road, token by token",
             "## 3. Answered. The writers after the codebook (each line says which writer)", "## 4. Answered. What the paper itself did"]
    part, n = 0, 0
    for date, question, answer, where in ANSWERED:
        if question.startswith("Does the paper's model run here?") or (part == 0 and question.startswith("A plain text model")):
            if question.startswith("A plain text model"):
                part, n = 1, 0
                lines += ["", heads[part], ""]
        elif part == 1 and question.startswith("First nib"):
            part = 2
            lines += ["", heads[part], ""]
        elif part == 2 and question.startswith("What is the paper's predictor?"):
            part = 3
            lines += ["", heads[part], ""]
        n += 1
        lines.append(f"{n}. {date}: {question}")
        lines.append(f"   Answer: {answer}  Where: {where}")
    lines += ["", "## 5. Open. Asked, never answered. A new proposal may live only here.", ""]
    lines += [f"{i}. {text}" for i, text in enumerate(OPEN, 1)]

    lines += ["", "## 6. Every failure and defect on record (from the failure log's own headings)", ""]
    log = DOCS / "research/FAILURE_LOG.md"
    lines += [f"- {h[3:].strip()}" for h in log.read_text(errors="replace").splitlines() if h.startswith("## ")]

    lines += ["", "## 7. The chronicle, one line a day (its files, in order)", ""]
    for p in sorted((DOCS / "chronicle").glob("*.md")):
        if p.name == "README.md":
            continue
        body = [l for l in p.read_text(errors="replace").splitlines() if l.strip() and not l.startswith("#")]
        first = body[0].strip().strip("*") if body else ""
        date = first[:60]
        rest = body[1].strip()[:110] if len(body) > 1 else ""
        lines.append(f"- {p.stem}: {rest} ({date})")

    lines += ["", "## 8. Every result and design page (its title)", ""]
    for sub in ("research", "design", "gates", "handoff"):
        pages = sorted((DOCS / sub).glob("*.md"))
        if pages:
            lines.append(f"### {sub}/")
            lines += [f"- {short.get('docs/' + sub + '/', sub + '/')}{p.name}: {h1(p)[:100]}" for p in pages]
            lines.append("")

    lines += ["", "## 9. Every run folder on disk (name, date of its last write)", ""]
    runs = ROOT / "runs"
    if runs.exists():
        for p in sorted(runs.iterdir()):
            if p.is_dir():
                kids = sorted(k for k in p.iterdir() if k.is_dir() and not k.name.startswith("venvs"))
                when = datetime.datetime.fromtimestamp(p.stat().st_mtime).strftime("%d %b")
                lines.append(f"- runs/{p.name} ({when}): " + ", ".join(k.name for k in kids[:40]))
    lines.append("")

    lines += ["", "## 10. Commits a day since the campaign began", ""]
    days = {}
    for d in git(["log", "--since=2026-11-28", "--date=format:%d %b", "--pretty=%ad"]).splitlines():
        days[d] = days.get(d, 0) + 1
    order = sorted(days, key=lambda s: datetime.datetime.strptime(s + " 2026", "%d %b %Y"))
    lines.append("; ".join(f"{d} {days[d]}" for d in order))
    lines.append("")

    missing = [w for *_, w in ANSWERED if w.startswith(("docs/", "runs/")) and not (ROOT / w).exists()]
    OUT.write_text("\n".join(lines) + "\n")
    print(f"REGISTER.md: {len(ANSWERED)} answered lines, {len(OPEN)} open, {len(lines)} lines, {OUT.stat().st_size} bytes")
    print("evidence paths not found as written:", missing)
    print("first lines:")
    print("\n".join(lines[16:22]))


main()
