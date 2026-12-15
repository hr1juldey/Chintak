"""THE MUTATION CHECK (the printer plan, Task P10). Wrong copies of the printer on scratch, each broken by
ONE wrong idea (one line, or two lines that only make sense together), and the tests must go red on every
one of them. The unbroken copy runs first: a copy that is broken by accident must not be mistaken for a
caught mutant, and until it is green there is NO VERDICT. Nothing in the repository is touched."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

# Run from anywhere: uv run python tests/mutation_check.py. The copies are made under $CHINTAK_MUTANTS_DIR, else under $TMPDIR.
REPO = Path(__file__).resolve().parents[1]                       # the repository this file lives in
SCRATCH = Path(os.environ.get("CHINTAK_MUTANTS_DIR") or Path(os.environ.get("TMPDIR") or "/tmp") / "chintak_mutants")
TESTS = ["tests/test_printer_unit.py", "tests/test_printer.py", "tests/test_printer_train.py", "tests/test_printer_sizes.py", "tests/test_codec_v2_progress.py"]
# The trend's own lane: fast tests only (the real loop, three launches of the trainer, runs once in the whole suite).
TRACK_TESTS = ["tests/test_printer_track.py", "-k", "not the_real_loop"]
# Every test file a scratch copy must carry: the lanes' own, and the ones they import.
COPY_TESTS = sorted({t for t in TESTS} | {"tests/test_printer_track.py", "tests/test_printer_adversarial.py",
                                          "tests/test_printer_integration.py", "tests/test_printer_judge.py",
                                          "tests/test_paper_grade.py"})
MUTANTS = {
    "m1_a_corruption_that_can_return_the_true_code": (
        "other = other + (other >= part).long()", "        pass  # THE MUTANT: the true code may come back"),
    "m2_a_weight_rule_that_forgets_the_level_s_length": (
        "return [float(n) ** (-alpha) / den for n in lengths]",
        "    return [float(lengths[0]) ** (-alpha) / den for n in lengths]  # THE MUTANT: every level as long as the first"),
    "m3_a_chunk_that_reads_to_the_end_of_the_level": (
        "b = min(flat.shape[0], a + int(chunk))", "            b = flat.shape[0]  # THE MUTANT: every chunk reads to the end of the level"),
    "m4_only_the_first_chunk_of_a_level_is_read": (
        [("for a in range(0, flat.shape[0], int(chunk)):",
          "        for a in range(0, flat.shape[0], max(1, flat.shape[0])):  # THE MUTANT: one step only, so the rest is lost")]),
    "m5_one_chunk_for_the_whole_level_the_same_numbers": (        # two lines: only together do they give one whole chunk
        [("for a in range(0, flat.shape[0], int(chunk)):",
          "        for a in range(0, flat.shape[0], max(1, flat.shape[0])):  # THE MUTANT: one step"),
         ("b = min(flat.shape[0], a + int(chunk))",
          "            b = flat.shape[0]  # THE MUTANT: and it runs to the end of the level")]),
}
# The switch (the owner, 12 Dec: B, then A): wrong ideas in the TRAINER, where nothing would crash and the rows
# would still be written. Each names its file.
TRAIN_MUTANTS = {
    "m6_a_lesson_that_asks_every_level_whatever_the_file_says": (
        "scripts/writer_exp/printer_train.py",
        [("top = int(k) if read.top_level is None else int(read.top_level)",
          "    top = int(k)  # THE MUTANT: the file's last level is ignored")]),
    "m7_a_lesson_that_asks_one_level_past_the_last_one_named": (
        "scripts/writer_exp/printer_train.py",
        [("return list(range(1, top + 1))",
          "    return list(range(1, min(int(k), top + 1) + 1))  # THE MUTANT: one level past the last asked")]),
    "m16_a_clock_that_never_says_a_checkpoint_is_due": (
        "scripts/writer_exp/printer_train.py",
        [("return since_save >= 60.0 * float(save_minutes)",
          "        return False  # THE MUTANT: the clock never says due")]),
    "m17_an_hour_that_is_six_minutes": (
        "scripts/writer_exp/printer_train.py",
        [("return since_save >= 60.0 * float(save_minutes)",
          "        return since_save >= 6.0 * float(save_minutes)  # THE MUTANT: ten saves an hour")]),
    "m21_an_own_lesson_drawn_even_when_the_share_is_zero": (
        "scripts/writer_exp/printer_train.py",
        [("if float(share) <= 0:",
          "    if False:  # THE MUTANT: a share of zero still draws")]),
    "m22_an_own_lesson_whose_ceiling_is_forgotten": (
        "scripts/writer_exp/printer_train.py",
        [("which = [lev for lev in asked_levels(read, k) if not int(upto) or lev <= int(upto)]",
          "    which = asked_levels(read, k)  # THE MUTANT: the ceiling is forgotten and every level is asked")]),
    "m23_a_model_left_in_the_walk_s_mode": (
        "scripts/writer_exp/printer_train.py",
        [("model.train(was)",
          "            pass  # THE MUTANT: the model is left in the walk's mode")]),
    "m24_a_lesson_whose_levels_read_the_teacher_s_codes_below": (
        "scripts/writer_exp/printer_train.py",
        [('return {**inp, "x": out["xs"] + list(inp["x"][upto:])}',
          "        return inp  # THE MUTANT: the asked levels read the teacher's codes below, not their own")]),
    "m27_a_walk_that_hands_each_level_the_teacher_s_input": (
        "scripts/writer_exp/printer.py",
        [("xs.append(x)",
          "        xs.append(inputs[\"x\"][k])  # THE MUTANT: a level is handed the teacher's input, not its own")]),
    "m25_a_hole_that_starts_the_page": (
        "scripts/writer_exp/printer_sizes.py",
        [("return DT.Span(a, a + int(size))",
          "    return DT.Span(0, int(size))  # THE MUTANT: the hole starts the page")]),
    "m26_a_sweep_that_leaves_the_judge_s_hole_changed": (
        "scripts/writer_exp/printer_sizes.py",
        [("PT.JUDGE_HOLE = own",
          "        pass  # THE MUTANT: the judge's hole is left changed")]),
}
# The reading page (the progress tool's --printer): wrong ideas that would still print a page, in
# scripts/codec_v2_progress.py. A page that lies is worse than no page: the owner reads it and decides.
PAGE_MUTANTS = {
    "m8_a_pace_that_forgets_the_exam_s_and_the_checkpoint_s_seconds": (
        "scripts/codec_v2_progress.py",
        [("span = (clock[end] - clock[first]).total_seconds()",
          "    span = float(rows[-1].get('window_seconds') or 0) / window  # THE MUTANT: training alone")]),
    "m9_a_plan_whose_every_phase_is_counted_from_step_zero": (
        "scripts/codec_v2_progress.py",
        [("start += n", "        pass  # THE MUTANT: every phase counted from step zero")]),
    "m10_a_floor_that_can_never_be_reached": (
        "scripts/codec_v2_progress.py",
        [('"flat": bool(abs(moved) <= tol and len(vals) > n), "on_floor": bool(vals[-1][1] <= PRINTER_FLOOR), "bar": PRINTER_BAR}',
          '            "flat": bool(abs(moved) <= tol and len(vals) > n), "on_floor": bool(vals[-1][1] < 0.0), "bar": PRINTER_BAR}  # THE MUTANT: never on the floor')]),
    "m11_the_first_launch_s_clock_wins_after_a_relaunch": (
        "scripts/codec_v2_progress.py",
        [("return dict(_printer_stamped(PRINTER_STEP_LINE.findall(text)))",
          "    return dict(reversed(_printer_stamped(PRINTER_STEP_LINE.findall(text))))  # THE MUTANT: the earlier line wins")]),
    "m12_a_run_that_stopped_itself_is_read_as_going_on": (
        "scripts/codec_v2_progress.py",
        [('s = {"kind": "printer", "run": str(run), "state": "stopped" if stop else',
          '    s = {"kind": "printer", "run": str(run), "state": "finished" if summ else "running", "stop": stop,  # THE MUTANT: a stop is not a state')]),
    "m13_a_stuck_run_is_never_flagged": (
        "scripts/codec_v2_progress.py",
        [("return _r3(age) if span and age * 3600 > 3 * span else None",
          "    return None  # THE MUTANT: a stuck run is never flagged")]),
    "m14_a_pace_that_counts_a_relaunch_s_dead_minutes": (
        "scripts/codec_v2_progress.py",
        [("text = text[starts[-1]:]", "        pass  # THE MUTANT: the clock reaches back across a cut")]),
    "m15_a_clock_that_starts_again_at_every_line": (
        "scripts/codec_v2_progress.py",
        [('PRINTER_LAUNCH_LINE = re.compile(r"^=== \\d{4}-\\d\\d-\\d\\d \\d\\d:\\d\\d:\\d\\d launch", re.M)',
          'PRINTER_LAUNCH_LINE = re.compile(r"^=== ", re.M)  # THE MUTANT: every banner line is a launch')]),
    "m18_a_level_that_moves_on_any_shift_at_all": (
        "scripts/codec_v2_progress.py",
        [("bar = PRINTER_LEVEL_SIGMA * wobble * (2.0 * (1.0 + phi) / (1.0 - phi) / m) ** 0.5",
          "    bar = 0.0  # THE MUTANT: every shift of the typical value counts, however small")]),
    "m19_a_wobble_that_forgets_the_reading_s_own_noise": (
        "scripts/codec_v2_progress.py",
        [("wobble = (sum(d * d for d in diffs) / len(diffs)) ** 0.5 / 2 ** 0.5",
          "    wobble = (sum(d * d for d in diffs) / len(diffs)) ** 0.5  # THE MUTANT: the root mean square is the wobble")]),
    "m20_every_level_judged_as_one_that_merely_jitters": (
        "scripts/codec_v2_progress.py",
        [("phi = _persist(vals)", "    phi = 0.0  # THE MUTANT: a level that walks is judged as one that jitters")]),
}

# The trend (one training, one run, one line: docs/design/MLFLOW_ONE_TRAINING_2026-12-14.md): wrong ideas that would
# still write a line, a line that lies. Each names its file. Caught by tests/test_printer_track.py.
TRACK_MUTANTS = {
    "m30_the_trend_throws_the_id_away_and_opens_a_new_run": (
        "scripts/writer_exp/printer_track.py",
        [("mlflow.start_run(run_id=rid)", "                rid = None  # THE MUTANT: the id is thrown away, a new run opens")]),
    "m31_the_guard_reraises": (
        "scripts/writer_exp/printer_track.py",
        [("self._bad(failed=True, waited=(time.perf_counter() - t0) >= self.slow_s, err=e)",
          "            raise  # THE MUTANT: a refused write stops the training")]),
    "m32_the_guard_never_opens_its_circuit": (
        "scripts/writer_exp/printer_track.py",
        [("if not self.off and self._in_row >= self.patience:", "        if False:  # THE MUTANT: the circuit never opens")]),
    "m33_the_rate_never_reaches_the_line": (
        "scripts/writer_exp/printer_track.py",
        [("if value is None:", "        if value is None or key == 'lr':  # THE MUTANT: the rate is never on the line")]),
    "m34_a_refused_change_is_shown_as_taken": (
        "scripts/writer_exp/printer_track.py",
        [("""kept.append(f"step {_n(step)} by {_who(origin)}, {'taken' if accepted else 'REFUSED'}: {said}")""",
          """        kept.append(f"step {_n(step)} by {_who(origin)}, taken: {said}")  # THE MUTANT: a refusal reads as taken""")]),
    "m35_the_lock_is_never_taken": (
        "scripts/writer_exp/printer_track.py",
        [("fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)", "        pass  # THE MUTANT: the lock is never taken")]),
    "m36_every_run_lands_in_the_printer_s_experiment": (
        "scripts/writer_exp/printer_track.py",
        [("return REAL_EXPERIMENT if inside else SMOKE_EXPERIMENT", "    return REAL_EXPERIMENT  # THE MUTANT: a smoke lands beside the real runs")]),
    "m37_at_a_doubled_step_the_earlier_point_wins": (
        "scripts/writer_exp/printer_track.py",
        [("if cur is None or m.timestamp >= cur.timestamp:", "        if cur is None or m.timestamp < cur.timestamp:  # THE MUTANT: the abandoned branch wins")]),
    "m38_a_dead_trainer_closes_its_run": (
        "scripts/writer_exp/printer_track.py",
        [("""lock = getattr(self, "_lock", None)""", """        __import__('mlflow').end_run()  # THE MUTANT: a stop closes the run""")]),
    "m39_the_settings_never_reach_the_row": (
        "scripts/writer_exp/printer_train.py",
        [("row.update(cfg_line(gym, state, run_dir, live))", "            pass  # THE MUTANT: the settings never reach the row")]),
    "m40_a_smoke_writes_into_the_real_database": (
        "scripts/writer_exp/printer_train.py",
        [("""db = os.environ.get("PRINTER_TRACK_DB")""", """    db = None  # THE MUTANT: the smoke's database is the real one""")]),
}


def break_one_line(text: str, start: str, new_line: str) -> str:
    lines = text.split("\n")
    hits = [i for i, line in enumerate(lines) if line.strip().startswith(start)]
    assert len(hits) == 1, (start, hits)
    lines[hits[0]] = new_line
    return "\n".join(lines)


# The judge's own lane: the paper's measures (ROUGE-L on tokens, the spelled text's perplexity), fast tests only.
JUDGE_TESTS = ["tests/test_printer_judge.py"]
JUDGE_MUTANTS = {
    "m41_rouge_l_sums_the_holes_instead_of_averaging": (
        "return 100.0 * sum(_lcs_f1(a, b) for a, b in zip(p, t, strict=True)) / len(p)",
        "    return 100.0 * sum(_lcs_f1(a, b) for a, b in zip(p, t, strict=True))  # THE MUTANT: a sum, not a mean"),
    "m42_the_common_run_counts_a_token_anywhere_not_in_place": (
        "new.append(best[j] + 1 if x == y else max(best[j + 1], new[j]))",
        "            new.append(best[j] + 1 if x in true else max(best[j + 1], new[j]))  # THE MUTANT: membership, not position"),
    "m43_the_first_token_is_scored_with_nothing_before_it": (
        'return float(torch.nn.functional.cross_entropy(logits[:-1], ids[0, 1:], reduction="mean").exp())',
        '    return float(torch.nn.functional.cross_entropy(logits, ids[0], reduction="mean").exp())  # THE MUTANT: the first token scored with nothing before it'),
    "m44_a_perplexity_the_judge_does_not_have_is_written_as_zero": (
        'out["hole_text_ppl"] = round(ppl, 3) if ppl is not None and ppl == ppl else None',
        '        out["hole_text_ppl"] = round(ppl, 3) if ppl is not None and ppl == ppl else 0.0  # THE MUTANT: a zero for a number it does not have'),
    "m45_a_failing_language_model_stops_the_training": (
        'self._failed("a hole could not be read by its language model", e)',
        "                raise  # THE MUTANT: the judge stops the training"),
    "m46_the_perplexity_is_a_mean_of_the_holes_not_of_the_tokens": [
        ('total += float(torch.nn.functional.cross_entropy(logits[:-1], ids[0, 1:], reduction="sum"))',
         '                total += float(torch.nn.functional.cross_entropy(logits[:-1], ids[0, 1:], reduction="mean").exp())  # THE MUTANT: each hole\'s perplexity'),
        ("count += ids.shape[1] - 1", "                count += 1"),
        ("return float(torch.tensor(total / count).exp()) if count else None",
         "        return total / count if count else None  # THE MUTANT: a mean of the holes' perplexities"),
    ],
    "m47_a_shape_mismatch_is_trimmed_to_fit_not_refused": (
        'raise ValueError(f"rouge_l wants two [holes, tokens] with the same number of tokens, got {tuple(pred.shape)} "',
        "        n = min(pred.shape[1], true.shape[1]); pred, true = pred[:, :n], true[:, :n]; _ = (  # THE MUTANT: trimmed to fit"),
    "m48_the_truths_perplexity_is_the_spellings_own_number": (
        "base = self.perplexity(truth, tokenizer)",
        "            base = ppl  # THE MUTANT: the data row copies the spelling"),
    "m58_the_judge_trusts_the_tokenizer_with_the_cut_and_the_text_runs_past_the_window": (
        "ids = ids[:self.window]", "                pass  # THE MUTANT: no cut of the judge's own"),
    "m59_a_token_beyond_the_vocabulary_reaches_the_model": (
        "if int(ids.max()) >= self.vocab:", "                if False and int(ids.max()) >= self.vocab:  # THE MUTANT: unchecked"),
    "m60_the_judge_s_model_sits_on_the_card_again": [
        ('self.say, self.device, self.lm, self.tok = say, "cpu", None, None',
         "        self.say, self.device, self.lm, self.tok = say, device, None, None  # THE MUTANT: the device as asked"),
        ("self.lm = self.lm.eval()", "            self.lm = self.lm.to(device).eval()  # THE MUTANT: on the card"),
    ],
}

# The model's grade lane (15 December 2026): the separate caller, its ledger, its cap, its curfew, its money.
GRADE_TESTS = ["tests/test_paper_grade.py"]
GRADE_MUTANTS = {
    "m49_an_unreadable_answer_counts_as_a_zero_in_the_mean": (
        '"score_mean": (sum(scores) / len(scores)) if scores else None,',
        '"score_mean": (sum(scores) / spelled.shape[0]) if spelled.shape[0] else None,  # THE MUTANT: the unreadable as zeros'),
    "m50_the_ledger_is_ignored_and_a_step_is_graded_twice": (
        "if step in graded_steps(run, calibrate):",
        "    if False and step in graded_steps(run, calibrate):  # THE MUTANT: no ledger"),
    "m51_the_spend_cap_never_trips": (
        "if cost(t_in, t_out, price) > max_dollars and i + 1 < spelled.shape[0]:",
        "        if False and cost(t_in, t_out, price) > max_dollars and i + 1 < spelled.shape[0]:  # THE MUTANT: no cap"),
    "m52_the_weekend_has_a_curfew_too": (
        "return t.weekday() < 5 and 12 <= t.hour < 18",
        "    return 12 <= t.hour < 18  # THE MUTANT: the weekend too"),
    "m53_six_in_the_evening_is_still_inside_the_curfew": (
        "return t.weekday() < 5 and 12 <= t.hour < 18",
        "    return t.weekday() < 5 and 12 <= t.hour <= 18  # THE MUTANT: six o'clock still inside"),
    "m54_the_two_prices_are_swapped": (
        "PRICE_IN, PRICE_OUT = 0.15e-6, 0.50e-6",
        "PRICE_IN, PRICE_OUT = 0.50e-6, 0.15e-6             # THE MUTANT: swapped"),
    "m55_a_score_out_of_range_is_taken": (
        "if valid is None or fits is None or isinstance(score, bool)",
        "    if valid is None or fits is None or isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 100:  # THE MUTANT: any score"),
    "m56_the_calibration_is_written_as_a_spelled_grade": (
        'rows.append({"step": step, "hole": i, "calibration": calibrate, "scored": scored, **g,',
        '        rows.append({"step": step, "hole": i, "calibration": False, "scored": scored, **g,  # THE MUTANT: the truth as a spelling'),
    "m57_an_incomplete_exam_counts_as_graded": (
        'if r.get("complete") and bool(r.get("calibration")) == calibrate}',
        'if bool(r.get("calibration")) == calibrate}  # THE MUTANT: the incomplete counts as graded'),
}


def broken_text(file: Path, edits) -> str:
    """The file as the wrong copy would have it."""
    text = file.read_text()
    for start, new_line in edits:
        text = break_one_line(text, start, new_line)
    return text


def why_it_does_not_load(text: str, file: Path) -> str:
    """'' if the broken copy still loads, else Python's word. Seen twice on 13 December: a wrong copy
    written so that the file cannot load catches nothing and proves nothing."""
    try:
        compile(text, str(file), "exec")
        return ""
    except SyntaxError as e:
        return f"{e.msg} at line {e.lineno}"


def fresh(name: str) -> Path:
    d = SCRATCH / name
    if d.exists():
        shutil.rmtree(d)                                   # a scratch copy of a moment ago, and nothing else
    (d / "tests").mkdir(parents=True)
    for top in ("scripts", "reference", "src"):                      # the code of the repo, whole: no piece left out
        for f in sorted((REPO / top).rglob("*")):
            if not f.is_file() or "__pycache__" in f.parts or f.suffix == ".pyc":
                continue
            (d / f.relative_to(REPO)).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, d / f.relative_to(REPO))
    for t in COPY_TESTS:                                          # every test a lane runs, and every test those import
        shutil.copy2(REPO / t, d / t)
    (d / "configs").mkdir()
    for c in sorted((REPO / "configs").glob("*.toml")):
        shutil.copy2(c, d / "configs" / c.name)
    return d


def run_tests(d: Path, tests=TESTS) -> tuple[int, str, list[str], list[str]]:
    """The exit code, pytest's last line, the tests that FAILED, and the lines that tell of errors (a copy
    that will not load). A mutant is caught by a failing test, never by a copy that will not load."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", UV_NO_SYNC="1", MLFLOW_DISABLE_AGENT_HINT="1")
    r = subprocess.run(["uv", "run", "--project", str(REPO), "python", "-m", "pytest", *tests, "-q", "-rf", "--tb=no",
                        "-p", "no:cacheprovider"], cwd=d, env=env, capture_output=True, text=True, timeout=900)
    lines = r.stdout.splitlines()
    summary = [ln for ln in lines if " passed" in ln or " failed" in ln or " error" in ln]
    failed = [ln.split("::")[-1] for ln in lines if ln.startswith("FAILED")]
    errored = [ln for ln in lines if ln.startswith("ERROR") or "errors during collection" in ln]
    return r.returncode, (summary[-1] if summary else r.stdout[-300:] + r.stderr[-300:]), failed, errored


def lane(title: str, every: list, tests: list) -> int:
    """One lane: its unbroken copy first (no verdict until it is green), then every wrong copy. Returns how many
    wrong copies were caught."""
    base = fresh(f"base_{title}")
    code, summary, failed, errored = run_tests(base, tests)
    print(f"the unbroken copy, {title}: exit {code} | {summary}")
    if code != 0 or failed or errored:
        print(f"NO VERDICT, {title}: the unbroken copy itself is not green. Nothing is caught until it is.")
        for ln in (failed + errored)[:8]:
            print(f"    {ln}")
        raise SystemExit(1)
    for name, file, wrong_idea in every:                     # first, that every wrong copy still loads
        edits = wrong_idea if isinstance(wrong_idea[0], tuple) else [wrong_idea]     # one line, or lines that belong together
        why = why_it_does_not_load(broken_text(REPO / file, edits), REPO / file)
        if why:
            print(f"NO VERDICT: the wrong copy {name} does not load ({why}). A copy that cannot load proves nothing.")
            raise SystemExit(1)
    caught = 0
    for name, file, wrong_idea in every:
        d = fresh(name)
        f = d / file
        edits = wrong_idea if isinstance(wrong_idea[0], tuple) else [wrong_idea]
        f.write_text(broken_text(f, edits))
        code, summary, failed, errored = run_tests(d, tests)
        if failed:
            caught += 1
        print(f"{name}: exit {code} | {'CAUGHT' if failed else 'NOT CAUGHT'} | {summary}")
        for t in failed[:6]:
            print(f"    red: {t}")
        for ln in errored[:3]:
            print(f"    {ln}")
    print(f"{title}: {caught} of {len(every)} caught")
    return caught


SCRATCH.mkdir(parents=True, exist_ok=True)
printer = ([(name, "scripts/writer_exp/printer.py", idea) for name, idea in MUTANTS.items()]
           + [(name, file, idea) for name, (file, idea) in TRAIN_MUTANTS.items()]
           + [(name, file, idea) for name, (file, idea) in PAGE_MUTANTS.items()])
trend = [(name, file, idea) for name, (file, idea) in TRACK_MUTANTS.items()]
judge = [(name, "scripts/writer_exp/printer_judge.py", idea) for name, idea in JUDGE_MUTANTS.items()]
grade = [(name, "scripts/writer_exp/paper_grade.py", idea) for name, idea in GRADE_MUTANTS.items()]
only = sys.argv[1] if len(sys.argv) > 1 else "all"          # `trend` runs the trend's lane alone; `printer` the printer's;
                                                          # `judge` the judge's; `grade` the model's grade's
caught = total = 0
if only in ("all", "printer"):
    caught += lane("printer", printer, TESTS)
    total += len(printer)
if only in ("all", "trend"):
    caught += lane("trend", trend, TRACK_TESTS)
    total += len(trend)
if only in ("all", "judge"):
    caught += lane("judge", judge, JUDGE_TESTS)
    total += len(judge)
if only in ("all", "grade"):
    caught += lane("grade", grade, GRADE_TESTS)
    total += len(grade)
print(f"{caught} of {total} caught")
