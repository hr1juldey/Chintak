"""THE MUTATION CHECK (the printer plan, Task P10). Wrong copies of the printer on scratch, each broken by
ONE wrong idea (one line, or two lines that only make sense together), and the tests must go red on every
one of them. The unbroken copy runs first: a copy that is broken by accident must not be mistaken for a
caught mutant, and until it is green there is NO VERDICT. Nothing in the repository is touched."""
import os
import shutil
import subprocess
from pathlib import Path

# Run from anywhere: uv run python tests/mutation_check.py. The copies are made under $CHINTAK_MUTANTS_DIR, else under $TMPDIR.
REPO = Path(__file__).resolve().parents[1]                       # the repository this file lives in
SCRATCH = Path(os.environ.get("CHINTAK_MUTANTS_DIR") or Path(os.environ.get("TMPDIR") or "/tmp") / "chintak_mutants")
TESTS = ["tests/test_printer_unit.py", "tests/test_printer.py", "tests/test_printer_train.py"]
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
}


def break_one_line(text: str, start: str, new_line: str) -> str:
    lines = text.split("\n")
    hits = [i for i, line in enumerate(lines) if line.strip().startswith(start)]
    assert len(hits) == 1, (start, hits)
    lines[hits[0]] = new_line
    return "\n".join(lines)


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
    for t in TESTS:
        shutil.copy2(REPO / t, d / t)
    (d / "configs").mkdir()
    for c in sorted((REPO / "configs").glob("*.toml")):
        shutil.copy2(c, d / "configs" / c.name)
    return d


def run_tests(d: Path) -> tuple[int, str, list[str], list[str]]:
    """The exit code, pytest's last line, the tests that FAILED, and the lines that tell of errors (a copy
    that will not load). A mutant is caught by a failing test, never by a copy that will not load."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", UV_NO_SYNC="1")
    r = subprocess.run(["uv", "run", "--project", str(REPO), "python", "-m", "pytest", *TESTS, "-q", "-rf", "--tb=no",
                        "-p", "no:cacheprovider"], cwd=d, env=env, capture_output=True, text=True, timeout=900)
    lines = r.stdout.splitlines()
    summary = [ln for ln in lines if " passed" in ln or " failed" in ln or " error" in ln]
    failed = [ln.split("::")[-1] for ln in lines if ln.startswith("FAILED")]
    errored = [ln for ln in lines if ln.startswith("ERROR") or "errors during collection" in ln]
    return r.returncode, (summary[-1] if summary else r.stdout[-300:] + r.stderr[-300:]), failed, errored


SCRATCH.mkdir(parents=True, exist_ok=True)
base = fresh("base_unbroken")
code, summary, failed, errored = run_tests(base)
print(f"the unbroken copy: exit {code} | {summary}")
if code != 0 or failed or errored:
    print("NO VERDICT: the unbroken copy itself is not green. Nothing is caught until it is.")
    for ln in (failed + errored)[:8]:
        print(f"    {ln}")
    raise SystemExit(1)
caught = 0
every = ([(name, "scripts/writer_exp/printer.py", idea) for name, idea in MUTANTS.items()]
         + [(name, file, idea) for name, (file, idea) in TRAIN_MUTANTS.items()])
for name, file, wrong_idea in every:
    d = fresh(name)
    f = d / file
    edits = wrong_idea if isinstance(wrong_idea[0], tuple) else [wrong_idea]     # one line, or lines that belong together
    text = f.read_text()
    for start, new_line in edits:
        text = break_one_line(text, start, new_line)
    f.write_text(text)
    code, summary, failed, errored = run_tests(d)
    if failed:
        caught += 1
    print(f"{name}: exit {code} | {'CAUGHT' if failed else 'NOT CAUGHT'} | {summary}")
    for t in failed[:6]:
        print(f"    red: {t}")
    for ln in errored[:3]:
        print(f"    {ln}")
print(f"{caught} of {len(every)} caught")
