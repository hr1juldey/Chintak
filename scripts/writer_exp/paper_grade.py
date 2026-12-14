"""The model's grade of a spelled hole (the owner, 15 December 2026: "Okay do it. Do it like that").

THE SHAPE, as he ruled it. A SEPARATE caller beside the run: the trainer never talks to the network, its law. The
exam writes what it spells (exams/step_*.pt: the spelled hole, the true hole, the page, [48, 256] and [48, 1024]);
this reads those files, asks GLM-5.3-Flash ONE bare question a hole, and writes grades.jsonl beside the run. Never
an agent: an agent's scaffold is ten to twenty times the tokens of the bare prompt. The calls come at the exam's
cadence (an exam every 50 updates of 256 pages: hours apart), so the whole thing is cents: about 79,000 tokens in
and 4,000 out an exam, about a cent and a half at list price.

THE CURFEW (the owner's credits law): no calls from 12:00 to 18:00 IST on ordinary days, when the API is billed
three to five times; the queue waits and is graded after. A SPEND CAP an invocation, in dollars. THE KEY: GLM_API_KEY
from the environment, else from ~/.hermes/.env; it is never printed, never written, never in an error.

WHAT THE MODEL SEES that ROUGE-L cannot: whether the spelling parses as code in the page's language, whether it
fits the page's names, indentation and purpose, and how good it is as a filling, 0 to 10. The calibration grades
the TRUTH as if spelled: the paper's Data row for this judge too; the truth should score high, or the judge is
not to be trusted. A deterministic parse floor (tree-sitter) is not built: its saving would be a cent an exam.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
IST = timezone(timedelta(hours=5, minutes=30))
PRICE_IN, PRICE_OUT = 0.15e-6, 0.50e-6             # dollars a token, GLM-5.3-Flash at list (docs.z.ai, 15 Dec 2026)
ENDPOINT = "https://api.z.ai/api/paas/v4"          # the general API, paid per token; not the subscription's coding endpoint
MODEL = "glm-5.3-flash"
MARK = "<<<HOLE>>>"
RUBRIC = (
    "You grade one hole in one page of code. You are given the page with the hole cut out and marked " + MARK + ", "
    "then PRINTER'S SPELLING (what a small model wrote for the hole) and then THE TRUTH (the real hole). Judge the "
    "spelling alone: does it parse as code in the page's language; does it fit the page's names, indentation and "
    "purpose; and how good is it as a filling of the hole, 10 being as good as the truth and 0 being noise. "
    'Answer with ONE JSON object and nothing else: {"valid_code": 0 or 1, "fits": 0 or 1, "score": 0 to 10, '
    '"why": "one short sentence"}'
)


class NoKey(RuntimeError):
    pass


# ---------- the answer ----------

def _bit(v) -> int | None:
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float)) and v in (0, 1):
        return int(v)
    return None


def parse_grade(text: str) -> dict | None:
    """The first JSON object in the answer, checked: both bits 0 or 1, the score a number from 0 to 10. Anything
    else is None: a grade is never guessed."""
    if not text:
        return None
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b <= a:
        return None
    try:
        g = json.loads(text[a:b + 1])
    except ValueError:
        return None
    if not isinstance(g, dict):
        return None
    valid, fits, score = _bit(g.get("valid_code")), _bit(g.get("fits")), g.get("score")
    if valid is None or fits is None or isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 10:
        return None
    return {"valid_code": valid, "fits": fits, "score": int(score) if float(score).is_integer() else float(score),
            "why": str(g.get("why", ""))[:300]}


# ---------- the curfew and the money ----------

def in_curfew(now: datetime) -> bool:
    """Noon to six IST, Monday to Friday. Saturday and Sunday have no curfew (the owner, 13 Dec)."""
    t = now.astimezone(IST)
    return t.weekday() < 5 and 12 <= t.hour < 18


def cost(tokens_in: int, tokens_out: int, price: tuple[float, float] = (PRICE_IN, PRICE_OUT)) -> float:
    return round(tokens_in * price[0] + tokens_out * price[1], 6)


# ---------- the key ----------

def load_key(env_file: Path = Path.home() / ".hermes" / ".env") -> str:
    key = (os.environ.get("GLM_API_KEY") or "").strip()
    if key:
        return key
    if env_file.is_file():
        for line in env_file.read_text().splitlines():
            m = re.match(r'^(?:export\s+)?GLM_API_KEY\s*=\s*(.+?)\s*$', line)
            if m:
                return m.group(1).strip().strip('"').strip("'")
    raise NoKey(f"no GLM_API_KEY in the environment nor in {env_file}")


# ---------- the ledger ----------

def read_grades(run: Path) -> list[dict]:
    f = Path(run) / "grades.jsonl"
    if not f.is_file():
        return []
    out = []
    for line in f.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def write_grades(run: Path, rows: list[dict]) -> None:
    if not rows:
        return
    f = Path(run) / "grades.jsonl"
    with f.open("a") as h:
        for r in rows:
            h.write(json.dumps(r) + "\n")


def graded_steps(run: Path, calibrate: bool = False) -> set[int]:
    return {int(r["step"]) for r in read_grades(run)
            if r.get("complete") and bool(r.get("calibration")) == calibrate}


def exam_steps(run: Path) -> list[int]:
    d = Path(run) / "exams"
    steps = []
    for f in d.glob("step_*.pt") if d.is_dir() else []:
        try:
            steps.append(int(f.stem.split("_")[1]))
        except ValueError:
            continue
    return sorted(steps)


# ---------- one exam ----------

def user_prompt(page: str, spelled: str, truth: str) -> str:
    return (f"PAGE WITH THE HOLE CUT:\n{page}\n\nPRINTER'S SPELLING:\n{spelled}\n\nTHE TRUTH:\n{truth}\n\n"
            "One JSON object only.")


def page_text(page: list[int], a: int, length: int, tokenizer) -> str:
    """The page with its hole cut out and marked; an empty page when the exam kept none."""
    if not page:
        return "(the page was not kept)"
    before = tokenizer.batch_decode([page[:a]], skip_special_tokens=True)[0] if a > 0 else ""
    after = tokenizer.batch_decode([page[a + length:]], skip_special_tokens=True)[0] if len(page) > a + length else ""
    return before + "\n" + MARK + "\n" + after


def grade_exam(run: Path, step: int, client, tokenizer, calibrate: bool = False, price: tuple[float, float] = (PRICE_IN, PRICE_OUT),
               max_dollars: float = 1.0) -> dict | None:
    """Grades every hole of one exam with one bare question each; None when the step is already in the ledger.
    `client(system, user)` returns (the answer's text, {"prompt_tokens", "completion_tokens"}). Stops at the cap:
    what was spent is written as incomplete and the step stays ungraded."""
    run = Path(run)
    if step in graded_steps(run, calibrate):
        return None
    f = run / "exams" / f"step_{step:09d}.pt"
    if not f.is_file():
        return None
    ex = torch.load(f, map_location="cpu", weights_only=True)
    spelled, truth = ex["spelled"], ex["truth"]
    if spelled.shape != truth.shape or spelled.dim() != 2:
        raise ValueError(f"{f.name}: the spelled and the true hole must have the same shape, got {tuple(spelled.shape)} "
                         f"and {tuple(truth.shape)}")
    page, a = ex.get("page"), int(ex.get("a", 384))
    rows, valid, fits, scores, unparsable = [], 0, 0, [], 0
    t_in = t_out = 0
    capped = False
    for i in range(spelled.shape[0]):
        s_txt = tokenizer.batch_decode([(truth if calibrate else spelled)[i].tolist()], skip_special_tokens=True)[0]
        t_txt = tokenizer.batch_decode([truth[i].tolist()], skip_special_tokens=True)[0]
        p_txt = page_text(page[i].tolist() if page is not None else [], a, spelled.shape[1], tokenizer)
        try:
            content, usage = client(RUBRIC, user_prompt(p_txt, s_txt, t_txt))
        except Exception as e:                                   # a hole that could not be asked is said, not fatal
            content, usage = f"(not asked: {type(e).__name__}: {e})"[:300], {}
        t_in += int(usage.get("prompt_tokens", 0) or 0)
        t_out += int(usage.get("completion_tokens", 0) or 0)
        g = parse_grade(content)
        if g is None:
            unparsable += 1
            g = {"valid_code": 0, "fits": 0, "score": 0, "why": content[:300] if content else "no answer"}
            scored = False
        else:
            scored = True
            valid += g["valid_code"]
            fits += g["fits"]
            scores.append(g["score"])
        rows.append({"step": step, "hole": i, "calibration": calibrate, "scored": scored, **g,
                     "tokens_in": int(usage.get("prompt_tokens", 0) or 0), "tokens_out": int(usage.get("completion_tokens", 0) or 0),
                     "dollars": cost(int(usage.get("prompt_tokens", 0) or 0), int(usage.get("completion_tokens", 0) or 0), price)})
        if cost(t_in, t_out, price) > max_dollars and i + 1 < spelled.shape[0]:
            capped = True
            break
    for r in rows:
        r["complete"] = not capped
    write_grades(run, rows)
    return {"step": step, "holes": len(rows), "valid_code": valid, "fits": fits, "unparsable": unparsable,
            "score_mean": (sum(scores) / len(scores)) if scores else None, "tokens_in": t_in, "tokens_out": t_out,
            "dollars": cost(t_in, t_out, price), "calibration": calibrate, "capped": capped}


# ---------- the real client ----------

def real_client(key: str, base_url: str = ENDPOINT, model: str = MODEL, tries: int = 3):
    import requests

    def ask(system: str, user: str) -> tuple[str, dict]:
        body = {"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "temperature": 0, "max_tokens": 400, "reasoning_effort": "low"}
        last = "no attempt"
        for n in range(tries):
            try:
                r = requests.post(f"{base_url}/chat/completions", json=body, timeout=120,
                                  headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
                if r.status_code == 200:
                    data = r.json()
                    return data["choices"][0]["message"]["content"] or "", data.get("usage", {})
                last = f"HTTP {r.status_code}: {str(r.json().get('error', {}).get('message', r.text))[:200]}" if r.headers.get("content-type", "").startswith("application/json") else f"HTTP {r.status_code}"
                if r.status_code in (401, 403, 404, 400):
                    break                                            # asking again will not change the answer
            except Exception as e:
                last = f"{type(e).__name__}: {e}"[:200]
            time.sleep(5 * (n + 1))
        raise RuntimeError(last)

    return ask


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="The model's grade of a spelled hole: a separate caller beside the run.")
    p.add_argument("--run", default=str(ROOT / "runs" / "printer" / "paper_recipe"))
    p.add_argument("--base-url", default=ENDPOINT)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--tokenizer", default="Qwen/Qwen2.5-Coder-1.5B")
    p.add_argument("--calibrate", action="store_true", help="grade the TRUTH as if spelled: the Data row of this judge")
    p.add_argument("--max-dollars", type=float, default=1.0, help="the most one invocation may spend")
    p.add_argument("--limit", type=int, default=4, help="the most exams one invocation grades")
    p.add_argument("--dry-run", action="store_true", help="say what would be graded and its tokens; ask nothing")
    a = p.parse_args(argv)
    run = Path(a.run)
    todo = [s for s in exam_steps(run) if s not in graded_steps(run, a.calibrate)][:a.limit]
    if not todo:
        return 0                                                 # nothing to grade: silent
    if a.dry_run:
        print(f"would grade {len(todo)} exam(s) at steps {todo} ({'the TRUTH' if a.calibrate else 'the spelling'}); "
              f"about {1600 * 48 * len(todo)} tokens in, {80 * 48 * len(todo)} out, about ${0.014 * len(todo):.2f}")
        return 0
    if in_curfew(datetime.now(IST)):
        return 0                                                 # the curfew: the queue waits, silently
    import os
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    try:
        client = real_client(load_key(), a.base_url, a.model)
    except NoKey as e:
        print(f"THE MODEL'S GRADE: {e}")
        return 2
    spent = 0.0
    for step in todo:
        s = grade_exam(run, step, client, tok, calibrate=a.calibrate, max_dollars=max(0.0, a.max_dollars - spent))
        if s is None:
            continue
        spent += s["dollars"]
        what = "the TRUTH graded (calibration)" if a.calibrate else "the spelling graded"
        print(f"PAPER RECIPE, update {step}, {what}: score {s['score_mean'] if s['score_mean'] is not None else 'none'} of 10 over "
              f"{s['holes']} holes; parses {s['valid_code']}, fits {s['fits']}, unreadable {s['unparsable']}; "
              f"{s['tokens_in']} tokens in, {s['tokens_out']} out, ${s['dollars']:.4f}"
              + ("; STOPPED at the spend cap" if s["capped"] else ""))
        if s["capped"]:
            break
    return 0


if __name__ == "__main__":
    sys.exit(main())
