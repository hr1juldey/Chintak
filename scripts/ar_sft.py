"""Fair NORMAL baseline for the nib exam (2026-12-04, user challenge: "how can normal heads not work?").

The trunk's own LM head, LoRA-tuned the standard way on the SAME turns the nib trains on: next-token
prediction of the action text (`<tool_call>{json}</tool_call>` + <|im_end|>), loss on the action tokens
only, same locked split (exam episodes excluded, 1 in 10 turns by turn-id hash). The nib gets the trunk's
states; this arm gets gradients through the trunk. Served by `nib_server.py --mode trunk-sft`, judged by the
same harness and the same fail-to-pass tests, so the exam compares normal vs NCM on equal data.

    uv run python scripts/ar_sft.py                       # train (GPU must be free)
    uv run python scripts/ar_sft.py --exam                # held-out exam for this arm -> results/trunk_sft_exam.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src.lora import inject_lora, lora_state_dict, load_adapter  # noqa: E402
from src.nib_action import CHAT_END_ID  # noqa: E402
from src.nib_levels import _call_text, calls_equivalent  # noqa: E402
from src.tracking import study_run  # noqa: E402

R = ROOT / "runs" / "nib_night"
PY = "/home/riju279/.local/bin/uv run python"
JSON_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
HEAD_CAP = 3072                                             # most tokens the task statement may take


def trunk_dir() -> str:
    base = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-1.5B/snapshots"
    return str(next(p for p in base.iterdir() if p.is_dir()))


def parse_call(text: str) -> dict | None:
    m = JSON_CALL_RE.search(text)
    if not m:
        return None
    try:
        d = json.loads(m.group(1))
    except json.JSONDecodeError:
        return None
    return {"name": d.get("name"), "arguments": d.get("arguments") or {}}


def context_ids(tok, ctx: str, max_ctx: int, head_cap: int = HEAD_CAP) -> tuple[list[int], int]:
    """The prompt tokens within max_ctx: the task statement (system + first user turn) is always kept, oldest
    conversation turns are dropped first. Returns (ids, tokens dropped). Used in training AND in serving."""
    cut = ctx.find("<|im_start|>assistant")
    head, body = (ctx[:cut], ctx[cut:]) if cut >= 0 else (ctx, "")
    ids_head = tok(head, add_special_tokens=False).input_ids
    ids_body = tok(body, add_special_tokens=False).input_ids
    if len(ids_head) > head_cap:                     # keep the system+task opening and the end of the statement
        ids_head = ids_head[:400] + ids_head[-(head_cap - 400):]
    room = max(64, max_ctx - len(ids_head))
    dropped = max(0, len(ids_body) - room)
    if dropped:
        ids_body = ids_body[-room:]
    return ids_head + ids_body, dropped


def build_example(tok, t: dict, max_ctx: int, head_cap: int = HEAD_CAP) -> dict:
    """ids = context ; tgt = the action text + <|im_end|> (a turn without a tool call is the final "DONE")."""
    ids, dropped = context_ids(tok, t["context"], max_ctx, head_cap)
    txt = _call_text(t["call"]) if t.get("call") else "DONE"
    tgt = tok(txt, add_special_tokens=False).input_ids + [CHAT_END_ID]
    return {"ids": ids, "tgt": tgt, "dropped": dropped, "full_ctx": dropped + len(ids)}


def load_rows(tok, max_ctx: int, head_cap: int, limit: int | None = None) -> tuple[list, list, dict]:
    exam = {(json.loads(l)["repo"], json.loads(l)["pr"]) for l in open(R / "exam_episodes.jsonl") if l.strip()}
    raw = []
    for l in open(R / "turns.jsonl"):
        if l.strip():
            t = json.loads(l)
            if (t["repo"], t["pr"]) not in exam and (R / "states" / f"{t['turn_id']}.pt").exists():
                raw.append(t)
    raw.sort(key=lambda t: t["turn_id"])
    if limit:
        raw = raw[:limit]
    ex, val = [], []
    for i, t in enumerate(raw):
        ex.append(build_example(tok, t, max_ctx, head_cap))
        ex[-1].update(turn_id=t["turn_id"], call=t["call"])
        if int(hashlib.sha1(t["turn_id"].encode()).hexdigest(), 16) % 10 == 0:      # nib_train.Data's rule
            val.append(i)
        if (i + 1) % 2000 == 0:
            print(f"  tokenized {i + 1}/{len(raw)}", flush=True)
    tr = [i for i in range(len(ex)) if i not in set(val)]
    info = {"turns": len(ex), "train": len(tr), "n_val": len(val),
            "truncated_frac": sum(1 for e in ex if e["dropped"]) / max(1, len(ex)),
            "ctx_tokens_mean": sum(len(e["ids"]) for e in ex) / max(1, len(ex)),
            "tgt_tokens": sum(len(e["tgt"]) for e in ex),
            "tgt_tokens_train": sum(len(ex[i]["tgt"]) for i in tr)}
    return ex, tr, {**info, "val_idx": val}      # indices last: the count above must not shadow the list (2026-12-04 smoke crash)


def action_ce(model, ids: torch.Tensor, tgt: torch.Tensor, chunk: int = 256) -> torch.Tensor:
    """Mean CE over the action tokens; logits are materialised only for the positions that predict them."""
    n_ctx = ids.shape[1]
    tgt = tgt.reshape(-1)                                   # train/evaluate pass [1, T]; CE wants 1-D targets (2026-12-04 smoke)
    inp = torch.cat([ids, tgt[None, :-1]], dim=1)           # teacher forcing: position n_ctx-1+i predicts tgt[i] (2026-12-04:
    hs = model.model(input_ids=inp, use_cache=False).last_hidden_state[0, n_ctx - 1: n_ctx - 1 + tgt.shape[0]]   # without it only tgt[0] was trainable)
    return sum(F.cross_entropy(model.lm_head(hs[s:s + chunk]).float(), tgt[s:s + chunk], reduction="sum")
               for s in range(0, tgt.shape[0], chunk)) / tgt.shape[0]


@torch.no_grad()
def generate(model, tok, e: dict, max_ctx: int, max_new: int) -> dict:
    model.eval()
    ids = torch.tensor([e["ids"][-max_ctx:]], device=next(model.parameters()).device)
    out = model.generate(ids, max_new_tokens=max_new, do_sample=False, use_cache=True,
                         eos_token_id=[CHAT_END_ID], pad_token_id=CHAT_END_ID)
    gen = out[0, ids.shape[1]:]
    text = tok.decode(gen, skip_special_tokens=True)
    call = parse_call(text)
    return {"text": text, "call": call, "ended": bool(gen.numel() and gen[-1].item() == CHAT_END_ID),
            "n_tok": int(gen.shape[0])}


@torch.no_grad()                                     # validation keeps no graphs (2026-12-04 smoke: evaluation OOMed at 4096 ctx without it)
def evaluate(model, tok, ex, val, ce_idx, gen_idx, max_ctx, max_new) -> dict:
    model.eval()
    dev = next(model.parameters()).device
    ce = []
    for i in ce_idx:
        e = ex[i]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            c = action_ce(model, torch.tensor([e["ids"]], device=dev), torch.tensor([e["tgt"]], device=dev))
        ce.append(float(c))
    gens = [generate(model, tok, ex[i], max_ctx, max_new) for i in gen_idx]
    tool_ok = [bool(g["call"]) and g["call"].get("name") == ex[i]["call"]["name"] for g, i in zip(gens, gen_idx)]
    exact = [bool(g["call"]) and calls_equivalent(ex[i]["call"], g["call"]) for g, i in zip(gens, gen_idx)]
    res = {"val_ce": sum(ce) / len(ce), "val_ce_n": len(ce),
           "gen_parse": sum(1 for g in gens if g["call"]) / len(gens), "gen_tool": sum(tool_ok) / len(tool_ok),
           "gen_exact": sum(exact) / len(exact), "gen_end": sum(g["ended"] for g in gens) / len(gens),
           "gen_tok_mean": sum(g["n_tok"] for g in gens) / len(gens)}
    sample = next(((ex[i], g) for g, i in zip(gens, gen_idx) if not exact[gens.index(g)]), (ex[gen_idx[0]], gens[0]))
    res["sample"] = {"turn_id": sample[0]["turn_id"], "gold": json.dumps(sample[0]["call"])[:300],
                     "gen": sample[1]["text"][:300]}
    model.train()
    model.model.train()
    return res


def train(a) -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    dev = torch.device(a.device)
    dtype = torch.bfloat16 if a.dtype == "bf16" else torch.float32
    tok = AutoTokenizer.from_pretrained(trunk_dir())
    t0 = time.time()
    ex, tr, info = load_rows(tok, a.max_ctx, a.head_cap, a.max_turns)
    val = info.pop("val_idx")
    print(f"{json.dumps(info)} | tokenized in {time.time() - t0:.0f}s", flush=True)
    kw = {"dtype": dtype, "device_map": "cuda"} if dev.type == "cuda" else {"dtype": dtype}
    model = AutoModelForCausalLM.from_pretrained(trunk_dir(), **kw)
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    loras = inject_lora(model, a.r, a.alpha, a.dropout)
    params = [p for m in loras for p in m.parameters() if p.requires_grad]      # A and B only: the frozen base sits in the same modules
    n_train = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95))
    if a.resume and Path(a.resume).exists():
        ck = torch.load(a.resume, map_location="cpu")
        load_adapter(model, ck["sd"])
        print(f"resumed adapter from {a.resume} (step {ck.get('step')})", flush=True)
    model.to(dev)
    model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    model.model.train()
    ce_idx = val[: a.eval_turns]
    gen_idx = val[: a.gen_turns]
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    order = list(tr)
    random.shuffle(order)
    steps = a.steps or len(order) // a.accum
    rec = {"status": "running", "params_m": round(n_train / 1e6, 2), "lora_modules": len(loras), **info,
           "r": a.r, "alpha": a.alpha, "lr": a.lr, "accum": a.accum, "max_ctx": a.max_ctx, "seed": a.seed,
           "steps_planned": steps, "device": a.device}
    import mlflow
    name = a.run_name or f"train.ar-sft.seed{a.seed}"
    with study_run(a.study, name, arm="ar-sft", nib="none") as mrun:
        mlflow.log_params({k: v for k, v in rec.items() if isinstance(v, (int, float, str))})
        best, run_loss, n_loss, tok_count, t1 = float("inf"), 0.0, 0, 0, time.time()
        history = []
        oom = [0, 0]                                     # examples retried on a shorter context, examples skipped

        def one_step(e: dict):
            ids = torch.tensor([e["ids"]], device=dev)
            tgt = torch.tensor([e["tgt"]], device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                loss = action_ce(model, ids, tgt)
            (loss / a.accum).backward()
            return loss, ids.shape[1]

        for step in range(1, steps + 1):
            for _ in range(a.accum):
                if not order:
                    order = list(tr)
                    random.shuffle(order)
                e = ex[order.pop()]
                try:
                    loss, n_tok = one_step(e)
                except torch.OutOfMemoryError:           # longest actions on a 4096 context: retry on the last 2k tokens
                    opt.zero_grad(set_to_none=True)      # a backward that died mid-way may have added partial grads
                    torch.cuda.empty_cache()
                    oom[0] += 1
                    try:
                        loss, n_tok = one_step({**e, "ids": e["ids"][-2048:]})
                    except torch.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        oom[1] += 1
                        continue
                run_loss += float(loss)
                n_loss += 1
                tok_count += n_tok
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if step % a.log_every == 0:
                dt = time.time() - t1
                print(f"step {step}/{steps} loss {run_loss / max(1, n_loss):.4f} gn {float(gn):.2f} "
                      f"{tok_count / dt:.0f} tok/s elapsed {dt / 60:.1f} min", flush=True)
                mlflow.log_metric("train_loss", run_loss / max(1, n_loss), step=step)
                mlflow.log_metric("grad_norm", float(gn), step=step)
                mlflow.log_metric("tok_s", tok_count / dt, step=step)
                run_loss, n_loss = 0.0, 0
            if step % a.eval_every == 0 or step == steps:
                r = evaluate(model, tok, ex, val, ce_idx, gen_idx, a.max_ctx, a.max_new)
                history.append({"step": step, **{k: v for k, v in r.items() if k != "sample"}})
                print(f"  eval step {step}: " + " ".join(f"{k}={v:.3f}" for k, v in r.items() if isinstance(v, float))
                      + f"\n  sample gold {r['sample']['gold'][:160]!r}\n  sample gen  {r['sample']['gen'][:160]!r}", flush=True)
                mlflow.log_metrics({f"val_{k}": v for k, v in r.items() if isinstance(v, float)}, step=step)
                mlflow.log_dict(r["sample"], f"sample_step{step}.json")
                if r["val_ce"] < best:
                    best = r["val_ce"]
                    torch.save({"sd": lora_state_dict(model), "step": step, "val_ce": best,
                                "cfg": {"r": a.r, "alpha": a.alpha, "max_ctx": a.max_ctx}}, out_dir / "adapter.pt")
        torch.save({"sd": lora_state_dict(model), "step": steps, "val_ce": history[-1]["val_ce"],
                    "cfg": {"r": a.r, "alpha": a.alpha, "max_ctx": a.max_ctx}}, out_dir / "adapter_final.pt")
        rec.update({"status": "done", "steps": steps, "best_val_ce": best, "final": history[-1],
                    "history": history, "oom_retried": oom[0], "oom_skipped": oom[1],
                    "minutes": round((time.time() - t1) / 60, 1),
                    "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev.type == "cuda" else 0.0})
        mlflow.log_metrics({"best_val_ce": best, "minutes": rec["minutes"], "peak_mem_gb": rec["peak_mem_gb"]})
        mlflow.log_dict(rec, "receipt.json")
    Path(a.receipt).parent.mkdir(parents=True, exist_ok=True)
    Path(a.receipt).write_text(json.dumps(rec, indent=1))
    print(f"AR_SFT_DONE {json.dumps({k: v for k, v in rec.items() if k != 'history'})}", flush=True)
    return rec


def exam() -> dict:
    """The held-out 23 episodes for this arm, same runner arguments as the chain's base arm."""
    adapter = R / "ar-sft" / "adapter.pt"
    if not adapter.exists():
        raise SystemExit(f"no adapter at {adapter}")
    ledger = ROOT / "results" / "trunk_sft_exam.jsonl"
    common = "--only-described --rps 4 --limit 100 --only-list runs/nib_night/exam_episodes.jsonl --timeout-ms 600000"
    srv = f"{PY} scripts/nib_server.py --mode trunk-sft --adapter {adapter} --port 8766"
    runner = (f"{PY} scripts/gym_corpus_run.py --model trunk-sft --base-url http://127.0.0.1:8766/v1 {common} "
              f"--out {ledger} --usage-file runs/nib_night/usage_sft.json")
    subprocess.call("tmux kill-session -t sft_srv", shell=True)
    subprocess.call(f'tmux new-session -d -s sft_srv "{srv}"', shell=True)
    for _ in range(120):
        if subprocess.call("curl -s -o /dev/null --max-time 2 http://127.0.0.1:8766/v1/models", shell=True) == 0:
            break
        time.sleep(5)
    rc = subprocess.call(f"{runner} > {R / 'logs' / 'exam_ar-sft.log'} 2>&1", shell=True, cwd=ROOT)
    subprocess.call("tmux kill-session -t sft_srv", shell=True)          # never leave a server on the GPU
    rows = [json.loads(l) for l in open(ledger) if l.strip()] if ledger.exists() else []
    tools = [t for r in rows for t in (r.get("tool_calls") or [])]
    s = {"status": "done", "rc": rc, "rows": len(rows), "pass": sum(1 for r in rows if r.get("f2p_pass")),
         "parse_ok": sum(1 for r in rows if r.get("parse_ok")),
         "turns_mean": (sum((r.get("turns") or 0) for r in rows) / len(rows)) if rows else 0,
         "tool_calls": len(tools), "edits": tools.count("edit")}
    (R / "receipts" / "exam_ar-sft.json").write_text(json.dumps(s, indent=1))
    import mlflow
    exam_set = hashlib.sha1((R / "exam_episodes.jsonl").read_bytes()).hexdigest()[:8]
    with study_run("exam", f"exam.trunk-sft.heldout{len(exam_list())}", stage="exam", arm="sft_srv",
                   nib="trunk-sft", exam_set=exam_set) as mrun:
        for k, v in s.items():
            if isinstance(v, (int, float)):
                mlflow.log_metric(k, v)
        mlflow.log_dict(s, "receipt.json")
    print(f"AR_SFT_EXAM_DONE {json.dumps(s)}", flush=True)
    return s


def exam_list() -> list:
    return [json.loads(l) for l in open(R / "exam_episodes.jsonl") if l.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--steps", type=int, default=0, help="0 = one pass over the training turns")
    ap.add_argument("--max-ctx", type=int, default=4096)
    ap.add_argument("--head-cap", type=int, default=HEAD_CAP)
    ap.add_argument("--max-turns", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--eval-turns", type=int, default=96)
    ap.add_argument("--gen-turns", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--resume", default="")
    ap.add_argument("--study", default="train", help="MLflow study (use 'smoke' for dry runs, never 'train')")
    ap.add_argument("--run-name", default="")
    ap.add_argument("--out-dir", default=str(R / "ar-sft"))
    ap.add_argument("--receipt", default=str(R / "receipts" / "ar-sft.json"))
    ap.add_argument("--exam", action="store_true", help="run the held-out exam for this arm instead of training")
    a = ap.parse_args()
    exam() if a.exam else train(a)


if __name__ == "__main__":
    main()
