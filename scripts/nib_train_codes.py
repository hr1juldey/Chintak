"""Train the nib with the codebook text levels ("codes v1", 2026-12-04).

Same data, split, cached trunk states, batching, schedule and early stop as scripts/nib_train.py. One change:
levels 3-4 (old text, new text / command) are codec_v1 SYMBOLS (src/nib_codes.py), emitted by a small code
classifier and written back to words by the codec's Stack-trained decoder. Levels 1-2 (tool, path) stay trunk
tokens with the cosine head.

Every eval also DECODES a few validation turns freely (own prefix, through the codec) and prints them: the
number teacher-forced accuracy cannot give (F29).

    uv run python scripts/nib_train_codes.py --layers 4 --steps 1200 --name nib-cs.seed0     # probe
    uv run python scripts/nib_train_codes.py --layers 16 --steps 6000 --name nib-cl.seed0    # the real run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src.nib_action import END_ID  # noqa: E402
from src.nib_codes import CODE_LEVELS, CODEBOOK, END_C, N_CODE, NW0, TAIL0, V_CODE, Codec, make_inputs, symbols_to_codes  # noqa: E402
from src.nib_model import Nib, NibConfig  # noqa: E402
from src.tracking import study_run  # noqa: E402

R = ROOT / "runs" / "nib_night"
END_W = 0.2
CHUNK = 384
CODE_W = torch.tensor([1.0, 1.0, 0.7, 0.5, 0.3, 0.2, 0.1, 0.1, 0.05])   # loss weight per NCM level (0 = coarsest)


class Data:
    def __init__(self, r: Path = R):
        self.r = r
        tg = torch.load(r / "code_targets.pt")
        self.rows = []
        for tid, t in tg.items():
            f = r / "states" / f"{tid}.pt"
            if f.exists():
                self.rows.append((tid, t["sym"], t["lvl"], f, t.get("tool")))
        self.rows.sort(key=lambda x: x[0])
        bad = [tid for tid, t in tg.items() if not ((t["lvl"] == 1).any() and (t["lvl"] == 2).any())]
        if bad:                                       # a targets build without the tool/path levels must never train
            raise SystemExit(f"code_targets.pt lacks tool/path levels in {len(bad)} turns; rebuild with scripts/nib_codes_targets.py")
        self.split()

    def split(self):
        """Locked 1-in-10 validation split by turn-id hash (same rule as scripts/nib_train.py)."""
        self.val = [i for i, x in enumerate(self.rows) if int(hashlib.sha1(x[0].encode()).hexdigest(), 16) % 10 == 0]
        vs = set(self.val)
        self.tr = [i for i in range(len(self.rows)) if i not in vs]


def collate(data: Data, idx: list[int], device, corrupt_max: float | None = None):
    rows = [data.rows[i] for i in idx]
    T = max(int(r[1].shape[0]) for r in rows)
    B = len(rows)
    inp = torch.full((B, T), END_ID, dtype=torch.long)
    tgt = torch.full((B, T), -100, dtype=torch.long)
    lvl = torch.zeros((B, T), dtype=torch.long)
    for b, (_, sym, l, _, _) in enumerate(rows):
        n = sym.shape[0]
        tgt[b, :n] = sym
        lvl[b, :n] = l
        inp[b, :n] = make_inputs(sym, l, END_ID)
        if corrupt_max is not None:                         # NCM conditioning corruption: random codes in, clean labels
            rate = random.random() * corrupt_max
            m = (l >= CODE_LEVELS[0]) & (inp[b, :n] < N_CODE)
            hit = m & (torch.rand(n) < rate)
            if hit.any():
                k = inp[b, :n][hit] // CODEBOOK
                inp[b, :n][hit] = k * CODEBOOK + torch.randint(0, CODEBOOK, (int(hit.sum()),))
    st = [torch.load(r[3])["states"].float() for r in rows]
    S = max(s.shape[0] for s in st)
    states = torch.zeros((B, S, st[0].shape[1]))
    pad = torch.ones((B, S), dtype=torch.bool)
    for b, s in enumerate(st):
        states[b, :s.shape[0]] = s
        pad[b, :s.shape[0]] = False
    return (inp.to(device), tgt.to(device), lvl.to(device), states.to(device), pad.to(device))


def forward_loss(nib: Nib, inp, tgt, lvl, st, sp, need_metrics: bool = False, tok_w: float = 1.0, fine_w: float = 1.0):
    """Level-group-mean CE. Token positions go through the cosine head, code positions through the code head."""
    B, T = inp.shape
    h = nib.encode(inp, lvl, st, sp)
    flat_h = h.reshape(-1, h.shape[-1])
    flat_t = tgt.reshape(-1)
    flat_l = lvl.reshape(-1)
    pos = (flat_t != -100).nonzero().squeeze(-1)
    n = pos.numel()
    loss_vec = torch.zeros(n, device=h.device)
    top = torch.zeros(n, dtype=torch.bool, device=h.device)
    is_code = flat_l[pos] >= CODE_LEVELS[0]
    slots = nib.pos_raw(lvl).reshape(-1)[pos] if nib.c.n_code > 0 else None      # raw slot in level (grammar)
    for mask, is_tok in ((~is_code, True), (is_code, False)):
        sel = pos[mask]
        sub = mask.nonzero().squeeze(-1)
        for s in range(0, sel.numel(), CHUNK):
            if is_tok:
                lg = checkpoint(nib.head, flat_h[sel[s:s + CHUNK]], use_reentrant=False)
            else:
                lg = checkpoint(nib.code_head, flat_h[sel[s:s + CHUNK]], slots[mask][s:s + CHUNK], use_reentrant=False)
            lse = torch.log_softmax(lg, -1)
            loss_vec = loss_vec.index_copy(0, sub[s:s + CHUNK], -lse.gather(1, flat_t[sel[s:s + CHUNK], None]).squeeze(1))
            if need_metrics:
                top = top.index_copy(0, sub[s:s + CHUNK], lg.argmax(-1) == flat_t[sel[s:s + CHUNK]])
    lev = flat_l[pos]
    t_pos = flat_t[pos]
    w = torch.ones(n, device=h.device)
    w[lev <= 2] = tok_w
    is_end = (t_pos == END_ID) | (t_pos == END_C)
    w[(lev >= 2) & is_end] = END_W
    code_t = t_pos < N_CODE
    if code_t.any():                                       # coarse codes carry the text; fine ones are near-unpredictable
        cw = CODE_W.to(h.device).clone()
        cw[5:] *= fine_w
        w[code_t] = cw[t_pos[code_t] // CODEBOOK]
    per_level = {}
    for k in (1, 2, 3, 4):
        m = lev == k
        if m.any():
            per_level[k] = (loss_vec[m] * w[m]).sum() / w[m].sum()
    loss = torch.stack(list(per_level.values())).mean()
    metrics = {}
    if need_metrics:
        for k in (1, 2, 3, 4):
            m = lev == k
            if m.any():
                metrics[f"top1_l{k}"] = float(top[m].float().mean())
                metrics[f"ce_l{k}"] = float(loss_vec[m].detach().mean())
        for k, name in ((3, "old"), (4, "new")):
            m = (lev == k) & (t_pos < N_CODE)
            mh = (lev == k) & (t_pos >= NW0) & (t_pos < END_C)
            if m.any():
                metrics[f"code_top1_{name}"] = float(top[m].float().mean())
            if mh.any():
                metrics[f"header_top1_{name}"] = float(top[mh].float().mean())
            for gname, lo, hi in (("coarse", 0, 3), ("fine", 6, 9)):
                mg = (lev == k) & (t_pos >= lo * CODEBOOK) & (t_pos < hi * CODEBOOK)
                if mg.any():
                    metrics[f"{gname}_top1_{name}"] = float(top[mg].float().mean())
        metrics["ce"] = float(loss.detach())
    return loss, metrics


def batches(data: Data, order: list[int], tokens: int, pad: int, bs: int):
    """Token-budgeted batches over length-sorted chunks (same idea as nib_train.py)."""
    for s in range(0, len(order), 512):
        chunk = sorted(order[s:s + 512], key=lambda i: data.rows[i][1].shape[0])
        cur = []
        for i in chunk:
            t = int(data.rows[i][1].shape[0])
            if cur and (len(cur) >= bs or (len(cur) + 1) * max(t, int(data.rows[cur[-1]][1].shape[0])) > tokens or t > pad):
                yield cur
                cur = []
            if t > pad:
                continue
            cur.append(i)
        if cur:
            yield cur


@torch.no_grad()
def free_run(nib: Nib, states: torch.Tensor, tok, codec: Codec, max_symbols: int = 1400) -> dict:
    """Decode one action from the nib's own prefix; write the text levels back through the codec."""
    nib.eval()
    seq, lvls, level = [END_ID], [1], 1
    cache = nib.new_cache(states, None)                       # KV cache: O(T) per symbol (same maths as encode)
    for _ in range(max_symbols):
        hc = nib.step(torch.tensor([[seq[-1]]], device=states.device), torch.tensor([[level]], device=states.device), cache)[0, 0]
        if level < CODE_LEVELS[0]:
            nxt = int(nib.head(hc[None])[0].argmax())
            if nxt == END_ID:
                level += 1
                nxt = END_C if level >= CODE_LEVELS[0] else END_ID       # input mapping (see make_inputs)
        else:
            nxt = int(nib.code_head(hc[None], cache["slot"])[0].argmax())
            if nxt == END_C:
                level += 1
                if level > 4:
                    seq.append(nxt)
                    break
        seq.append(nxt)
        lvls.append(level)
    parts = {1: [], 2: [], 3: [], 4: []}
    for s_, l_ in zip(seq[1:], lvls[1:]):
        parts[l_].append(s_)
    out = {"tool": tok.decode([x for x in parts[1] if x != END_ID]).strip(),
           "path": tok.decode([x for x in parts[2] if x != END_ID and x != END_C]).strip(), "complete": level > 4}
    for k, name in ((3, "old"), (4, "new")):
        sym = [x for x in parts[k] if x != END_C]
        ok = len(sym) >= 2 and sym[0] >= NW0 and sym[1] >= TAIL0 and sym[1] < END_C
        nw = sym[0] - NW0 + 1 if ok else 0
        if ok and len(sym) >= 2 + 200 * nw:
            codes, tail = symbols_to_codes(sym[:2 + 200 * nw] + [END_C])
            out[name] = codec.decode_codes(codes, tail) if nw else ""
        else:
            out[name] = None
    nib.train()
    return out


def evaluate(nib, data, device, tok, codec, max_n=300, free_idx=(), free_max=1400):
    nib.eval()
    idx = data.val if len(data.val) <= max_n else random.sample(data.val, max_n)
    agg, n = {}, 0
    with torch.no_grad():
        for s in range(0, len(idx), 4):
            inp, tgt, lvl, st, sp = collate(data, idx[s:s + 4], device)
            _, m = forward_loss(nib, inp, tgt, lvl, st, sp, need_metrics=True)
            for k, v in m.items():
                agg[k] = agg.get(k, 0.0) + v
            n += 1
    out = {k: v / max(1, n) for k, v in agg.items()}
    out["free"] = []
    for i in free_idx:
        tid, sym, lvl_t, f, tool = data.rows[i]
        st = torch.load(f)["states"].float()[None].to(device)
        o = free_run(nib, st, tok, codec, free_max)
        gold = {"tool": tool}
        out["free"].append({"turn_id": tid, "gold_tool": tool, **{k: (v if isinstance(v, (bool, str)) or v is None else str(v)) for k, v in o.items()}})
    nib.train()
    return out


def lr_at(step, lr, floor, warmup, total):
    if step < warmup:
        return lr * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return floor + 0.5 * (lr - floor) * (1 + math.cos(math.pi * min(1.0, p)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=3072)
    ap.add_argument("--pad", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr-floor", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-turns", type=int, default=300)
    ap.add_argument("--n-free", type=int, default=3)
    ap.add_argument("--free-max", type=int, default=1400, help="max symbols a free-running sample may emit")
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--no-corrupt", action="store_true")
    ap.add_argument("--corrupt-max", type=float, default=0.3, help="NCM conditioning corruption rate ~ U(0, corrupt_max) per sample")
    ap.add_argument("--clip", type=float, default=1.0, help="global grad-norm clip")
    ap.add_argument("--tok-w", type=float, default=1.0, help="loss weight multiplier for the tool/path positions")
    ap.add_argument("--fine-w", type=float, default=1.0, help="multiplier on the loss weight of NCM levels 5-8")
    ap.add_argument("--name", default="nib-cs.seed0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="")
    ap.add_argument("--resume", default="")
    ap.add_argument("--study", default="train")
    ap.add_argument("--max-turns", type=int, default=0, help="smoke tests only")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    dev = torch.device(a.device)
    out = Path(a.out or (R / a.name))
    out.mkdir(parents=True, exist_ok=True)
    from transformers import AutoTokenizer
    from scripts.nib_train import load_table, trunk_dir
    tok = AutoTokenizer.from_pretrained(trunk_dir())
    codec = Codec(a.device if a.device == "cuda" else "cpu")
    data = Data()
    if a.max_turns:
        data.rows = data.rows[:a.max_turns]
        data.split()
    dropped = sum(1 for i in data.tr if int(data.rows[i][1].shape[0]) > a.pad)
    c = NibConfig(n_layers=a.layers, n_code=V_CODE, n_pos=200, max_action=2048)
    nib = Nib(c, load_table()).to(dev)
    n_params = sum(p.numel() for p in nib.parameters())
    opt = torch.optim.AdamW(nib.parameters(), lr=a.lr, weight_decay=0.1)
    step, best, bad = 0, float("inf"), 0
    if a.resume and Path(a.resume).exists():
        ck = torch.load(a.resume, map_location=dev)
        nib.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, best = ck["step"], ck["best"]
        print(f"resumed from {a.resume} at step {step} (best {best:.4f})", flush=True)
    nib.train()
    lens = sorted((int(data.rows[i][1].shape[0]), i) for i in data.val)
    free_idx = [lens[min(len(lens) - 1, int(len(lens) * q))][1] for q in (0.2, 0.5, 0.8)][:a.n_free]
    print(f"{len(data.rows)} turns ({len(data.tr)} train / {len(data.val)} val, {dropped} train turns longer than pad={a.pad} skipped) | "
          f"nib {n_params / 1e6:.1f}M params, {a.layers} layers, {V_CODE} code symbols | "
          f"free-run samples at symbol lengths {[int(data.rows[i][1].shape[0]) for i in free_idx]}", flush=True)
    import mlflow
    history = []
    t0 = time.time()
    with study_run(a.study, f"train.{a.name}", arm="nib-codes", nib=a.name, layers=str(a.layers)) as mrun:
        mlflow.log_params({"layers": a.layers, "params_m": round(n_params / 1e6, 2), "steps": a.steps, "lr": a.lr, "tokens": a.tokens,
                           "pad": a.pad, "n_code": V_CODE, "corrupt": not a.no_corrupt, "train_turns": len(data.tr), "seed": a.seed})
        order = list(data.tr)
        random.shuffle(order)
        gen = batches(data, order, a.tokens, a.pad, a.bs)
        run_loss, n_loss = 0.0, 0
        while step < a.steps:
            try:
                idx = next(gen)
            except StopIteration:
                order = list(data.tr)
                random.shuffle(order)
                gen = batches(data, order, a.tokens, a.pad, a.bs)
                idx = next(gen)
            lr = lr_at(step, a.lr, a.lr_floor, a.warmup, a.steps)
            for g in opt.param_groups:
                g["lr"] = lr
            inp, tgt, lvl, st, sp = collate(data, idx, dev, corrupt_max=None if a.no_corrupt else a.corrupt_max)
            loss, m = forward_loss(nib, inp, tgt, lvl, st, sp, need_metrics=True, tok_w=a.tok_w, fine_w=a.fine_w)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(nib.parameters(), a.clip)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            run_loss += float(loss)
            n_loss += 1
            if step % 20 == 0:
                print(f"step {step}/{a.steps} loss {run_loss / n_loss:.4f} l1 {m.get('top1_l1', 0):.3f} code {m.get('code_top1_new', 0):.3f} "
                      f"gn {float(gn):.2f} lr {lr:.2e} {step / (time.time() - t0):.2f} it/s", flush=True)
                run_loss, n_loss = 0.0, 0
            if step % a.eval_every == 0 or step == a.steps:
                r = evaluate(nib, data, dev, tok, codec, a.eval_turns, free_idx, a.free_max)
                rec = {k: round(v, 4) for k, v in r.items() if k != "free"}
                history.append({"step": step, **rec})
                print(f"eval step {step} {json.dumps(rec)}", flush=True)
                for fr in r["free"]:
                    print(f"  free {fr['turn_id']} gold_tool={fr['gold_tool']} tool={fr['tool']!r} path={fr['path']!r} complete={fr['complete']}\n"
                          f"    old: {str(fr['old'])[:200]!r}\n    new: {str(fr['new'])[:200]!r}", flush=True)
                mlflow.log_metrics({f"val_{k}": v for k, v in rec.items()}, step=step)
                mlflow.log_dict(r["free"], f"free_step{step}.json")
                if best - r["ce"] >= 2e-3:
                    best, bad = r["ce"], 0
                else:
                    bad += 1
                torch.save({"model": nib.state_dict(), "opt": opt.state_dict(), "step": step, "best": best, "cfg": asdict(c)}, out / "ckpt.pt")
                if bad >= a.patience:
                    print("early stop: no val improvement", flush=True)
                    break
        final = evaluate(nib, data, dev, tok, codec, a.eval_turns, free_idx, a.free_max)
        torch.save({"model": nib.state_dict(), "step": step, "best": best, "cfg": asdict(c)}, out / "ckpt_final.pt")
        rec = {"status": "done", "layers": a.layers, "params_m": round(n_params / 1e6, 2), "steps_run": step, "best_val_ce": round(best, 4),
               "train_turns": len(data.tr), "val_turns": len(data.val), "secs": round(time.time() - t0, 1),
               **{k: round(v, 4) for k, v in final.items() if k != "free"}, "history": history,
               "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev.type == "cuda" else 0.0}
        mlflow.log_metrics({"best_val_ce": best, "minutes": rec["secs"] / 60, "peak_mem_gb": rec["peak_mem_gb"]})
        mlflow.log_dict(rec, "receipt.json")
    (R / "receipts").mkdir(exist_ok=True)
    (R / "receipts" / f"train.{a.name}.json").write_text(json.dumps(rec, indent=1))
    print(f"NIB_CODES_TRAIN_DONE {json.dumps({k: v for k, v in rec.items() if k != 'history'})}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
