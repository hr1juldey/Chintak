"""Train the CODE DECODER on top of the frozen token nib ("codes v1", split form, 2026-12-04).

Tool and path come from last night's token nib (nib-L, frozen: cosine head over the trunk table). The text
levels (old text, new text / command) are codec_v1 SYMBOLS written by a separate transformer (CodeDecoder)
that cross-attends to the trunk states plus the nib's closing path state. Only the decoder is trained here.
Why split: one joint model over all four levels fell back to the marginal tool within 400 steps (two attempts,
logs train.nib-cl.seed0.attempt{1,2,3}.log).

    uv run python scripts/nib_train_cd.py --layers 6 --steps 6000 --name cd-l6.seed0
"""
from __future__ import annotations

import argparse
import hashlib
import json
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
from src.nib_codes import CODEBOOK, CODE_LEVELS, END_C, N_CODE, NW0, TAIL0, V_CODE, Codec, make_inputs  # noqa: E402
from src.nib_model import CodeDecoder, Nib, NibConfig, pos_raw  # noqa: E402
from src.tracking import study_run  # noqa: E402
from nib_train_codes import CODE_W, CHUNK, END_W, Data, batches, lr_at  # noqa: E402

R = ROOT / "runs" / "nib_night"


def collate_cd(data: Data, idx: list[int], device, corrupt_max: float | None = None):
    """Token part (levels 1-2, for the frozen nib) and code part (levels 3-4, for the decoder)."""
    rows = []
    for i in idx:
        _, sym, l, f, _ = data.rows[i]
        tok = l <= 2
        rows.append((sym[tok], l[tok], sym[~tok], l[~tok], f))
    Tt = max(int(r[0].shape[0]) for r in rows)
    Tc = max(int(r[2].shape[0]) for r in rows)
    B = len(rows)
    t_inp = torch.full((B, Tt), END_ID, dtype=torch.long)
    t_lvl = torch.zeros((B, Tt), dtype=torch.long)
    t_tgt = torch.full((B, Tt), -100, dtype=torch.long)
    c_inp = torch.full((B, Tc), END_C, dtype=torch.long)
    c_lvl = torch.zeros((B, Tc), dtype=torch.long)
    c_tgt = torch.full((B, Tc), -100, dtype=torch.long)
    for b, (ts, tl, cs, cl, _) in enumerate(rows):
        nt, nc = ts.shape[0], cs.shape[0]
        t_tgt[b, :nt], t_lvl[b, :nt] = ts, tl
        t_inp[b, 0] = END_ID                                 # BOS = END_ID, then the gold tool/path tokens
        t_inp[b, 1:nt] = ts[:-1]
        c_tgt[b, :nc], c_lvl[b, :nc] = cs, cl
        c_inp[b, :nc] = make_inputs(cs, cl, END_ID)         # BOS = END_C; END_ID never occurs in the code part
        if corrupt_max is not None:
            rate = random.random() * corrupt_max
            m = c_inp[b, :nc] < N_CODE
            hit = m & (torch.rand(nc) < rate)
            if hit.any():
                k = c_inp[b, :nc][hit] // CODEBOOK
                c_inp[b, :nc][hit] = k * CODEBOOK + torch.randint(0, CODEBOOK, (int(hit.sum()),))
    st = [torch.load(r[4])["states"].float() for r in rows]
    S = max(s.shape[0] for s in st)
    states = torch.zeros((B, S, st[0].shape[1]))
    pad = torch.ones((B, S), dtype=torch.bool)
    for b, s in enumerate(st):
        states[b, :s.shape[0]] = s
        pad[b, :s.shape[0]] = False
    return (t_inp.to(device), t_lvl.to(device), t_tgt.to(device), c_inp.to(device), c_lvl.to(device), c_tgt.to(device),
            states.to(device), pad.to(device))


def closing_state(nib: Nib, t_inp, t_lvl, st, sp):
    """The frozen nib's output at the END of the path level: what the decoder is told about tool + path."""
    with torch.no_grad():
        h = nib.encode(t_inp, t_lvl, st, sp)
    end = (t_lvl <= 2).sum(1) - 1                           # the END slot of the path level = last level-1/2 position
    return h[torch.arange(h.shape[0], device=h.device), end]


def forward_cd(cd: CodeDecoder, h_end, c_inp, c_tgt, c_lvl, st, sp, need_metrics=False, fine_w=1.0):
    states2 = torch.cat([st, h_end[:, None]], 1)
    pad2 = torch.cat([sp, torch.zeros((sp.shape[0], 1), dtype=torch.bool, device=sp.device)], 1)
    h = cd.encode(c_inp, c_lvl, states2, pad2)
    flat_h = h.reshape(-1, h.shape[-1])
    pos = (c_tgt.reshape(-1) != -100).nonzero().squeeze(-1)
    lev = c_lvl.reshape(-1)[pos]
    t_pos = c_tgt.reshape(-1)[pos]
    raw = pos_raw(c_lvl).reshape(-1)[pos]
    loss_vec = torch.zeros(pos.numel(), device=h.device)
    top = torch.zeros(pos.numel(), dtype=torch.bool, device=h.device)
    for s in range(0, pos.numel(), CHUNK):
        sel = pos[s:s + CHUNK]
        lg = checkpoint(cd.code_head, flat_h[sel], raw[s:s + CHUNK], use_reentrant=False)
        lse = torch.log_softmax(lg, -1)
        loss_vec[s:s + CHUNK] = -lse.gather(1, t_pos[s:s + CHUNK, None]).squeeze(1)
        if need_metrics:
            top[s:s + CHUNK] = lg.argmax(-1) == t_pos[s:s + CHUNK]
    w = torch.ones(pos.numel(), device=h.device)
    w[t_pos == END_C] = END_W
    code_t = t_pos < N_CODE
    if code_t.any():
        cw = CODE_W.to(h.device).clone()
        cw[5:] *= fine_w
        w[code_t] = cw[t_pos[code_t] // CODEBOOK]
    per_level, metrics = {}, {}
    for k in (3, 4):
        m = lev == k
        if m.any():
            per_level[k] = (loss_vec[m] * w[m]).sum() / w[m].sum()
            if need_metrics:
                metrics[f"top1_l{k}"] = float(top[m].float().mean())
                mk = m & (t_pos < N_CODE)
                mh = m & (t_pos >= NW0) & (t_pos < END_C)
                mc = m & (t_pos < 3 * CODEBOOK)
                mf = m & (t_pos >= 6 * CODEBOOK) & (t_pos < N_CODE)
                if mk.any():
                    metrics[f"code_top1_l{k}"] = float(top[mk].float().mean())
                if mh.any():
                    metrics[f"header_top1_l{k}"] = float(top[mh].float().mean())
                if mc.any():
                    metrics[f"coarse_top1_l{k}"] = float(top[mc].float().mean())
                if mf.any():
                    metrics[f"fine_top1_l{k}"] = float(top[mf].float().mean())
    loss = torch.stack(list(per_level.values())).mean()
    if need_metrics:
        metrics["ce"] = float(loss.detach())
    return loss, metrics


@torch.no_grad()
def decode_action(nib: Nib, cd: CodeDecoder, states: torch.Tensor, max_tokens: int = 64, max_symbols: int = 1500):
    """Tool + path from the frozen nib (levels 1-2), then old/new codes from the decoder (levels 3-4)."""
    cache = nib.new_cache(states, None)
    prev, level, out_tok, hc = END_ID, 1, {1: [], 2: []}, None
    for _ in range(max_tokens):
        hc = nib.step(torch.tensor([[prev]], device=states.device), torch.tensor([[level]], device=states.device), cache)[0, 0]
        nxt = int(nib.head(hc[None])[0].argmax())
        if nxt == END_ID:
            level += 1
            if level > 2:
                break
        else:
            out_tok[level].append(nxt)
        prev = END_ID if nxt == END_ID else nxt
    h_end = hc
    dcache = cd.new_cache(torch.cat([states, h_end[None, None]], 1), None)
    prev, level, parts = END_C, 3, {3: [], 4: []}
    for _ in range(max_symbols):
        h = cd.step(torch.tensor([[prev]], device=states.device), torch.tensor([[level]], device=states.device), dcache)
        nxt = int(cd.code_head(h, dcache["slot"])[0].argmax())
        if nxt == END_C:
            level += 1
            if level > 4:
                break
        else:
            parts[level].append(nxt)
        prev = nxt
    return out_tok, parts, level > 4, h_end


def parts_to_action(tok, codec, nib, out_tok, parts, complete, python="python"):
    from src.nib_codes import NW0, TAIL0, symbols_to_codes, expand
    from src.nib_levels import TOOLS, levels_to_tool_call
    lv = {"tool": tok.decode(out_tok[1]).strip(), "path": tok.decode(out_tok[2]).strip()}
    for k, name in ((3, "old"), (4, "new")):
        sym = parts[k]
        ok = len(sym) >= 2 and NW0 <= sym[0] < TAIL0 and TAIL0 <= sym[1] < END_C
        nw = sym[0] - NW0 + 1 if ok else 0
        if ok and len(sym) >= 2 + 200 * nw:
            codes, tail = symbols_to_codes(sym[:2 + 200 * nw] + [END_C])
            lv[name] = codec.decode_codes(codes, tail) if nw else ""
        else:
            lv[name] = ""
    if lv["tool"] == "bash":
        lv["new"] = expand(lv["new"], python)
    return (levels_to_tool_call(lv) if lv["tool"] in TOOLS else None), lv


def evaluate(nib, cd, data, device, tok, codec, max_n=150, free_idx=(), fine_w=1.0, free_max=1500, idx=None):
    """Validation metrics. `idx` from the caller = the SAME held-out turns at every eval (2026-12-04: with a fresh
    random subset each time, two evaluations of one checkpoint differed by 0.67 CE and 0.07 top-1, and early
    stopping chased that noise)."""
    cd.eval()
    idx = idx or (data.val if len(data.val) <= max_n else random.sample(data.val, max_n))
    agg, n = {}, 0
    with torch.no_grad():
        for s in range(0, len(idx), 4):
            t_inp, t_lvl, t_tgt, c_inp, c_lvl, c_tgt, st, sp = collate_cd(data, idx[s:s + 4], device)
            h_end = closing_state(nib, t_inp, t_lvl, st, sp)
            _, m = forward_cd(cd, h_end, c_inp, c_tgt, c_lvl, st, sp, need_metrics=True, fine_w=fine_w)
            for k, v in m.items():
                agg[k] = agg.get(k, 0.0) + v
            n += 1
    out = {k: v / max(1, n) for k, v in agg.items()}
    out["free"] = []
    for i in free_idx:
        tid, sym, lvl_t, f, tool = data.rows[i]
        st = torch.load(f)["states"].float()[None].to(device)
        out_tok, parts, complete, _ = decode_action(nib, cd, st, max_symbols=free_max)
        call, lv = parts_to_action(tok, codec, nib, out_tok, parts, complete)
        out["free"].append({"turn_id": tid, "gold_tool": tool, "tool": lv["tool"], "path": lv["path"], "complete": complete,
                            "old": lv["old"], "new": lv["new"]})
    cd.train()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layers", type=int, default=6, help="decoder layers")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=3072)
    ap.add_argument("--pad", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr-floor", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-turns", type=int, default=150)
    ap.add_argument("--n-free", type=int, default=3)
    ap.add_argument("--free-max", type=int, default=1500)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--no-corrupt", action="store_true")
    ap.add_argument("--corrupt-max", type=float, default=0.3)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--fine-w", type=float, default=1.0, help="multiplier on the loss weight of NCM levels 5-8")
    ap.add_argument("--nib-ckpt", default=str(R / "nib-l.seed0" / "ckpt.pt"), help="frozen token nib (tool + path)")
    ap.add_argument("--name", default="cd-l6.seed0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="")
    ap.add_argument("--resume", default="")
    ap.add_argument("--study", default="train")
    ap.add_argument("--max-turns", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    dev = torch.device(a.device)
    out = Path(a.out or (R / a.name))
    out.mkdir(parents=True, exist_ok=True)
    from transformers import AutoTokenizer
    from nib_train import load_table, trunk_dir
    tok = AutoTokenizer.from_pretrained(trunk_dir())
    codec = Codec(a.device if a.device == "cuda" else "cpu")
    data = Data()
    if a.max_turns:
        data.rows = data.rows[:a.max_turns]
        data.split()
    table = load_table()
    sd = torch.load(a.nib_ckpt, map_location="cpu", weights_only=False)
    nib = Nib(NibConfig(**sd["cfg"]), table).to(dev).eval()
    nib.load_state_dict(sd["model"])
    for p in nib.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        emb_ref = float(nib.in_proj(nib.table_cpu[:512].to(dev)).norm(dim=-1).mean())
    c = NibConfig(n_layers=a.layers, code_layers=a.layers, n_code=V_CODE, n_pos=200, max_action=2048)
    cd = CodeDecoder(c, emb_ref).to(dev)
    n_params = sum(p.numel() for p in cd.parameters())
    opt = torch.optim.AdamW(cd.parameters(), lr=a.lr, weight_decay=0.1)
    step, best, bad, best_step, best_sd = 0, float("inf"), 0, 0, None
    if a.resume and Path(a.resume).exists():
        ck = torch.load(a.resume, map_location=dev, weights_only=False)
        cd.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, best = ck["step"], ck["best"]
        print(f"resumed from {a.resume} at step {step} (best {best:.4f})", flush=True)
    cd.train()
    dropped = sum(1 for i in data.tr if int((data.rows[i][1][data.rows[i][2] >= 3]).shape[0]) > a.pad)
    lens = sorted((int((data.rows[i][1][data.rows[i][2] >= 3]).shape[0]), i) for i in data.val)
    free_idx = [lens[min(len(lens) - 1, int(len(lens) * q))][1] for q in (0.2, 0.5, 0.8)][:a.n_free]
    print(f"{len(data.rows)} turns ({len(data.tr)} train / {len(data.val)} val) | frozen nib {sd.get('step')} ({sd['cfg'].get('n_layers')} layers) | "
          f"decoder {n_params / 1e6:.1f}M params, {a.layers} layers, emb_ref {emb_ref:.2f} | free samples at code lengths "
          f"{[int((data.rows[i][1][data.rows[i][2] >= 3]).shape[0]) for i in free_idx]}", flush=True)
    import mlflow
    history, t0 = [], time.time()
    eval_idx = random.Random(12345).sample(data.val, min(a.eval_turns, len(data.val)))   # fixed validation subset
    with study_run(a.study, f"train.{a.name}", arm="nib-codes", nib=a.name, layers=str(a.layers)) as mrun:
        mlflow.log_params({"decoder_layers": a.layers, "decoder_params_m": round(n_params / 1e6, 2), "steps": a.steps, "lr": a.lr,
                           "tokens": a.tokens, "pad": a.pad, "fine_w": a.fine_w, "corrupt_max": None if a.no_corrupt else a.corrupt_max,
                           "nib_ckpt": a.nib_ckpt, "train_turns": len(data.tr), "seed": a.seed})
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
            for g in opt.param_groups:
                g["lr"] = lr_at(step, a.lr, a.lr_floor, a.warmup, a.steps)
            t_inp, t_lvl, t_tgt, c_inp, c_lvl, c_tgt, st, sp = collate_cd(data, idx, dev, corrupt_max=None if a.no_corrupt else a.corrupt_max)
            h_end = closing_state(nib, t_inp, t_lvl, st, sp)
            loss, m = forward_cd(cd, h_end, c_inp, c_tgt, c_lvl, st, sp, need_metrics=True, fine_w=a.fine_w)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(cd.parameters(), a.clip)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            run_loss += float(loss)
            n_loss += 1
            if step % 20 == 0:
                print(f"step {step}/{a.steps} loss {run_loss / n_loss:.4f} code4 {m.get('code_top1_l4', 0):.3f} "
                      f"hdr4 {m.get('header_top1_l4', 0):.2f} gn {float(gn):.2f} {step / (time.time() - t0):.2f} it/s", flush=True)
                run_loss, n_loss = 0.0, 0
            if step % a.eval_every == 0 or step == a.steps:
                r = evaluate(nib, cd, data, dev, tok, codec, a.eval_turns, free_idx, a.fine_w, a.free_max, idx=eval_idx)
                rec = {k: round(v, 4) for k, v in r.items() if k != "free"}
                history.append({"step": step, **rec})
                print(f"eval step {step} {json.dumps(rec)}", flush=True)
                for fr in r["free"]:
                    print(f"  free {fr['turn_id']} gold={fr['gold_tool']} -> {fr['tool']} {fr['path']!r} complete={fr['complete']}\n"
                          f"    old: {str(fr['old'])[:220]!r}\n    new: {str(fr['new'])[:220]!r}", flush=True)
                mlflow.log_metrics({f"val_{k}": v for k, v in rec.items()}, step=step)
                mlflow.log_dict(r["free"], f"free_step{step}.json")
                if best - r["ce"] >= 2e-3:
                    best, bad, best_step = r["ce"], 0, step
                    best_sd = {k: v.detach().to("cpu").clone() for k, v in cd.state_dict().items()}
                else:
                    bad += 1
                torch.save({"model": cd.state_dict(), "opt": opt.state_dict(), "step": step, "best": best, "cfg": asdict(c)}, out / "ckpt.pt")
                if best_sd is not None:                   # the best weights, kept apart: ckpt.pt is only the latest
                    torch.save({"model": best_sd, "step": best_step, "best": best, "cfg": asdict(c)}, out / "ckpt_best.pt")
                if bad >= a.patience:
                    print("early stop: no val improvement", flush=True)
                    break
        final = evaluate(nib, cd, data, dev, tok, codec, a.eval_turns, free_idx, a.fine_w, a.free_max, idx=eval_idx)
        torch.save({"model": cd.state_dict(), "step": step, "best": best, "cfg": asdict(c)}, out / "ckpt_final.pt")
        rec = {"status": "done", "decoder_layers": a.layers, "params_m": round(n_params / 1e6, 2), "steps_run": step,
               "best_val_ce": round(best, 4), "best_step": best_step, "train_turns": len(data.tr), "val_turns": len(data.val),
               "nib_ckpt": a.nib_ckpt, "nib_step": sd.get("step"), "secs": round(time.time() - t0, 1),
               **{k: round(v, 4) for k, v in final.items() if k != "free"}, "history": history,
               "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev.type == "cuda" else 0.0}
        mlflow.log_metrics({"best_val_ce": best, "minutes": rec["secs"] / 60, "peak_mem_gb": rec["peak_mem_gb"]})
        mlflow.log_dict(rec, "receipt.json")
    (R / "receipts").mkdir(exist_ok=True)
    (R / "receipts" / f"train.{a.name}.json").write_text(json.dumps(rec, indent=1))
    print(f"CD_TRAIN_DONE {json.dumps({k: v for k, v in rec.items() if k != 'history'})}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
