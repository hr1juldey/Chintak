"""Codebook v2 trainer: an endless, power-cut-proof, MLflow-visible training loop.

Owner's order (2026-12-04 23:25): design the whole training pipeline, make it visible in MLflow,
make it continue until a power cut or a manual stop, make it easy to resume after a power cut; the
20 GB buffer is never used except on a network issue, and whatever is used is replenished.

What this process does, in order, every time it starts:
  1. reads runs/<out>/LATEST.json; if a checkpoint is there, the model, optimizer, counters, random
     states and the data position come back and it prints RESUMED at step N;
  2. re-attaches to the same MLflow run (one run for the whole training, charts continue);
  3. trains: micro-batch 8 blocks x 1,024 tokens, 32 micro-batches per update, bf16 math over fp32
     weights; logs loss, rate, memory and the data state every `--log-every` updates;
  4. every hour: whole-window reconstruction on the held-out set (the ruler), per language;
  5. every 10 minutes and at every eval: a checkpoint in two alternating slots (an interrupted
     write never damages the previous one);
  6. on SIGTERM, or when runs/<out>/STOP appears: saves and exits cleanly.
Nothing here ends the run: `--steps 0` (the default) trains until stopped.

Launch, stop, resume, status: scripts/codec_v2_ctl.sh. The cron nurse calls the same launcher.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import random
import signal
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

try:  # the trainer runs as a script (this folder first on the path) and is imported as scripts.codec_v2_train in tests
    from mlflow_clock import reopen_run
except ImportError:
    from scripts.mlflow_clock import reopen_run
try:  # the experiment arm of 6 December: the token tables start from the body's table (owner's choice C)
    from codec_v2_body_tables import fit_body_tables
except ImportError:
    from scripts.codec_v2_body_tables import fit_body_tables

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reference" / "ncm"))
from models.vqvae import VQVAE  # noqa: E402

sys.path.insert(0, str(ROOT))
from scripts import codec_v2_data as D  # noqa: E402

FULL = dict(vocab=151_936, ctx=1024, K=32, E=384, heads=6, dec=10, codes=4096, bs=8, accum=32,
            tokenizer="Qwen/Qwen2.5-Coder-1.5B", extra_full_levels=16)
TINY = dict(vocab=257, ctx=64, K=7, E=48, heads=6, dec=1, codes=16, bs=4, accum=2, tokenizer="bytes")


def geo(K: int, L: int) -> list[int]:
    r = L ** (1 / (K - 1))
    v = [max(1, round(r ** i)) for i in range(K)]
    v[-1] = L
    return v


def levels_of(c: dict) -> list[int]:
    """The ladder: the geometric one of K steps up to the context, then `extra_full_levels` more at full resolution
    (owner's order of 6 December 2026: 16 on top of the trained 32)."""
    x = c.get("extra_full_levels", 0)
    if not (isinstance(x, int) and not isinstance(x, bool) and x >= 0):
        raise SystemExit(f"extra_full_levels must be a whole number of 0 or more, got {x!r}")
    return geo(c["K"], c["ctx"]) + [c["ctx"]] * x


class MixersByLevel(torch.nn.ModuleList):
    """Level mixers addressed by level, not by the nearest tick. Made of the trained mixers of a model, in order;
    every level after them gets no mixer at all. With levels appended the trained mixers keep serving exactly their
    own levels, as if nothing had been added (measured 6 December 2026: that is the copy that reads 91.8 / 92.0 / 94.6)."""

    def __init__(self, trained, n_levels: int):
        super().__init__([*trained, *(torch.nn.Identity() for _ in range(n_levels - len(trained)))])

    def __getitem__(self, at_from_0_to_1):
        return torch.nn.ModuleList.__getitem__(self, int(round(float(at_from_0_to_1) * (len(self) - 1))))


class ByteTok:
    """The tiny arm's tokenizer: one id per byte, 1..256. Only for tests."""

    def __call__(self, texts, add_special_tokens=False):
        return {"input_ids": [[b + 1 for b in t.encode("utf-8", "ignore")] for t in texts]}


def build(c: dict, seed: int = 0, body_tables: str | None = None) -> VQVAE:
    torch.manual_seed(seed)
    levels = levels_of(c)
    vq_cfg = OmegaConf.create({
        "clss": "multiscale_residual_vector_quantizer",
        "decay": 0.99, "epsilon": 1e-5, "commitment_cost": 0.25,
        "learned_l1_sampling": True, "learned_l1_cascade": True,
        "learned_l1_cascade_base": 4, "learned_all_sampling": False,
        "quant_resi": {"enabled": True, "ratio": 0.5, "share_mode": 0, "learnable_ratio": False},
        "aux": {"fine_drop": {"prob": 0.5, "min_keep": 1}},
        "levels": {"use_manual_levels": True, "manual_levels": levels},
        "learned_l1_cascade_norm": True, "learned_l1_cascade_norm_final": True,
    })
    with contextlib.redirect_stdout(io.StringIO()):
        model = VQVAE(in_vocab_size=c["vocab"], context_length=c["ctx"], embed_dim=c["E"],
                      vqvae_vocab_size=[c["codes"]] * len(levels), n_layers=c["heads"],
                      vector_quantizer_config=vq_cfg, compression_factor=1, dropout=0.1,
                      pre_quant_groupnorm=8, use_qk_norm=True, pre_quant_dropout=0.25,
                      enc_layers=0, dec_layers=c["dec"])
    if len(levels) > c["K"]:
        # Levels were appended: the trained mixers keep their own levels and every appended level gets no mixer.
        model.vq.quant_resi = MixersByLevel(list(model.vq.quant_resi)[:c["K"]], len(levels))
    if body_tables:
        fit_body_tables(model, body_tables, seed)
    return model


def hidden_before_head(model, z_q):
    """The decoder up to its final norm (reference/ncm/models/vae.py Decoder.forward, minus output_layer)."""
    d = model.decoder
    h = z_q
    if d.up is not None:
        h = d.up(h.transpose(1, 2)).transpose(1, 2)
    if d.wpe is not None:
        h = h + d.wpe(torch.arange(h.shape[1], dtype=torch.long, device=h.device))
    h = d.middle_block(h)
    for blk in d.extra_blocks:
        h = blk(h)
    return d.ln_f(h)


def lr_at(update: int, warm: int, base: float) -> float:
    """Linear warm-up, then one over the square root of the update number: no end to decay toward."""
    if update <= warm:
        return base * update / max(warm, 1)
    return base * math.sqrt(warm / update)


def config_hash(c: dict, seed: int) -> str:
    """The model identity a checkpoint carries: the model dict, the seed and the data mixture."""
    return hashlib.sha1(json.dumps({**c, "seed": seed, "mixture": D.TARGET, "packed": D.PACKED_FRACTION},
                                   sort_keys=True).encode()).hexdigest()[:12]


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


class Stop:
    def __init__(self, path: Path):
        self.path, self.flag = path, False

    def set(self, *_a) -> None:
        self.flag = True

    def requested(self) -> bool:
        return self.flag or self.path.exists()


class CK:
    """Two alternating checkpoint slots. Completeness is the small LATEST.json, never the big file."""

    def __init__(self, out: Path):
        self.out, self.latest = out, out / "LATEST.json"

    def load(self):
        if not self.latest.exists():
            return None
        try:
            j = json.loads(self.latest.read_text())
            p = self.out / f"ckpt_{j['slot']}.pt"
            s = torch.load(p, map_location="cpu", weights_only=False)
            print(f"checkpoint {p.name}: step {s['step']}, update {s['update']}, saved {time.strftime('%m-%d %H:%M', time.localtime(s['time']))}", flush=True)
            return s
        except Exception as e:  # noqa: BLE001
            print(f"checkpoint unreadable ({type(e).__name__}: {str(e)[:120]}); starting fresh", flush=True)
            return None

    def save(self, state: dict) -> None:
        last = json.loads(self.latest.read_text())["slot"] if self.latest.exists() else "b"
        slot = "b" if last == "a" else "a"
        final, tmp = self.out / f"ckpt_{slot}.pt", self.out / f"ckpt_{slot}.pt.tmp"
        t0 = time.time()
        torch.save(state, tmp)
        os.replace(tmp, final)
        j = {"slot": slot, "step": state["step"], "update": state["update"], "tokens": state["tokens"],
             "time": state["time"]}
        lt = self.out / "LATEST.json.tmp"
        lt.write_text(json.dumps(j))
        os.replace(lt, self.latest)
        print(f"checkpoint {slot} saved in {time.time() - t0:.1f} s at step {state['step']}", flush=True)


class Track:
    """MLflow, guarded: a tracking failure prints and never touches the training."""

    def __init__(self, out: Path, experiment: str, name: str, run_id: str | None, mode: str):
        self.m, self.on, self.run_id = None, False, None
        self.db = Path(os.environ.get("CHINTAK_MLFLOW_DB", ROOT / "runs" / "mlflow.db"))  # tests point this at their own
        if mode == "off" or (mode == "auto" and out.resolve() != (ROOT / "runs" / "codec_v2").resolve()):
            print("tracker off (isolated out-dir)", flush=True)
            return
        try:
            import mlflow
            mlflow.set_tracking_uri(f"sqlite:///{self.db}")
            mlflow.set_experiment(experiment)
            act = mlflow.active_run()
            if act is not None:
                mlflow.end_run("FAILED")
            self.m = mlflow
            if run_id:
                try:
                    self.run = mlflow.start_run(run_id=run_id)
                except Exception as e:  # noqa: BLE001
                    print(f"run {run_id} cannot be resumed ({str(e)[:100]}); opening a new one", flush=True)
                    self.run = mlflow.start_run(run_name=name, tags={"resumed_from": run_id})
            else:
                self.run = mlflow.start_run(run_name=name)
            mlflow.set_tag("project", "chintak")
            self.on, self.run_id = True, self.run.info.run_id
            (out / "mlflow_run.json").write_text(json.dumps({"run_id": self.run_id, "experiment": experiment}))
            print(f"mlflow run {self.run_id} in experiment {experiment}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"TRACKER OFF: {type(e).__name__}: {str(e)[:160]}", flush=True)

    def at_exit(self, reason: str, out: Path) -> None:
        """Owner 2026-12-06: a clean stop must not close the run. On the operator's stop the library's close is done
        here and the same run is put straight back in progress (its end time at now), so a resume continues it and the
        page's duration counts the whole run, pauses included. A stop with runs/<out>/RUN_FINAL present closes it for
        good. Any other exit is left to the library. Guarded like the rest of this class."""
        if not self.on or reason != "stopped by operator":
            return
        try:
            self.m.end_run()                     # first, so the library's own exit hook finds nothing left to close
            if (out / "RUN_FINAL").exists():
                print("mlflow run closed for good: RUN_FINAL is present", flush=True)
                return
            print(f"mlflow run left in progress through the pause: {reopen_run(self.db, self.run_id)}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"TRACKER: run not left open ({type(e).__name__}: {str(e)[:120]})", flush=True)

    def tags(self, t: dict) -> None:
        if self.on:
            try:
                self.m.set_tags({k: str(v)[:250] for k, v in t.items()})
            except Exception as e:  # noqa: BLE001
                print(f"tracker: {e}", flush=True)

    def params(self, p: dict) -> None:
        if self.on:
            try:
                self.m.log_params({k: str(v)[:480] for k, v in p.items()})
            except Exception as e:  # noqa: BLE001
                print(f"tracker: {e}", flush=True)

    def log(self, metrics: dict, step: int) -> None:
        if self.on:
            try:
                self.m.log_metrics({k: float(v) for k, v in metrics.items()
                                    if v is not None and math.isfinite(float(v))}, step=int(step))
            except Exception as e:  # noqa: BLE001
                print(f"tracker: {e}", flush=True)

    def artifact(self, path: Path) -> None:
        if self.on:
            try:
                self.m.log_artifact(str(path))
            except Exception as e:  # noqa: BLE001
                print(f"tracker: {e}", flush=True)


def atomic_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


@torch.inference_mode()
def evaluate(model, blocks: dict, dev, amp: bool, bs: int = 16) -> dict:
    """Whole-window reconstruction: a window counts only if every one of its tokens comes back."""
    model.eval()
    out = {}
    for lang, arr in blocks.items():
        ex = ok = n = 0
        for i in range(0, len(arr), bs):
            x = torch.from_numpy(np.ascontiguousarray(arr[i:i + bs])).to(dev).long()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                z_q = model.vq(model._encode_pre_quant(x))[0]
                h = hidden_before_head(model, z_q).reshape(-1, z_q.shape[-1])     # rows of (batch x ctx)
                xf, ol = x.reshape(-1), model.decoder.output_layer
                eq = torch.cat([ol(h[j:j + 2048]).argmax(-1) == xf[j:j + 2048] for j in range(0, h.shape[0], 2048)])
            eq = eq.view(x.shape)
            ex += int(eq.all(1).sum())
            ok += int(eq.sum())
            n += x.numel()
        out[f"eval/window_exact_{lang}"] = 100.0 * ex * arr.shape[1] / n
        out[f"eval/token_acc_{lang}"] = 100.0 * ok / n
        out[f"eval/windows_{lang}"] = len(arr)
    model.train()
    if blocks:
        ks = [k for k in out if k.startswith("eval/window_exact_")]
        out["eval/window_exact"] = sum(out[k] * out["eval/windows_" + k[18:]] for k in ks) / sum(out["eval/windows_" + k[18:]] for k in ks)
        ks = [k for k in out if k.startswith("eval/token_acc_")]
        out["eval/token_acc"] = sum(out[k] for k in ks) / len(ks)
    return out


OVERRIDES = ("commit", "freeze_upstream", "commit_weights")


def load_overrides(path: Path) -> dict:
    """Optional runtime overrides next to the run's config: the winner of a test on a copy, applied at the next start.
    Absent or empty = the run exactly as it is. Unknown keys and bad values are refused: a typo must not pass."""
    if not path.exists():
        return {}
    o = json.loads(path.read_text())
    bad = sorted(set(o) - set(OVERRIDES))
    if bad:
        raise SystemExit(f"{path.name}: unknown key(s) {bad}; known: {OVERRIDES}")
    if "commit" in o and not float(o["commit"]) > 0:
        raise SystemExit(f"{path.name}: commit must be greater than 0, got {o['commit']!r}")
    if "freeze_upstream" in o and not isinstance(o["freeze_upstream"], bool):
        raise SystemExit(f"{path.name}: freeze_upstream must be true or false, got {o['freeze_upstream']!r}")
    if "commit_weights" in o:
        w = o["commit_weights"]
        if not (isinstance(w, list) and w and all(isinstance(x, (int, float)) and x >= 0 for x in w)
                and abs(sum(w) - 1.0) < 1e-4):
            raise SystemExit(f"{path.name}: commit_weights must be a list of shares that sum to 1, got {w!r}")
    return o


def apply_overrides(model, o: dict) -> dict:
    """commit: the commitment cost of the quantizer, its pull on the encoder (the run's value: 0.25).
    commit_weights: how that pull is shared over the levels (shares summing to 1; absent = uniform).
    freeze_upstream: no gradient update for anything before the readout (encoder embedding, positions, quantizer
    convolutions); the codebooks still follow the encoder by their moving average. Returns what it did."""
    info = {}
    if "commit_weights" in o:
        w = [float(x) for x in o["commit_weights"]]
        if len(w) != len(model.vq.levels):
            raise SystemExit(f"commit_weights: need {len(model.vq.levels)} weights, got {len(w)}")
        model.vq.commit_weights = w
        info["commit_weights"] = [min(w), max(w)]
    if "commit" in o:
        before = float(model.vq.commitment_cost)
        model.vq.commitment_cost = float(o["commit"])
        info["commit"] = [before, model.vq.commitment_cost]
    if o.get("freeze_upstream"):
        upstream = [p for n, p in model.named_parameters() if not n.startswith("decoder")]
        if not upstream:
            raise SystemExit("freeze_upstream: no parameter before the decoder: wrong parameter names")
        frozen = 0
        for p in upstream:
            if p.requires_grad:
                p.requires_grad_(False)
                frozen += int(p.numel())
        info["frozen_values"] = frozen
    return info


class LossGuard:
    """Unattended insurance. A non-finite loss or gradient skips its update. A loss that stays above
    three times its best running level for three updates halves the learning rate (down to 1/16).
    Never raises; every action is printed and logged as a metric."""

    def __init__(self, after: int = 100, factor: float = 3.0):
        self.after, self.factor = after, factor
        self.scale, self.ema, self.best, self.hot, self.bad, self.events = 1.0, None, None, 0, 0, 0

    def ok(self, update: int, ce: float, gnorm: float) -> str:
        if not (math.isfinite(ce) and math.isfinite(gnorm)):
            self.bad += 1
            return "skip"
        self.bad = 0
        if update < self.after:
            return "ok"
        self.ema = ce if self.ema is None else 0.98 * self.ema + 0.02 * ce
        self.best = self.ema if self.best is None else min(self.best, self.ema)
        self.hot = self.hot + 1 if ce > self.factor * self.best else 0
        if self.hot >= 3 and self.scale > 1 / 16:
            self.scale *= 0.5
            self.hot, self.best, self.events = 0, self.ema, self.events + 1
            return "backoff"
        return "ok"

    def state(self) -> dict:
        return {k: getattr(self, k) for k in ("scale", "ema", "best", "hot", "bad", "events")}

    def load(self, s: dict | None) -> None:
        for k, v in (s or {}).items():
            setattr(self, k, v)


def run(a, c: dict) -> str:
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    stop = Stop(out / "STOP")
    signal.signal(signal.SIGTERM, stop.set)
    signal.signal(signal.SIGINT, stop.set)
    if stop.requested():
        return "STOP file present"
    ck = CK(out)
    prev = None if a.resume == "never" else ck.load()
    cfg_hash = config_hash(c, a.seed)
    if prev and prev.get("cfg_hash") != cfg_hash:
        raise SystemExit(f"checkpoint config {prev.get('cfg_hash')} differs from this run's {cfg_hash}; "
                         f"refusing to resume a different model into the same folder")
    fake = os.environ.get("CODEC_V2_FAKE_HUB")
    cat = D.catalog(fake_root=fake)
    road = D.Road(cat, a.seed, prev["feeder"]["road"] if prev else None)
    if c["tokenizer"] == "bytes":
        tok, sep = ByteTok(), 0
    else:
        from transformers import AutoTokenizer
        tok, sep = AutoTokenizer.from_pretrained(c["tokenizer"]), D.SEP_ID
    data = Path(a.data).resolve()
    fed = D.Feeder(road, D.Fetcher(cat["rev"], fake), tok, c["ctx"], data / "transit", data / "dedup",
                   data / "reserve_ledger.jsonl", D.EvalSet(data), lookahead=a.lookahead, low=a.low,
                   net_dead_s=a.net_dead, sep_id=sep, warmup_s=a.mix_warmup)
    side = out / "finished_files.txt"            # one file a line: files training finished before the reserve rule existed
    if side.exists():
        fed.mark_finished(l.strip() for l in side.read_text().splitlines() if l.strip())
        D.log(f"finished_files.txt: {len(fed.finished)} file(s) are never served from the reserve again")
    dev = torch.device(a.device)
    amp = dev.type == "cuda"
    if amp:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    model = build(c, a.seed, a.body_tables).to(dev).train()
    decay, nodecay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (nodecay if p.ndim < 2 else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": nodecay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95))
    vocab, chunk = c["vocab"], max(256, int(4096 * 50304 / c["vocab"]) // 256 * 256)
    ol = model.decoder.output_layer
    params = decay + nodecay
    step = update = tokens = skipped = 0
    t_train = best = 0.0
    guard = LossGuard()
    if prev:
        model.load_state_dict(prev["model"])
        opt.load_state_dict(prev["opt"])
        torch.set_rng_state(prev["rng"]["torch"])
        if amp and prev["rng"].get("cuda"):
            torch.cuda.set_rng_state_all(prev["rng"]["cuda"])
        np.random.set_state(prev["rng"]["numpy"])
        random.setstate(prev["rng"]["python"])
        step, update, tokens, t_train, best = prev["step"], prev["update"], prev["tokens"], prev["t_train"], prev.get("best", 0.0)
        fed.resume(prev["feeder"])
        guard.load(prev.get("guard"))
        print(f"RESUMED at step {step} update {update} tokens {tokens:,}", flush=True)
    ov = load_overrides(out / "overrides.json")
    ov_info = apply_overrides(model, ov) if ov else {}
    if ov:
        print(f"OVERRIDES from overrides.json: {ov} -> {ov_info}", flush=True)
    tr = Track(out, a.experiment, a.run_name, prev.get("mlflow_run_id") if prev else None, a.track)
    nparam = sum(p.numel() for p in model.parameters())
    tr.tags({"campaign": "codebook-v2", "git": git_sha(), "night": time.strftime("%Y-%m-%d"), "cfg": cfg_hash,
             "tiny": a.tiny, "role": "codebook training"})
    if ov:
        tr.tags({"overrides": json.dumps(ov), "overrides_applied": json.dumps(ov_info)})
    tr.params({"vocab": vocab, "ctx": c["ctx"], "levels": levels_of(c), "codes_per_level": c["codes"],
               "dec_layers": c["dec"], "width": c["E"], "params": nparam, "micro_batch": c["bs"], "accum": a.accum,
               "lr": a.lr, "warmup_updates": a.warmup, "wd": a.wd, "seed": a.seed, "mixture": D.TARGET,
               "corpus": D.REPO if not fake else "fake", "revision": cat["rev"][:12],
               "lookahead_blocks": a.lookahead, "mix_warmup_s": a.mix_warmup,
               "low_mark": a.low, "net_dead_s": a.net_dead, "packed_fraction": D.PACKED_FRACTION,
               "eval_per_lang": D.EVAL_PER_LANG, "device": a.device})
    (out / "config.json").write_text(json.dumps({"args": vars(a), "model": c, "params": nparam, "levels": levels_of(c),
                                                 "cfg_hash": cfg_hash, "mixture": D.TARGET}, indent=1, default=str))
    tr.artifact(out / "config.json")
    print(f"model {nparam:,} params, {len(levels_of(c))} levels, device {a.device}, revision {cat['rev'][:12]}, "
          f"reserve {fed.reserve_gb():.2f} GB in {len(road.reserved)} files", flush=True)
    fed.start()

    def do_eval(now: float) -> None:
        nonlocal best
        blocks = fed.evalset.arrays() if fed.evalset else {}
        if not blocks:
            print("eval skipped: no held-out windows yet", flush=True)
            return
        t0 = time.time()
        m = evaluate(model, blocks, dev, amp)
        m["eval/seconds"] = time.time() - t0
        tr.log(m, update)
        with open(out / "results.jsonl", "a") as f:
            f.write(json.dumps({"kind": "eval", "t": time.strftime("%Y-%m-%d %H:%M:%S"), "step": step, "update": update,
                                "tokens": tokens, **{k: round(float(v), 4) for k, v in m.items()}}) + "\n")
        print(f"EVAL update {update} step {step} tokens {tokens:,}: " + "  ".join(f"{k[5:]}={v:.2f}" for k, v in m.items() if "exact" in k), flush=True)
        if m.get("eval/window_exact", 0) > best and fed.evalset.frozen:
            best = m["eval/window_exact"]
            torch.save({"model": model.state_dict(), "step": step, "update": update, "best": best, "cfg_hash": cfg_hash}, out / "best.pt.tmp")
            os.replace(out / "best.pt.tmp", out / "best.pt")

    def save() -> None:
        ck.save({"step": step, "update": update, "tokens": tokens, "t_train": t_train, "best": best, "time": time.time(),
                 "model": model.state_dict(), "opt": opt.state_dict(), "feeder": fed.state(),
                 "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if amp else None,
                         "numpy": np.random.get_state(), "python": random.getstate()},
                 "mlflow_run_id": tr.run_id, "cfg_hash": cfg_hash, "guard": guard.state()})
        atomic_json(out / "status.json", {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "step": step, "update": update,
                                          "tokens": tokens, "checkpoint_step": step, **last_status})

    last_status: dict = {}
    t_start, last_ckpt, last_eval, last_log = time.time(), time.time(), time.time(), time.time()
    tok_since, ttrain_since, upd_since = 0, 0.0, update
    acc_ce = acc_vq = acc_g = 0.0                    # the update's own averages, reset after every update
    acc_n, lang_acc, lang_ce_at = 0, {}, {}
    if not prev:
        do_eval(time.time())                      # the zero-shot number, before any update
        save()
    reason = "steps"
    while not (a.steps and step >= a.steps):
        if stop.requested():
            reason = "stopped by operator"
            break
        x = fed.get(c["bs"], timeout=10.0)
        if x is None:
            st = fed.stats()
            print(f"queue empty at step {step}: waiting for data (net_up={st['net_up']:.0f} reserve {st['reserve_gb']:.2f} GB "
                  f"errors {st['stream_errors']})", flush=True)
            time.sleep(5.0)
            continue
        t0 = time.time()
        xb = torch.from_numpy(x).to(dev).long()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            z_q, vq_loss, _, gutil = model.vq(model._encode_pre_quant(xb))[:4]
            h = hidden_before_head(model, z_q).reshape(-1, z_q.shape[-1])
            if vocab <= 4096:
                ce = F.cross_entropy(ol(h).float(), xb.reshape(-1))
            else:
                xf, tot = xb.reshape(-1), 0.0
                for i in range(0, h.shape[0], chunk):
                    tot = tot + torch.utils.checkpoint.checkpoint(
                        lambda hh, tt: F.cross_entropy(ol(hh).float(), tt, reduction="sum"), h[i:i + chunk], xf[i:i + chunk],
                        use_reentrant=False)
                ce = tot / xf.shape[0]
        ((ce + vq_loss) / a.accum).backward()
        t_train += time.time() - t0
        ttrain_since += time.time() - t0
        step += 1
        tokens += x.size
        tok_since += x.size
        ce_f, vq_f = float(ce.detach()), float(vq_loss.detach())
        acc_ce, acc_vq, acc_g, acc_n = acc_ce + ce_f, acc_vq + vq_f, acc_g + gutil, acc_n + 1
        for l, k in fed.last_lang_counts.items():
            s, n = lang_acc.get(l, (0.0, 0))
            lang_acc[l] = (s + ce_f * k, n + k)
        if step % a.accum:
            continue
        ce_u, vq_u, g_u = acc_ce / max(1, acc_n), acc_vq / max(1, acc_n), acc_g / max(1, acc_n)
        lang_ce = {l: s / n for l, (s, n) in lang_acc.items() if n}
        lang_ce_at = dict(lang_ce)
        acc_ce = acc_vq = acc_g = 0.0
        acc_n, lang_acc = 0, {}
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        update += 1
        act = guard.ok(update, ce_u, gnorm)
        lr = lr_at(update, a.warmup, a.lr) * guard.scale
        for g in opt.param_groups:
            g["lr"] = lr
        if act == "skip":
            skipped += 1
            opt.zero_grad(set_to_none=True)
            if guard.bad >= 20:
                raise RuntimeError("20 updates in a row without a finite loss")
        else:
            opt.step()
            opt.zero_grad(set_to_none=True)
        if act != "ok":
            print(f"GUARD {act} at update {update}: ce {ce_u:.3f} grad {gnorm:.2f} lr {lr:.2e}", flush=True)
        now = time.time()
        if update - upd_since < a.log_every:
            continue_events = False
        else:
            wall = now - last_log
            st = fed.stats()
            n_micro = max(1, (update - upd_since) * a.accum)
            last_status = {"loss": ce_u + vq_u, "ce": ce_u, "vq_loss": vq_u, "grad_norm": gnorm, "lr": lr,
                           "active_codes_frac": g_u, "tokens_per_s_wall": tok_since / wall,
                           "tokens_per_s_train": tok_since / max(ttrain_since, 1e-6), "seconds_per_step": ttrain_since / n_micro,
                           "gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if amp else 0.0, **{f"data/{k}": v for k, v in st.items()},
                           "time/tokens_total": tokens, "time/step": step, "time/train_hours": t_train / 3600,
                           "guard/lr_scale": guard.scale, "guard/skipped_updates": skipped, "guard/backoffs": guard.events,
                           "time/uptime_hours": (now - t_start) / 3600,
                           **{f"ce_{l}": v for l, v in lang_ce_at.items()}}
            try:
                last_status["gpu_util"] = torch.cuda.utilization() if amp else 0.0
            except Exception:  # noqa: BLE001
                last_status["gpu_util"] = 0.0
            tr.log({k: v for k, v in last_status.items()}, update)
            with open(out / "results.jsonl", "a") as f:
                f.write(json.dumps({"kind": "train", "t": time.strftime("%Y-%m-%d %H:%M:%S"), "step": step, "update": update,
                                    "tokens": tokens, **{k: round(float(v), 5) for k, v in last_status.items()}}) + "\n")
            print(f"step {step} upd {update} tokens {tokens:,} loss {ce_u + vq_u:.4f} ce {ce_u:.4f} vq {vq_u:.4f} "
                  f"g {gnorm:.2f} lr {lr:.2e} {last_status['tokens_per_s_wall']:.0f} tok/s mem {last_status['gpu_mem_gb']:.1f} GB "
                  f"reserve {st['reserve_gb']:.2f} GB buffered {st['queue_blocks']}", flush=True)
            atomic_json(out / "status.json", {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "step": step, "update": update, "tokens": tokens,
                                              "checkpoint_step": json.loads(ck.latest.read_text())["step"] if ck.latest.exists() else 0, **last_status})
            tok_since, ttrain_since, upd_since, last_log = 0, 0.0, update, now
        if now - last_ckpt >= a.ckpt_every or now - last_eval >= a.eval_every:
            if now - last_eval >= a.eval_every:
                do_eval(now)
                last_eval = now
            save()
            last_ckpt = time.time()
    save()
    if not a.steps or reason == "steps":
        do_eval(time.time())
    print(f"=== exit ({reason}) at step {step} update {update} tokens {tokens:,}; checkpoint saved. "
          f"Resume: scripts/codec_v2_ctl.sh resume", flush=True)
    tr.at_exit(reason, out)
    fed.stop.set()
    return reason


def supervise(a, c: dict) -> int:
    import faulthandler
    faulthandler.dump_traceback_later(1800, repeat=True)
    fails, back = 0, 30.0
    while True:
        t0 = time.time()
        try:
            reason = run(a, c)
            print(f"=== clean exit: {reason}", flush=True)
            return 0
        except SystemExit as e:
            print(f"=== refusing to run: {e}", flush=True)
            return 2
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            if time.time() - t0 > 600:
                fails = 0
            fails += 1
            if fails >= 6:
                print("=== giving up after 6 quick failures; the nurse relaunches in 5 minutes", flush=True)
                return 1
            print(f"=== crash {fails}; resuming from the last checkpoint in {back:.0f} s", flush=True)
            time.sleep(back)
            back = min(back * 2, 600.0)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tiny", action="store_true", help="CPU test arm: 7 levels, 64-token blocks, byte tokenizer")
    p.add_argument("--out", default=str(ROOT / "runs" / "codec_v2"))
    p.add_argument("--data", default=str(ROOT / "data" / "stack_v2"))
    p.add_argument("--device", default=None)
    p.add_argument("--steps", type=int, default=0, help="micro-steps to run; 0 = until stopped")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=500, help="updates of linear warm-up")
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--accum", type=int, default=None, help="micro-batches per update (default 32)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=2, help="updates between metric points")
    p.add_argument("--ckpt-every", type=int, default=3600,
                   help="seconds between checkpoints (owner's rule 2026-12-05: once an hour, for the SSD's life)")
    p.add_argument("--eval-every", type=int, default=3600)
    p.add_argument("--lookahead", type=int, default=8192, help="blocks of a language that must remain before its next file is fetched (8192 blocks is 23 minutes of Python at 5.9 blocks a second)")
    p.add_argument("--mix-warmup", type=float, default=600.0, help="seconds to wait for all three languages before the first batch after a start")
    p.add_argument("--low", type=int, default=8192, help="queue below this is starving")
    p.add_argument("--net-dead", type=float, default=1200.0, help="seconds without a download before the reserve may be read")
    p.add_argument("--resume", choices=["auto", "never"], default="auto")
    p.add_argument("--body-tables", nargs="?", const="default", default=None,
                   help="experiment arm: the input token table is the body's table (Qwen2.5-Coder-1.5B) times a trainable "
                        "key, and the output table starts from the same rows; a value is the body's safetensors file, "
                        "no value means the one in the local Hugging Face cache")
    p.add_argument("--track", choices=["auto", "on", "off"], default="auto")
    p.add_argument("--experiment", default="chintak.codec-v2")
    p.add_argument("--run-name", default="codec-v2")
    a = p.parse_args()
    if a.accum is None:
        a.accum = TINY["accum"] if a.tiny else FULL["accum"]
    a.device = a.device or ("cpu" if a.tiny else "cuda")
    c = dict(TINY if a.tiny else FULL)
    if a.body_tables:
        c["body_tables"] = True                    # in the config, so the checkpoint's hash tells the arm apart
    return supervise(a, c)


if __name__ == "__main__":
    sys.exit(main())
