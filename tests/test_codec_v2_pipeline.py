"""Codebook v2 pipeline tests: CPU, tiny arm, seconds.

Covers what a long unattended run cannot be allowed to discover at hour 6: block cutting is
deterministic and keeps held-out files out of training; the mixture and the reserve/replacement
cycle of the Road; the reserve is read only when the network is down and is replaced afterwards;
and the real entry point resumes after a kill -9 without losing its place.
"""
from __future__ import annotations

import json
import os
import random
import signal
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import codec_v2_data as D  # noqa: E402
from scripts import codec_v2_train as T  # noqa: E402

CTX = 64


def write_parquet(path: Path, docs: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"content": docs}), path)


@pytest.fixture(scope="module")
def hub(tmp_path_factory) -> Path:
    """A fake corpus: 6 files per language, 30 docs each, every file carrying 3 held-out files."""
    root = tmp_path_factory.mktemp("hub")
    rnd = random.Random(1)
    held = [s for s in (f"# header {k}\n" + "value = 1\n" * 40 for k in range(6000)) if D.heldout(s)][:3]
    assert len(held) == 3, "the held-out bucket must be reachable"
    for lang in D.LANGS:
        for f in range(6):
            docs = []
            for d in range(30):
                if d % 3 == 0:
                    docs.append(f"int f{f}_{d}(void) {{\n" + "  return 1;\n" * rnd.randint(60, 200) + "}\n")
                elif d % 3 == 1:
                    docs.append(f"int s{f}_{d} = {d};\n")
                else:
                    docs.append("short_two\n")
            docs += held
            write_parquet(root / "data" / lang / f"data-{f:05d}-of-00006.parquet", docs)
    return root


def reserve_copy(hub: Path, data: Path, per_lang: int = 2) -> Path:
    for lang in D.LANGS:
        for f in range(per_lang):
            src = hub / "data" / lang / f"data-{f:05d}-of-00006.parquet"
            dst = data / "dedup" / "data" / lang / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(src.read_bytes())
    return data / "dedup"


def test_block_cutting_is_deterministic_and_keeps_heldout_out(hub):
    tok = T.ByteTok()
    path = hub / "data" / "python" / "data-00000-of-00006.parquet"
    blocks, ev, st = D.file_to_blocks(path, tok, CTX, eval_need=4, sep_id=0)
    again, _, _ = D.file_to_blocks(path, tok, CTX, eval_need=4, sep_id=0)
    assert blocks and all(b.shape == (CTX,) and b.dtype == np.int32 for b in blocks)
    assert all(np.array_equal(a, b) for a, b in zip(blocks, again)) and len(blocks) == len(again)
    assert len(ev) == 4 and all(e.shape == (CTX,) for e in ev)
    docs = pq.read_table(path, columns=["content"]).column("content").to_pylist()
    use = [d for d in docs if D.clean(d) and not D.heldout(d)]
    ids = tok(use, add_special_tokens=False)["input_ids"]
    assert st["blocks_infile"] == sum(len(x) // CTX for x in ids)
    assert 1 <= st["blocks_packed"] <= int(st["blocks_infile"] * D.PACKED_FRACTION) + 1, st
    assert st["heldout_docs"] == 3
    held_ids = tok([d for d in docs if D.heldout(d)], add_special_tokens=False)["input_ids"][0][:CTX]
    assert not any(np.array_equal(b, np.array(held_ids, dtype=np.int32)) for b in blocks)


def test_road_mixture_reserve_cycle_and_state(hub):
    cat = D.catalog(fake_root=str(hub))
    road = D.Road(cat, seed=3)
    reserved = {f"data/rust/data-0000{k}-of-00006.parquet" for k in range(3)}
    road.reserved = set(reserved)
    picks = [road.next_stream() for _ in range(60)]
    assert not reserved & {p for _, p in picks}, "a file sitting in the reserve is never streamed"
    share = Counter(l for l, _ in picks)
    for l in D.LANGS:
        assert abs(share[l] / 60 - D.TARGET[l]) < 0.08, (l, share)
    seen = {p for _, p in picks}
    fresh = D.Road(cat, seed=3)
    fresh.reserved = set(reserved)
    p0 = fresh.take_reserve("rust")
    _, old0, new0 = fresh.take_replacement()
    assert old0 == p0 and new0 not in reserved, "with unseen files left, the replacement is unseen"
    p = road.take_reserve("rust")
    assert p in reserved and road.used == 1 and road.pending == [["rust", p, None]]
    lang, old, new = road.take_replacement()
    assert (lang, old) == ("rust", p) and new not in reserved and new != old and new in road.reserved
    road.pending.pop(0)
    assert len(road.reserved) == 3, "one taken, one replaced: the reserve is whole again"
    r2 = D.Road(cat, 3, road.state())
    assert r2.cursor == road.cursor and r2.reserved == road.reserved and r2.pending == road.pending
    for _ in range(200):
        road.next_stream()
    assert road.epoch["rust"] >= 1, "a language whose list is exhausted starts a new shuffled pass"
    with pytest.raises(ValueError):
        D.Road({**cat, "rev": "other"}, 3, road.state())


def test_reserve_only_when_network_down_then_replaced(hub, tmp_path):
    data = tmp_path / "data"
    reserve = reserve_copy(hub, data)
    before = sorted(p.name for p in reserve.glob("data/*/*.parquet"))

    class Flaky(D.Fetcher):
        down = True

        def fetch(self, path, dest):
            if self.down:
                raise ConnectionError("network down (test)")
            return super().fetch(path, dest)

    cat = D.catalog(fake_root=str(hub))
    road = D.Road(cat, seed=1)
    fed = D.Feeder(road, Flaky("fake", str(hub)), T.ByteTok(), CTX, data / "transit", reserve,
                   data / "ledger.jsonl", cap=8, low=4, net_dead_s=0.0, disk_floor_gb=0.0, sep_id=0, poll_s=0.2)
    fed.last_ok = time.time() - 100
    fed.start()
    try:
        x = fed.get(6, timeout=20.0)
        assert x is not None and x.shape == (6, CTX) and fed.last_source == "reserve"
        assert fed.net_down and road.used >= 1
        led = [json.loads(l) for l in (data / "ledger.jsonl").read_text().splitlines()]
        assert led[0]["event"] == "consume"
        fed.fetcher.down = False
        deadline = time.time() + 40
        while road.replaced < road.used and time.time() < deadline:
            fed.get(4, timeout=5.0)
        assert road.replaced >= road.used and road.pending == []
        after = sorted(p.name for p in reserve.glob("data/*/*.parquet"))
        per_lang = Counter(p.parent.name for p in reserve.glob("data/*/*.parquet"))
        assert len(after) == len(before) == 6 and all(v == 2 for v in per_lang.values()) and len(road.reserved) == 6
        events = [json.loads(l)["event"] for l in (data / "ledger.jsonl").read_text().splitlines()]
        assert events.count("replenish") == road.replaced
        assert not fed.unserved() or all(u["first"] >= 0 for u in fed.unserved())
    finally:
        fed.stop.set()


def _count_runs() -> int:
    db = ROOT / "runs" / "mlflow.db"
    if not db.exists():
        return 0
    return sqlite3.connect(f"file:{db}?mode=ro", uri=True).execute("select count(*) from runs").fetchone()[0]


def _cmd(out: Path, data: Path, steps: int) -> list[str]:
    return [sys.executable, str(ROOT / "scripts" / "codec_v2_train.py"), "--tiny", "--device", "cpu",
            "--steps", str(steps), "--out", str(out), "--data", str(data), "--queue", "8", "--low", "4",
            "--log-every", "1", "--ckpt-every", "0", "--eval-every", "100000", "--track", "off"]


def test_a_language_that_is_entirely_in_the_reserve_still_streams(hub):
    """The real corpus has 21 Rust files and all 21 sit in the reserve. The stream must go on."""
    cat = D.catalog(fake_root=str(hub))
    road = D.Road(cat, seed=5)
    road.reserved = {p for p, _ in cat["rust"]}
    langs = [road.next_stream()[0] for _ in range(9)]
    assert langs.count("rust") >= 2, "the stream reaches Rust instead of failing"
    taken = road.take_reserve("rust")
    lang, old, new = road.take_replacement()
    assert (lang, old) == ("rust", taken)
    assert new not in road.reserved - {taken}, "a replacement is never another file that sits in the reserve"
    road.pending.pop(0)
    assert len(road.reserved) == 6, "with nothing else to use, the taken part itself is put back"
    road2 = D.Road(cat, seed=6)
    road2.reserved = {p for p, _ in cat["rust"]}
    for _ in range(200):
        road2.next_stream()
    assert road2.epoch["rust"] >= 1, "Rust keeps streaming across passes"
    share = Counter(road2.next_stream()[0] for _ in range(60))
    assert abs(share["rust"] / 60 - D.TARGET["rust"]) < 0.08, "looking for a file does not distort the mixture"


def test_stream_thread_does_not_stall_when_rust_is_all_reserved(hub, tmp_path):
    data = tmp_path / "data"
    reserve = data / "dedup"
    for f in range(6):
        src = hub / "data" / "rust" / f"data-{f:05d}-of-00006.parquet"
        dst = reserve / "data" / "rust" / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(src.read_bytes())
    cat = D.catalog(fake_root=str(hub))
    fed = D.Feeder(D.Road(cat, seed=1), D.Fetcher("fake", str(hub)), T.ByteTok(), CTX, data / "transit", reserve,
                   data / "ledger.jsonl", cap=400, low=5, net_dead_s=100000.0, disk_floor_gb=0.0, sep_id=0, poll_s=0.2)
    fed.start()
    try:
        langs, deadline = set(), time.time() + 30
        while time.time() < deadline and fed.files["stream"] < 3:
            fed.get(2, timeout=5.0)
            langs.add(fed.last_lang)
        assert fed.errors == 0 and langs == set(D.LANGS), "python, C and Rust all streamed although every Rust file is reserved"
        assert not (data / "ledger.jsonl").exists(), "the reserve is not read: the network is fine"
    finally:
        fed.stop.set()


def test_eval_set_survives_a_restart(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    blk = lambda n: [np.arange(CTX, dtype=np.int32) + i for i in range(n)]  # noqa: E731
    es = D.EvalSet(d, per_lang=4)
    es.add("python", blk(3))
    assert not es.frozen and es.need("python") == 1 and (d / "eval_v2.npz").exists()
    again = D.EvalSet(d, per_lang=4)
    assert len(again.blocks["python"]) == 3, "windows collected before a restart are still there"
    again.add("python", blk(5))
    assert len(again.blocks["python"]) == 4 and again.need("python") == 0
    again.add("c", blk(4))
    again.add("rust", blk(2))
    assert not again.frozen
    again.add("rust", blk(4))
    assert again.frozen and D.EvalSet(d, per_lang=4).frozen
    assert set(again.arrays()) == set(D.LANGS)


def test_loss_guard_skips_bad_updates_and_backs_off():
    g = T.LossGuard(after=5)
    assert all(g.ok(i, 5.0, 1.0) == "ok" for i in range(1, 6)) and g.scale == 1.0
    assert g.ok(6, float("nan"), 1.0) == "skip" and g.bad == 1
    assert g.ok(7, 5.0, float("inf")) == "skip" and g.bad == 2
    assert g.ok(8, 5.0, 1.0) == "ok" and g.bad == 0
    assert [g.ok(i, 50.0, 1.0) for i in (9, 10, 11)] == ["ok", "ok", "backoff"] and g.scale == 0.5
    g.load(g.state())
    assert g.scale == 0.5 and g.best is not None


def test_resume_round_trip_through_the_real_entry_point(hub, tmp_path):
    data = tmp_path / "data"
    reserve_copy(hub, data)
    out = tmp_path / "out"
    env = {**os.environ, "CODEC_V2_FAKE_HUB": str(hub)}
    runs_before = _count_runs()

    r1 = subprocess.run(_cmd(out, data, 10), capture_output=True, text=True, env=env, timeout=600)
    assert r1.returncode == 0, r1.stdout[-2000:] + r1.stderr[-2000:]
    assert "exit (steps) at step 10" in r1.stdout and "tracker off" in r1.stdout
    assert json.loads((out / "LATEST.json").read_text())["step"] == 10

    r2 = subprocess.run(_cmd(out, data, 20), capture_output=True, text=True, env=env, timeout=600)
    assert r2.returncode == 0, r2.stderr[-2000:]
    assert "RESUMED at step 10" in r2.stdout and "exit (steps) at step 20" in r2.stdout
    assert json.loads((out / "LATEST.json").read_text())["step"] == 20
    train = [json.loads(l) for l in (out / "results.jsonl").read_text().splitlines() if '"train"' in l]
    assert [t["update"] for t in train] == list(range(1, 11)), "updates continue, they do not restart"
    import torch
    ck = torch.load(out / f"ckpt_{json.loads((out / 'LATEST.json').read_text())['slot']}.pt", map_location="cpu", weights_only=False)
    assert ck["opt"]["state"] and ck["step"] == 20 and ck["feeder"]["road"]["cursor"]["python"] >= 1
    assert not (out / "mlflow_run.json").exists() and _count_runs() == runs_before, "an isolated out-dir never touches the tracker"

    proc = subprocess.Popen(_cmd(out, data, 60), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    deadline = time.time() + 120
    killed_at = None
    while time.time() < deadline:
        if (out / "status.json").exists():
            try:
                killed_at = json.loads((out / "status.json").read_text())["step"]
            except json.JSONDecodeError:
                killed_at = None
            if killed_at and killed_at >= 30:
                break
        time.sleep(0.5)
    assert killed_at and killed_at >= 30, "the run never reached step 30"
    proc.send_signal(signal.SIGKILL)
    proc.wait(timeout=30)
    latest = json.loads((out / "LATEST.json").read_text())["step"]
    assert killed_at - 2 <= latest <= killed_at, "a checkpoint every update: the kill loses at most one update"
    r3 = subprocess.run(_cmd(out, data, killed_at + 20), capture_output=True, text=True, env=env, timeout=600)
    assert r3.returncode == 0, r3.stderr[-2000:]
    resumed = int(r3.stdout.split("RESUMED at step ")[1].split()[0])
    assert resumed == latest and f"exit (steps) at step {killed_at + 20}" in r3.stdout
    assert "resuming data:" in r3.stdout, "blocks fetched but not consumed are produced again"
