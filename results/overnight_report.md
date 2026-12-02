# Overnight report — 2026-11-26/27

Generated: 2026-11-27T08:38:52.243550

Episodes audited: 625 | G1v pass: 160
Per-repo: {"requests": {"pass": 0, "repaired": 0, "excluded": 36}, "click": {"pass": 77, "repaired": 0, "excluded": 34}, "flask": {"pass": 0, "repaired": 0, "excluded": 63}, "pytest": {"pass": 80, "repaired": 0, "excluded": 320}, "sqlalchemy": {"pass": 1, "repaired": 0, "excluded": 12}, "networkx": {"pass": 2, "repaired": 0, "excluded": 0}}
Weak repos (<30% pass): ['pytest', 'sqlalchemy']
G1a codec-on-code: {"verdict": "FAIL", "roundtrip_code": 0.015}
Base control arm (writer AR intact): {"f2p_pass_rate": 0.08, "episodes": 50}
Stages: {
  "clone": {
    "status": "done",
    "at": "2026-11-26T20:38:04.805414"
  },
  "g1a": {
    "status": "done",
    "at": "2026-11-26T20:50:49.429020"
  },
  "writer_pull": {
    "status": "done",
    "at": "manual",
    "note": "weights cached, GPU load deferred to bench"
  },
  "mine": {
    "status": "done",
    "at": "2026-11-27T08:01:47.674873",
    "total": 625
  },
  "audit": {
    "status": "done",
    "at": "2026-11-27T08:27:00.938036",
    "pending": 625
  },
  "bench_base": {
    "status": "done",
    "at": "2026-11-27T08:38:32.388563"
  },
  "fate": {
    "status": "done",
    "at": "2026-11-27T08:38:52.228648",
    "changed": 625
  }
}

Artifacts: results/g1a_codec.json, results/base_bench.json,
runs/overnight/night.log, runs/overnight/audit/*.json, runs/mlflow.db