"""PR-episode schema — the unit of supervision (docs/design/GYM_DESIGN.md §1)."""
from __future__ import annotations
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path


@dataclass
class Round:
    sha: str
    message: str
    review_comments: list[str] = field(default_factory=list)
    failing_ci: str = ""


@dataclass
class Hunk:
    path: str
    old_start: int
    old_lines: list[str] = field(default_factory=list)
    new_lines: list[str] = field(default_factory=list)

    @property
    def old_text(self) -> str:
        return "\n".join(self.old_lines)

    @property
    def new_text(self) -> str:
        return "\n".join(self.new_lines)


@dataclass
class Episode:
    repo: str
    pr_number: int
    sha_base: str          # first parent of the merge commit
    sha_merge: str
    merged_at: str         # ISO date; window [2019-06-01, 2023-12-31]
    task_text: str
    rules: list[str] = field(default_factory=list)
    context: list[dict] = field(default_factory=list)
    hunks: list[Hunk] = field(default_factory=list)
    rounds: list[Round] = field(default_factory=list)
    gold_diff: str = ""
    f2p_files: list[str] = field(default_factory=list)   # test files that fail at base
    f2p_nodes: list[str] = field(default_factory=list)   # tests changed/added by the PR
    p2p_files: list[str] = field(default_factory=list)
    fate: str = "unknown"
    g1v_status: str = "pending"   # pending|pass|repaired|excluded
    g1v_evidence: dict = field(default_factory=dict)

    def to_dict(self) -> dict: return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Episode":
        d = dict(d)
        d.setdefault("f2p_nodes", [])
        d["hunks"] = [Hunk(**h) for h in d.get("hunks", [])]
        d["rounds"] = [Round(**r) for r in d.get("rounds", [])]
        return cls(**d)


def save_episodes(eps: list[Episode], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as f:
        for e in eps:
            f.write(json.dumps(e.to_dict()) + "\n")


def load_episodes(path: str | Path) -> list[Episode]:
    return [Episode.from_dict(json.loads(l))
            for l in Path(path).read_text().splitlines() if l.strip()]


def load_mined(path: str | Path) -> list[Episode]:
    """Mined-corpus adapter (data/nib_sft/episodes.jsonl): 'pr'->'pr_number',
    then the standard Episode.from_dict. Mined episodes are TRAINING food
    only — never eval (D9 law); the miner already enforced the banned keys."""
    eps = []
    for l in Path(path).read_text().splitlines():
        if not l.strip():
            continue
        d = json.loads(l)
        d["pr_number"] = d.pop("pr", d.get("pr_number"))
        eps.append(Episode.from_dict(d))
    return eps
