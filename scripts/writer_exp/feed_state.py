"""S4: the one checkpoint file of the TEXT path (contract `docs/design/WRITER_NIGHT_RUN_2026-12-09.md`,
section 5.1).

`runs/writer_v1/ckpt/state.pt` holds everything a resume needs: the adapters and the head, the optimizer, the
step and the lesson count, the random states, the feeder's positions, the reservoirs and the served set, the
two bags and the difficulty state, the red-line memory, the MLflow run id.

RULES
1. Written whole: a part file, then one rename. A kill during a save leaves the last complete file (A24).
2. Read back before the rename: what was written is what will be resumed from.
3. A file that exists but cannot be read is an error, never a fresh start (the resume gate).
4. At every load the judge pages are checked against the served set (A25): a judge page that was taught
   makes every judge number worthless, so the run stops with that text instead of reporting one.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import torch

SCHEMA = 1


def save(path: Path, state: dict) -> dict:
    """Write the state whole; return what was read back from the part file before it replaced the old one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    torch.save({"schema": SCHEMA, "saved_at": time.time(), "state": state}, part)
    back = load(part)
    if back["step"] != state["step"]:
        raise RuntimeError(f"the checkpoint read back step {back['step']}, not {state['step']}")
    os.replace(part, path)
    return back


def load(path: Path) -> dict | None:
    """The state, or None when there is no checkpoint (a fresh start). A torn or foreign file raises: the
    caller must stop with that text, never start again from zero (the resume gate)."""
    path = Path(path)
    if not path.exists():
        path.with_name(path.name + ".part").unlink(missing_ok=True)      # a save that was interrupted
        return None
    try:
        body = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"the checkpoint {path} exists but cannot be read ({type(e).__name__}: {e}); "
                           "not starting again from zero: look at it by hand") from e
    if body.get("schema") != SCHEMA or "step" not in body.get("state", {}):
        raise RuntimeError(f"the checkpoint {path} is not a writer checkpoint (schema {body.get('schema')})")
    return body["state"]


def assert_no_judge_page(state: dict, never) -> None:
    """A25: no judge page (by content) may stand in the served set of a resumed run."""
    served = {int(x) for x in state["feed"]["seen"]}
    hit = served & {int(x) for x in never}
    if hit:
        raise RuntimeError(f"{len(hit)} judge page(s) are in the served set: every judge number would be "
                           "worthless; the run stops here (A25)")
