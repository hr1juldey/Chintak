"""Clean YouTube auto-sub VTTs into readable text.

Handles: inline word-timing tags (<00:00:01.200><c> word</c>), the double
render (tagged line + plain line per cue), cue headers, and numbering.
Usage: uv run python study/clean_vtt.py   (processes dlm_course/*.vtt)
"""

import glob
import re
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "docs" / "study" / "dlm_course"
RAW = SRC / "raw"
DST = SRC / "transcripts"
DST.mkdir(exist_ok=True)

TAG_RE = re.compile(r"<[^>]+>")


def clean_vtt(path: Path) -> str:
    lines = []
    prev = None
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = TAG_RE.sub("", raw).strip()
        if not line or line == "WEBVTT":
            continue
        if "-->" in line or line.isdigit():
            continue
        if line.startswith(("Kind:", "Language:")):
            continue
        if line == prev:  # double render + repeated cues
            continue
        prev = line
        lines.append(line)
    text = " ".join(lines)
    text = re.sub(r"\s+", " ", text)
    return text


def main() -> None:
    seen: set[str] = set()
    for vtt in sorted(RAW.glob("*.en.vtt")):
        video_id = vtt.name.split("_")[0]
        if video_id in seen:
            continue
        seen.add(video_id)
        title = vtt.stem.split("_", 1)[1] if "_" in vtt.stem else video_id
        text = clean_vtt(vtt)
        for attempt in range(6):  # flaky mount retries
            try:
                (DST / f"{video_id}.txt").write_text(text, encoding="utf-8")
                size = (DST / f"{video_id}.txt").stat().st_size
                assert size > 100
                print(f"{video_id} [{title[:60]}]: {len(text.split())} words, {size} bytes")
                break
            except OSError:
                import time

                time.sleep(2)
        else:
            print(f"FAILED after retries: {video_id}")
            sys.exit(1)
    print(f"unique videos: {len(seen)}")


if __name__ == "__main__":
    main()
