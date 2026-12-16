"""Write demos/raw/README.md: an index of the raw takes, built from the .json file next to each take.

For each take it lists the length, size, subtitle file and the moments an editor cuts on: when each
question starts being typed, when its answer appears, and when the trace panel is opened and closed.

Run:  uv run python demos/scripts/raw_index.py   (`make demos-raw` runs it after recording)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from rag_patterns.techniques import TECHNIQUES  # noqa: E402

RAW = REPO / "demos" / "raw"
STEPS = ("start typing", "answer shown", "trace opened", "trace closed")

HEADER = """# Raw demo takes (for video editing)

The same demos as the videos in [`demos/`](..), recorded for editing instead of watching:

- **No caption banner.** The captions are in an `.srt` subtitle file next to each take, timed to when the
  banner would have shown them: the intro from the start, then each question's caption from the moment
  its answer appears until the next answer. Most video editors import `.srt` as a caption track you can
  restyle, retime, translate or drop. Long captions are split into sentence-sized cues.
- **1920x1080, 25 fps, H.264, standard (limited) color range.** The page has the same 1280x720 layout
  as the captioned videos, drawn at 1.5x, so text stays sharp at 1080p.
- **A `.json` file per take** with the questions, the caption text and timings, and the times of each
  step (also in the tables below).

These are separate recordings, not the captioned videos with the banner removed, so their timing
differs slightly. Takes 1 and 3–8 also scroll further through the trace than their captioned videos,
which were recorded before a recorder fix. All answers come from the same cached
LLM responses as the captioned videos.

Re-record with `make demos-raw` (needs the LLM cache or an API key, like `make demos`).

Times are in seconds from the start of the take. They come from the recorder's clock, which starts a
moment before the video does, so subtitle cues and the times below land up to about half a second
after the moment on screen. Shift the subtitle track in your editor if you need it exact.
"""


def fmt(t: float | None) -> str:
    return "–" if t is None else f"{t:.1f}"


def main() -> None:
    takes = sorted(RAW.glob("*.json"))
    lines = [HEADER]
    for path in takes:
        info = json.loads(path.read_text(encoding="utf-8"))
        cls = TECHNIQUES[info["technique"]]
        mp4 = RAW / info["video"]
        size_mb = mp4.stat().st_size / 1e6 if mp4.exists() else float("nan")
        srt = mp4.with_suffix(".srt").name
        lines.append(
            f"## {cls.number:02d} · {cls.title}\n\n"
            f"[`{mp4.name}`]({mp4.name}) · {info['duration_s']:.1f} s · {size_mb:.1f} MB · "
            f"subtitles [`{srt}`]({srt}) · timings [`{path.name}`]({path.name})\n"
        )
        lines.append("| Question | typing starts | answer shown | trace opened | trace closed |")
        lines.append("|---|---|---|---|---|")
        events = {e["event"]: e["t"] for e in info["events"]}
        for i, question in enumerate(info["questions"], start=1):
            cells = [fmt(events.get(f"q{i}: {step}")) for step in STEPS]
            lines.append(f"| {i}. {question} | " + " | ".join(cells) + " |")
        lines.append("")
    (RAW / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {(RAW / 'README.md').relative_to(REPO)} ({len(takes)} takes)")


if __name__ == "__main__":
    main()
