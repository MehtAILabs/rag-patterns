"""Shared demo recorder: drives the Streamlit app with Playwright and saves an .mp4.

Each `NN_<technique>.py` script in this folder calls `main("<technique>", "<NN-name>")`.
What a recording does:

1. starts the Streamlit app on a free port with demo mode on;
2. warm-up pass (not recorded): builds the index and asks both questions once, so that the
   recorded pass is fast (LLM responses come from the on-disk cache);
3. recorded pass at 1280x720: shows the technique, types question 1, waits for the answer,
   scrolls the answer and the retrieved chunks into view and pauses on them, opens the "Retrieved chunks & trace" panel and scrolls through it slowly, then question 2;
4. converts the Playwright .webm to H.264 .mp4 with the ffmpeg binary bundled in the
   `imageio-ffmpeg` package, trims the blank page-load at the start, and re-compresses if the
   file is over 10 MB.

`--raw` records a take for video editing instead: the same steps without the caption banner, at
1920x1080, saved to `demos/raw/` with an .srt file holding the captions, timed to when the banner
would have shown them, and a .json file with the times of each step (question typed, answer
shown, trace opened and closed). For 1080p with the same layout as the 1280x720 videos, Chrome
starts with a real device scale factor of 1.5 and a 1280x720 page (see RAW_BROWSER_ARGS).

Uses the Chrome already installed on the machine (`$CHROME_PATH`, default /usr/bin/google-chrome);
it never runs `playwright install`. Playwright's video capture also needs an ffmpeg binary at a
fixed place in its browsers folder; instead of downloading Playwright's own build, we point
`PLAYWRIGHT_BROWSERS_PATH` at `.cache/playwright/` and link the `imageio-ffmpeg` binary there.
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import imageio_ffmpeg  # noqa: E402


def _use_imageio_ffmpeg() -> None:
    """Give Playwright an ffmpeg without `playwright install` (see the module docstring)."""
    import json

    import playwright

    browsers_json = next(Path(playwright.__file__).parent.glob("driver/**/browsers.json"))
    revision = next(b["revision"] for b in json.loads(browsers_json.read_text())["browsers"] if b["name"] == "ffmpeg")
    target = REPO / ".cache" / "playwright" / f"ffmpeg-{revision}" / "ffmpeg-linux"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        target.symlink_to(imageio_ffmpeg.get_ffmpeg_exe())
    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(target.parents[1])


_use_imageio_ffmpeg()

from playwright.sync_api import Page, sync_playwright  # noqa: E402

from rag_patterns.app.demo_script import DEMOS, demo_caption  # noqa: E402
from rag_patterns.app.subtitles import build_srt  # noqa: E402
from rag_patterns.config import get_settings  # noqa: E402
from rag_patterns.techniques import TECHNIQUES  # noqa: E402

CHROME = os.environ.get("CHROME_PATH", "/usr/bin/google-chrome")
APP = REPO / "src" / "rag_patterns" / "app" / "streamlit_app.py"
OUT_DIR = REPO / "demos"
RAW_DIR = OUT_DIR / "raw"
SIZE = {"width": 1280, "height": 720}  # the page (CSS pixels) in both modes
MAX_BYTES = 10 * 1024 * 1024
# Raw takes: the 1280x720 layout drawn at 1.5x is 1920x1080. Playwright's own device_scale_factor
# does not do this (its video still receives 1280x720 frames, padded with grey), and CSS zoom makes
# Streamlit's full-height panels 1.5x too tall. A device scale factor given to Chrome at launch, with
# no viewport emulation, does: the window is about 87 px taller than the page (headless Chrome's hidden
# browser bar), which gives a 719 px page and leaves one grey row at the bottom of the video, filled
# in by `to_mp4`. Mouse and scroll coordinates stay in page pixels, as for the captioned videos.
RAW_BROWSER_ARGS = ["--window-size=1280,806", "--force-device-scale-factor=1.5"]
RAW_VIDEO = {"width": 1920, "height": 1080}
# Playwright captures at 25 fps; the raw takes keep that rate rather than duplicating frames up to 30.
RAW_FPS = 25
RAW_MAX_BYTES = 20 * 1024 * 1024


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextmanager
def streamlit_server(demo_mode: bool = True):
    port = _free_port()
    env = dict(os.environ)
    env.pop("RAG_DEMO_MODE", None)
    if demo_mode:
        env["RAG_DEMO_MODE"] = "1"
    cmd = [
        sys.executable, "-m", "streamlit", "run", str(APP),
        "--server.headless", "true", "--server.port", str(port),
        "--browser.gatherUsageStats", "false", "--client.toolbarMode", "viewer",
    ]
    log = open(Path(tempfile.gettempdir()) / f"streamlit-demo-{port}.log", "w")
    proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(120):
            try:
                if urllib.request.urlopen(f"{url}/_stcore/health", timeout=2).read() == b"ok":
                    break
            except OSError:
                time.sleep(1)
        else:
            raise RuntimeError("Streamlit did not start; see " + log.name)
        yield url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()


# Where the mouse sits while scrolling: the right margin of the main column. Over a code block, a
# table or a dataframe, the wheel would scroll that element instead of the page.
SCROLL_X, SCROLL_Y = 1262, 400


def slow_scroll(page: Page, pixels: int, step: int = 90, pause: float = 0.16) -> None:
    page.mouse.move(SCROLL_X, SCROLL_Y)
    direction = 1 if pixels > 0 else -1
    for _ in range(abs(pixels) // step):
        page.mouse.wheel(0, direction * step)
        time.sleep(pause)


def trace_toggle(page: Page):
    return page.get_by_test_id("stExpander").filter(has_text="Retrieved chunks & trace").locator("summary").first


def ask(page: Page, question: str, typing_delay_ms: int = 38) -> float:
    """Type the question, press Ask and wait for the result; return when the result appeared.

    The result and the banner's caption for it appear in the same Streamlit rerun, so this is
    also when the demo banner switches to that question's caption."""
    box = page.get_by_label("Your question")
    box.click()
    box.fill("")
    box.press_sequentially(question, delay=typing_delay_ms)
    time.sleep(0.7)
    page.get_by_role("button", name="Ask").click()
    page.get_by_text(f"Result for: {question}", exact=True).wait_for(timeout=15 * 60 * 1000)
    shown = time.monotonic()
    time.sleep(0.5)
    return shown


def show_answer(page: Page, has_answer: bool) -> None:
    """Scroll the answer and the retrieved-chunks table (side by side) into view and pause on them."""
    heading = page.locator("h3", has_text="Answer").first
    heading.evaluate("el => el.scrollIntoView({behavior: 'smooth', block: 'start'})")
    time.sleep(1.2)
    slow_scroll(page, -90)  # leave the "Result for" line above the headings
    time.sleep(7.0 if has_answer else 4.0)  # read the answer, the chunk table and the caption
    if has_answer:
        slow_scroll(page, 270)  # the end of a long answer
        time.sleep(2.0)


def to_mp4(webm: Path, mp4: Path, trim_start: float, raw: bool = False) -> None:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    if raw:
        # Fill the grey bottom row (see RAW_BROWSER_ARGS) from the row above it. Chrome's frames are
        # full-range; raw takes are converted to the limited range video editors expect.
        size, fps, crfs, max_bytes = RAW_VIDEO, RAW_FPS, (20, 23, 26, 30), RAW_MAX_BYTES
        pre, scale_opts, color = "fillborders=bottom=2:mode=smear,", ":out_range=tv", ["-color_range", "tv"]
    else:
        size, fps, crfs, max_bytes = SIZE, 30, (26, 30, 34, 38), MAX_BYTES
        pre, scale_opts, color = "", "", []
    for crf in crfs:
        cmd = [
            ffmpeg, "-y", "-loglevel", "error", "-ss", f"{trim_start:.2f}", "-i", str(webm),
            "-vf", f"{pre}scale={size['width']}:{size['height']}:flags=lanczos{scale_opts},fps={fps}", "-c:v", "libx264",
            "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p", *color, "-movflags", "+faststart", "-an", str(mp4),
        ]
        subprocess.run(cmd, check=True)
        if mp4.stat().st_size <= max_bytes:
            return
        print(f"  {mp4.name} is {mp4.stat().st_size / 1e6:.1f} MB at crf {crf}; compressing harder")
    raise RuntimeError(f"{mp4} is still larger than {max_bytes / 2**20:.0f} MB")


def record(technique: str, out_name: str, warm_up: bool = True, raw: bool = False) -> Path:
    plan = DEMOS[technique]
    out_dir = RAW_DIR if raw else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{out_name}.mp4"
    events: list[tuple[float, str]] = []  # (monotonic time, what happened); made relative to the video below
    with streamlit_server(demo_mode=not raw) as url, sync_playwright() as p:
        args = ["--no-sandbox", "--disable-component-update", *(RAW_BROWSER_ARGS if raw else [])]
        browser = p.chromium.launch(executable_path=CHROME, headless=True, args=args)
        if warm_up:
            page = browser.new_page(viewport=SIZE)
            page.goto(f"{url}/?technique={technique}")
            page.get_by_label("Your question").wait_for(timeout=10 * 60 * 1000)
            for dq in plan.questions:
                ask(page, dq.question, typing_delay_ms=0)
            page.close()

        video_dir = Path(tempfile.mkdtemp(prefix="demo-video-"))
        if raw:
            context = browser.new_context(no_viewport=True, record_video_dir=str(video_dir), record_video_size=RAW_VIDEO)
        else:
            context = browser.new_context(viewport=SIZE, record_video_dir=str(video_dir), record_video_size=SIZE)
        t0 = time.monotonic()
        page = context.new_page()
        page.goto(f"{url}/?technique={technique}" + ("" if raw else "&demo=1"))
        page.get_by_label("Your question").wait_for(timeout=10 * 60 * 1000)
        if raw:
            # No banner to wait for: wait until the question box has rendered (it shows a loading
            # placeholder while the app's first run is still going) and the sidebar is complete.
            page.get_by_placeholder("e.g. What does error code E-47", exact=False).wait_for(timeout=10 * 60 * 1000)
            page.get_by_text("Corpus:", exact=False).first.wait_for()
            time.sleep(0.6)
        else:
            page.get_by_text("Demo mode", exact=False).first.wait_for()
        time.sleep(0.8)
        trim = max(0.0, time.monotonic() - t0 - 0.4)
        events.append((t0 + trim, "start (intro caption)"))
        time.sleep(4.5)  # let the viewer read the intro caption

        has_answer = get_settings().has_api_key
        for i, dq in enumerate(plan.questions, start=1):
            events.append((time.monotonic(), f"q{i}: start typing"))
            shown = ask(page, dq.question)
            events.append((shown, f"q{i}: answer shown"))
            show_answer(page, has_answer)
            toggle = trace_toggle(page)
            toggle.scroll_into_view_if_needed()
            time.sleep(0.8)
            toggle.click()
            events.append((time.monotonic(), f"q{i}: trace opened"))
            time.sleep(1.5)
            # Scroll through the whole trace (techniques differ a lot in how many steps they show),
            # within limits that keep the video under 90 seconds.
            box = page.get_by_test_id("stExpander").filter(has_text="Retrieved chunks & trace").first.bounding_box()
            height = int(box["height"]) if box else 2400
            slow_scroll(page, min(max(height - 300, 1200), 4500))
            time.sleep(2.0)
            toggle.click()  # collapse again (Playwright scrolls it into view first)
            events.append((time.monotonic(), f"q{i}: trace closed"))
            time.sleep(0.6)
            slow_scroll(page, -8000, step=800, pause=0.05)
            time.sleep(1.2)
        time.sleep(1.5)

        webm = Path(page.video.path())
        context.close()
        browser.close()
    to_mp4(webm, out, trim, raw=raw)
    secs = imageio_ffmpeg.count_frames_and_secs(str(out))[1]
    size_mb = out.stat().st_size / 1e6
    note = "" if 30 <= secs <= 90 else "  (WARNING: outside the 30–90 s target)"
    print(f"Saved {out.relative_to(REPO)}: {secs:.1f} s, {size_mb:.1f} MB{note}")
    if raw:
        write_raw_sidecars(technique, out, events, t0 + trim, secs, has_answer)
    return out


def write_raw_sidecars(
    technique: str, mp4: Path, events: list[tuple[float, str]], video_start: float, duration: float, has_answer: bool
) -> None:
    """Write <take>.srt (the banner's captions, timed) and <take>.json (when each step happened)."""
    import json

    plan = DEMOS[technique]
    timeline = [(round(max(0.0, t - video_start), 2), what) for t, what in events]
    # The banner shows the intro until question 1's answer appears, then each question's caption
    # until the next answer appears (or the video ends).
    switches = [t for t, what in timeline if what.endswith("answer shown")]
    captions = [demo_caption(technique, None, False, has_answer)] + [
        demo_caption(technique, dq.question, True, has_answer) for dq in plan.questions
    ]
    bounds = [0.0, *switches, duration]
    segments = [(bounds[i], bounds[i + 1], captions[i]) for i in range(len(captions))]
    mp4.with_suffix(".srt").write_text(build_srt(segments), encoding="utf-8")
    info = {
        "video": mp4.name,
        "technique": technique,
        "duration_s": round(duration, 2),
        "size": RAW_VIDEO,
        "fps": RAW_FPS,
        "questions": [dq.question for dq in plan.questions],
        "events": [{"t": t, "event": what} for t, what in timeline],
        "captions": [{"start": round(a, 2), "end": round(b, 2), "text": c} for a, b, c in segments],
    }
    mp4.with_suffix(".json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {mp4.with_suffix('.srt').relative_to(REPO)} and {mp4.with_suffix('.json').name}")


def main(technique: str, out_name: str) -> None:
    parser = argparse.ArgumentParser(description=f"Record the demo video for {technique}")
    parser.add_argument("--no-warm-up", action="store_true")
    parser.add_argument("--raw", action="store_true", help="no caption banner, 1920x1080, plus .srt and .json, into demos/raw/")
    args = parser.parse_args()
    cls = TECHNIQUES[technique]
    if not get_settings().has_api_key and (cls.needs_llm_to_index or cls.needs_llm_to_retrieve or cls.demo_needs_llm):
        print(f"SKIPPED {out_name}: the {cls.title} demo needs the LLM and ANTHROPIC_API_KEY is not set.")
        sys.exit(3)
    if not DEMOS[technique].verified:
        print(
            f"WARNING: the captions for {technique} have not been checked against a real run. Watch the video and "
            "fix src/rag_patterns/app/demo_script.py if a caption does not match what is on screen."
        )
    record(technique, out_name, warm_up=not args.no_warm_up, raw=args.raw)
