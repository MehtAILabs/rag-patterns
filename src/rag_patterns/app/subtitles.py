"""Subtitle (.srt) files for the raw demo takes.

The captioned demo videos burn the "Demo mode" banner into the picture. The raw takes in
`demos/raw/` are recorded without it, so the same caption text is written to an .srt file
instead, which a video editor can show, restyle, translate or drop.

The recorder logs when each caption would have appeared (the intro at the start, then each
question's caption from the moment its answer is shown, exactly when the banner would switch).
A banner caption is too long for one subtitle, so `build_srt` splits it into sentences, splits
long sentences again at a clause break near the middle, and shares the caption's time between
the pieces by their length.
"""

from __future__ import annotations

import re
import textwrap

# A sentence ends at . ! or ? followed by a space and a capital letter or the "↓" of the banner's
# last sentence. Digits never start a sentence here, so "ext. 214" stays in one piece.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z↓])")
_CLAUSE_BREAKS = ("; ", ": ", ", ", " – ", " (")


def srt_timestamp(seconds: float) -> str:
    """Format seconds as an SRT timestamp, HH:MM:SS,mmm."""
    ms = max(0, round(seconds * 1000))
    hours, ms = divmod(ms, 3_600_000)
    minutes, ms = divmod(ms, 60_000)
    secs, ms = divmod(ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def _split_long(sentence: str, max_chars: int) -> list[str]:
    """Split a sentence at the clause break nearest its middle until every piece fits."""
    if len(sentence) <= max_chars:
        return [sentence]
    middle = len(sentence) / 2
    best = None
    for brk in _CLAUSE_BREAKS:
        for m in re.finditer(re.escape(brk), sentence):
            # keep the break's punctuation on the left piece ("...table," / "(see ...")
            cut = m.start() + (0 if brk == " (" else len(brk.rstrip()))
            left, right = sentence[:cut].strip(), sentence[cut:].strip()
            if len(left) < 25 or len(right) < 25:
                continue
            if best is None or abs(cut - middle) < abs(best - middle):
                best = cut
    if best is None:
        return [sentence]  # no clause break: keep it whole and let wrapping handle it
    left, right = sentence[:best].strip(), sentence[best:].strip()
    return _split_long(left, max_chars) + _split_long(right, max_chars)


def split_caption(text: str, max_chars: int = 110, min_chars: int = 40) -> list[str]:
    """Split a banner caption into subtitle-sized pieces, in order, with nothing lost."""
    pieces: list[str] = []
    for sentence in _SENTENCE_END.split(text.strip()):
        pieces.extend(_split_long(sentence.strip(), max_chars))
    # A very short piece ("Question 1 of 2.") joins the next one rather than flashing by alone.
    merged: list[str] = []
    carry = ""
    for piece in pieces:
        piece = f"{carry} {piece}".strip() if carry else piece
        if len(piece) < min_chars:
            carry = piece
        else:
            merged.append(piece)
            carry = ""
    if carry:
        if merged:
            merged[-1] = f"{merged[-1]} {carry}"
        else:
            merged.append(carry)
    return merged


def build_srt(segments: list[tuple[float, float, str]], line_width: int = 64) -> str:
    """Build an .srt file from (start_s, end_s, caption) segments.

    Each caption's time is shared between its pieces in proportion to their length, so the
    subtitles fill the time the banner showed that caption, with no gaps between cues.
    """
    cues: list[str] = []
    for start, end, caption in segments:
        if end <= start:
            continue
        pieces = split_caption(caption)
        total = sum(len(p) for p in pieces)
        t = start
        for i, piece in enumerate(pieces):
            t_end = end if i == len(pieces) - 1 else t + (end - start) * len(piece) / total
            body = "\n".join(textwrap.wrap(piece, width=line_width))
            cues.append(f"{len(cues) + 1}\n{srt_timestamp(t)} --> {srt_timestamp(t_end)}\n{body}\n")
            t = t_end
    return "\n".join(cues)
