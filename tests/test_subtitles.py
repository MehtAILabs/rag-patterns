"""Offline tests for the .srt files written next to the raw demo takes."""

import re

import pytest

from rag_patterns.app.demo_script import DEMOS, demo_caption
from rag_patterns.app.subtitles import build_srt, split_caption, srt_timestamp

CUE = re.compile(r"(\d+)\n(\d\d:\d\d:\d\d,\d\d\d) --> (\d\d:\d\d:\d\d,\d\d\d)\n(.+?)(?:\n\n|\n?$)", re.S)


def seconds(ts: str) -> float:
    h, m, rest = ts.split(":")
    s, ms = rest.split(",")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def all_captions() -> list[str]:
    texts = []
    for key, plan in DEMOS.items():
        texts.append(demo_caption(key, None, False, True))
        texts.extend(demo_caption(key, dq.question, True, True) for dq in plan.questions)
    return texts


def test_srt_timestamp_format():
    assert srt_timestamp(0) == "00:00:00,000"
    assert srt_timestamp(3725.5) == "01:02:05,500"
    assert srt_timestamp(59.9996) == "00:01:00,000"
    assert srt_timestamp(-1) == "00:00:00,000"


@pytest.mark.parametrize("text", all_captions())
def test_split_caption_keeps_every_word_in_order(text):
    pieces = split_caption(text)
    assert " ".join(pieces).split() == text.split()
    assert all(len(p) <= 160 for p in pieces)  # at most three lines of 64 characters


def test_split_caption_does_not_split_after_an_abbreviation():
    pieces = split_caption(
        "The answer gives the role but not the name (Samuel Whitfield, ext. 214), which only the staff "
        "directory lists, and that directory is never retrieved by any of the searches."
    )
    assert not any(p.startswith("214") for p in pieces)


def test_short_first_sentence_joins_the_next():
    pieces = split_caption("Question 1 of 2. Does well: the check flags one claim, because the chunk it cites never mentions tomatoes.")
    assert pieces[0].startswith("Question 1 of 2. Does well")


def test_build_srt_cues_fill_each_segment_without_gaps():
    plan = DEMOS["graph_rag"]
    segments = [
        (0.0, 9.5, demo_caption("graph_rag", None, False, True)),
        (9.5, 34.2, demo_caption("graph_rag", plan.questions[0].question, True, True)),
        (34.2, 60.0, demo_caption("graph_rag", plan.questions[1].question, True, True)),
    ]
    cues = CUE.findall(build_srt(segments))
    assert [int(c[0]) for c in cues] == list(range(1, len(cues) + 1))
    assert seconds(cues[0][1]) == 0.0 and seconds(cues[-1][2]) == 60.0
    for (_, _, end, _), (_, start, _, _) in zip(cues, cues[1:]):
        assert abs(seconds(end) - seconds(start)) < 0.002  # contiguous
    starts = {seconds(c[1]) for c in cues}
    assert {0.0, 9.5, 34.2} <= starts  # each caption starts exactly when the banner would switch
    text = " ".join(c[3].replace("\n", " ") for c in cues)
    assert text.split() == " ".join(s[2] for s in segments).split()


def test_build_srt_skips_empty_segments():
    assert build_srt([(5.0, 5.0, "Nothing to show here because the segment has no length.")]) == ""
