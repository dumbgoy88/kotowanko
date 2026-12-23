"""Overlong lines are cut where a sentence ends; words, edits and translations are never lost."""
import wave
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from kotowanko import segmentation
from kotowanko.japanese import morph
from kotowanko.project.store import Project, Segment, new_id
from kotowanko.services import line_cuts as LC

pytestmark = pytest.mark.skipif(not morph.available()[0], reason="UniDic not installed")

A, B = "カエルみたいに跳ねてますよ", "明日発表会の日でしょ"


@pytest.mark.parametrize("text,want", [
    (A + B, {len(A): 2}),
    ("海は遠いだろ。そんな所か", {7: 3}),
    ("全然気にしないでさ", {}),  # not inside 気にし|ない
    ("俺が食べたパン", {}),  # 食べた hangs on パン
    ("行くって言ってた", {}),
])
def test_sentence_ends(text, want):
    assert {k: v for k, v in segmentation.sentence_ends(text).items() if v > 1} == want


def test_character_times_follow_the_other_hearing():
    heard = [(c, 10 + 0.2 * i) for i, c in enumerate(A)] + [(c, 16 + 0.2 * i) for i, c in enumerate(B)]
    ours = A.replace("カエル", "かえる") + B.replace("発表", "発標")
    t = LC.char_times(ours, heard, 10, 19)
    assert t[0][0] == 10 and t[len(A)][0] == 16 and t[len(A) - 1][1] < 13.2  # the pause is not part of a word
    assert all(a <= b for a, b in t) and [a for a, _ in t] == sorted(a for a, _ in t)
    assert LC.char_times("全然違う話", heard, 10, 19) is None


def test_spread_skips_silence():
    sr = 16000
    voice = np.random.default_rng(0).normal(0, .2, 2 * sr).astype("float32")
    pcm = np.concatenate([voice, np.zeros(4 * sr, "float32"), voice])
    t = LC.spread("あいうえおかきく", pcm, sr, 0.0, 0.0, 8.0)
    assert t[3][0] < 2.1 and t[4][0] >= 5.9


@pytest.fixture
def run(tmp_path, monkeypatch):
    path = tmp_path / "p.koto"
    wav = tmp_path / "a.wav"
    with wave.open(str(wav), "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", ""))
        w.writeframes(np.zeros(20 * 16000, "<i2").tobytes())
    audio = SimpleNamespace(path=wav, sample_rate=16000, origin=Fraction(0))

    def go(*lines, heard=None):
        with Project.create(path) as p:
            sid = p.add_source(wav, "x", {"kind": "text"})
            for s in lines:
                s.source_id = sid
                p.insert_segment(s)
        monkeypatch.setattr(LC, "listening_audio", lambda proj, cancel=None: ({"id": sid}, audio, True))
        res = LC.run(path, hearing=lambda audio, spans, cancel=None, progress=None: heard or [[] for _ in spans])
        return path, res
    return go


def line(a, b, text, **k):
    return Segment(new_id(), "source", 1, a * 1000, b * 1000, 1, 1000, text, **k)


HEARD = [(c, 1 + 0.15 * i) for i, c in enumerate(A)] + [(c, 7 + 0.15 * i) for i, c in enumerate(B)]


def test_cut_and_undo(run):
    old = line(1, 9, A + B, flags=[{"code": "second_listen"}], review_state="flagged",
               formatting={"candidates": [{"text": "x"}], "raw_span": [0, 3]})
    path, res = run(old, heard=[HEARD])
    assert (res.cut, res.lines) == (1, 2)
    with Project.open(path) as p:
        a, b = p.segments()
        assert (a.text_ja, b.text_ja) == (A, B) and a.parent_ids == [old.id] and a.review_state == "flagged"
        assert a.start == 1 and 3 < a.end < 4 and b.start == 7 and b.end == 9  # the silence belongs to neither
        assert "candidates" not in a.formatting and "raw_span" not in b.formatting
        p.undo()
        assert [s.text_ja for s in p.segments()] == [A + B]


@pytest.mark.parametrize("change", [
    {"review_state": "edited"}, {"review_state": "approved"}, {"locks": ["text_ja"]},
    {"formatting": {"theme_song": True}}, {"formatting": {"untimed": True}},
])
def test_your_lines_and_songs_are_left_alone(run, change):
    path, res = run(line(1, 9, A + B, **change), heard=[HEARD])
    assert res.cut == 0
    with Project.open(path) as p:
        assert len(p.segments()) == 1


def test_without_reazonspeech_nothing_is_heard(monkeypatch):
    monkeypatch.setattr(LC.engines, "engine", lambda name: SimpleNamespace(available=False))
    assert LC.hear(None, [(0, 1), (2, 3)]) == [[], []]


def test_a_line_that_fits_stays_whole(run):
    assert run(line(1, 5, A + B))[1].cut == 0
