"""English songs: words and syllables, the sheet, lining words up with what was heard, syllable times, the karaoke
tags and the two-row layout. The aligner is faked: the real one needs its optional pack."""

import wave
from fractions import Fraction
from pathlib import Path

import pytest

from kotowanko import segmentation
from kotowanko.english import song_text as T
from kotowanko.project.store import Project
from kotowanko.services import english_song as E
from kotowanko.services import karaoke_timing as K
from kotowanko.services import lyric_align as A
from kotowanko.services import lyric_video as LV
from kotowanko.services.export import _text_for
from kotowanko.services.importer import import_file
from kotowanko.services.lyrics import karaoke_text
from kotowanko.timebase import TimeBase


def split(word):
    cuts = T.syllables(word) + [len(word)]
    return "-".join(word[a:b] for a, b in zip(cuts, cuts[1:]))


def test_syllables():
    for want in ("to-night lit-tle loved wai-ted ba-by fa-ther hun-dred sing-ing cry-ing be-ing play-ing we'll "
                 "did-n't don't beau-ti-ful for-ev-er yes-ter-day a-gree se-cret whis-per na-tion me-di-a times eyes "
                 "you're through").split():
        assert split(want.replace("-", "")) == want


def test_words_are_said_as_sung():
    assert [T.spoken(w) for w in ("24", "1999", "1905", "DJ", "café", "&", "90s", "hmm")] == [
        ["twenty", "four"], ["nineteen", "ninety", "nine"], ["nineteen", "oh", "five"], ["dee", "jay"], ["cafe"],
        ["and"], ["nineties"], ["hmm"]]
    said = T.sung("Dance till 7, (oh)")
    assert [(s.letters, s.at, s.word) for s in said] == [("dance", 0, 0), ("till", 6, 1), ("se", 11, 2),
                                                         ("ven", 11, 2), ("oh", 15, 3)]
    assert all(set(s.letters) <= set("abcdefghijklmnopqrstuvwxyz") for s in said)


def test_language_of_pasted_lyrics():
    assert T.language_of("夢を見ていた\nOh my love, I know that you will") == "ja"
    assert T.language_of("I know that you will never\nwalk with the rain") == "en"
    assert T.language_of("yume o mite ita\nsora e tonde iku\nkaze no naka de") is None  # romaji
    assert T.language_of("") is None


def test_english_sheet():
    sheet = ("[Verse 1]\nHeld the lantern high\nChorus:\nCarry me home (x2)\n[00:41.20]All the way\nPre-Chorus\n"
             "Bridge over the water\n12Embed")
    assert [x.ja for x in A.parse_english(sheet)] == ["Held the lantern high", "Carry me home", "Carry me home",
                                                      "All the way", "Bridge over the water"]
    assert all(x.sung_english for x in A.parse_english(sheet))


def test_long_hearing_breaks_where_a_line_ends():
    text = "Held the lantern high over the frozen lake Waiting for the morning to carry us home"
    words, t = [], 0.0
    for w in text.split():
        t += 0.4 if w == "Waiting" else 0.0
        words.append({"text": " " + w, "start": t, "end": t + 0.3})
        t += 0.3
    got = segmentation.segment(text, words, 0.0, t, segmentation.Settings(max_chars=44, max_dur=8, language="en"))
    assert [p.text.strip() for p in got] == ["Held the lantern high over the frozen lake",
                                             "Waiting for the morning to carry us home"]
    assert min(T.breaks("walking to the river"), key=T.breaks("walking to the river").get) in (11, 15)  # after to/the


def test_words_line_up_when_heard_a_little_differently():
    lyric = [w for w, _ in T.words("I was lovin' you because the night was long")]
    heard = [w for w, _ in T.words("yeah yeah I was loving you 'cause a night was so long")]
    match, _ = E.align_words(lyric, heard)
    assert [heard[m] if m is not None else None for m in match] == [
        "i", "was", "loving", "you", "cause", None, "night", "was", "long"]


def test_a_pause_inside_a_line_passes_on_the_space():
    line = "Wait… (oh) go"
    times, end = E.char_times(line, T.sung(line), [1.0, 3.0, 3.5], [1.4, 3.3, 4.2])
    assert times[0] == 1.0 and times[line.index(" ")] == 1.4  # the word is over, the next one is a pause away
    assert times[line.index("(")] == times[line.index("oh")] == 3.0  # the bracket lights up with its word
    assert times[line.index("go")] == 3.5 and end == 4.2 and times == sorted(times)
    assert E.char_times(line, T.sung(line), [None] * 3, [None] * 3) is None


# --- a song in a project -------------------------------------------------------------------------------------

LINES = [("Held the lantern high", 10.0), ("Waiting for tomorrow", 14.0), ("Held the lantern high", 30.0)]


def _sound(path, seconds=1):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes(bytes(32000 * seconds))
    return path


def _song(tmp_path, heard=LINES):
    """A project with an English lyrics run: ``heard`` lines, each word 0.4 s long."""
    srt = tmp_path / "song.srt"
    srt.write_text("1\n00:00:01,000 --> 00:00:02,000\nx\n", encoding="utf-8")
    path = import_file(srt, tmp_path / "song.koto").project
    vocals = _sound(tmp_path / "x.vocals.wav")
    with Project.open(path) as p:
        seg = p.segments()[0]
        tb = TimeBase(1, 1000)
        with p.edit("clear") as g:
            before = seg.snapshot()
            seg.deleted = True
            g.update(seg, before)
        run = p.start_run(source_id=seg.source_id, stream_index=seg.stream_index, range_start_ticks=0,
                          range_end_ticks=None, tb=tb, engine="faster-whisper", model="fake", preset="lyrics-en",
                          settings={"lyrics": True, "language": "en"},
                          audio={"origin": "0", "path": str(vocals), "num_samples": 960000})
        from kotowanko.project.store import Segment, new_id
        with p.edit("run") as g:
            for i, (text, start) in enumerate(heard):
                words = [{"text": " " + w, "start": start + 0.4 * k, "end": start + 0.4 * (k + 1)}
                         for k, w in enumerate(text.split())]
                a, b = round(start * 1000), round(words[-1]["end"] * 1000)
                raw = p.add_raw_segment(run, i, a, b, tb, text, words, {})
                g.insert(Segment(id=new_id(), source_id=seg.source_id, stream_index=seg.stream_index, start_ticks=a,
                                 end_ticks=b, tb_num=1, tb_den=1000, text_ja=text, run_id=run, raw_segment_id=raw,
                                 seq=i, formatting={"raw_span": [0, len(text)], "lang": "en"}))
        p.finish_run(run, "done")
    return path


def _aligner(monkeypatch, starts=(10.1, 14.1, 30.1), score=-0.5, sent=None, others=()):
    """Finds line ``i`` at ``starts[i]``, every syllable 0.25 s long."""
    def listen(audio, lines, language, progress=None, cancel=None, pad=0, wildcard=None):
        assert language == "en" and pad > 1000  # a first verse nobody heard may be anywhere
        if sent is not None:
            sent.extend(lines)
        return [{"times": [starts[i] + 0.25 * k for k in range(len(x["units"]))],
                 "ends": [starts[i] + 0.25 * (k + 1) for k in range(len(x["units"]))],
                 "end": starts[i] + 0.25 * len(x["units"]),
                 "score": score(i) if callable(score) else score} for i, x in enumerate(lines)], list(others)
    monkeypatch.setattr(K, "enabled", lambda language="ja": True)
    monkeypatch.setattr(K, "listen", listen)


def test_recognised_lines_get_syllable_times(tmp_path, monkeypatch):
    path = _song(tmp_path)
    sent = []
    _aligner(monkeypatch, sent=sent, score=lambda i: -4.0 if i == 1 else -0.4)
    res = E.analyze(path)
    assert (res.lines, res.timed, res.uncertain, res.repeats) == (3, 3, 1, 1)
    assert sent[0]["units"] == ["held", "the", "lan", "tern", "high"]
    with Project.open(path) as p:
        a, b, c = p.segments()
        assert float(a.start) == pytest.approx(10.1, abs=0.01)
        assert float(a.end) == pytest.approx(11.35, abs=0.01)
        times = a.formatting["char_times"]
        assert len(times) == len(a.text_ja) and times == sorted(times)
        assert times[a.text_ja.index("lantern")] == pytest.approx(10.6, abs=0.01)
        assert [f["code"] for f in b.flags] == ["uncertain_lyric"] and b.review_state == "flagged"
        assert a.formatting["repeat_group"] == c.formatting["repeat_group"]
        assert karaoke_text(p, a).startswith("{\\k25}Held{\\k0} {\\k25}the{\\k0} {\\k25}lan{\\k25}tern")
        assert _text_for(a, "en") == a.text_ja


def test_without_the_pack_the_recogniser_times_the_words(tmp_path, monkeypatch):
    path = _song(tmp_path)
    monkeypatch.setattr(K, "enabled", lambda language="ja": False)
    res = E.analyze(path)
    assert res.timed == res.uncertain == 0
    with Project.open(path) as p:
        a = p.segments()[0]
        times = a.formatting["char_times"]
        assert times[a.text_ja.index("lantern")] == pytest.approx(10.8, abs=0.01)
        assert times[a.text_ja.index("tern")] == pytest.approx(11.0, abs=0.01)  # half of the word's 0.4 s


def test_only_corrected_lines_are_timed_again(tmp_path, monkeypatch):
    path = _song(tmp_path)
    _aligner(monkeypatch)
    E.analyze(path)
    assert E.retime(path) is None
    with Project.open(path) as p:
        first, second, _ = p.segments()
        p.set_text(second.id, "Waiting for the morrow")
    _aligner(monkeypatch, starts=(10.5, 14.4, 30.4))
    assert E.retime(path).timed == 1
    with Project.open(path) as p:
        a, b, _ = p.segments()
    assert a.start == first.start and b.formatting["char_times"][0] == pytest.approx(14.4, abs=0.01)
    assert len(b.formatting["char_times"]) == len("Waiting for the morrow") and b.review_state == "edited"


def test_a_locked_line_keeps_its_place(tmp_path, monkeypatch):
    path = _song(tmp_path)
    _aligner(monkeypatch)
    with Project.open(path) as p:
        p.set_locks(p.segments()[0].id, ["timing"])
    E.analyze(path)
    with Project.open(path) as p:
        assert float(p.segments()[0].start) == 10.0


def test_pasted_lyrics_replace_what_was_heard(tmp_path, monkeypatch):
    path = _song(tmp_path, [("Held a lantern hi", 10.0), ("waiting for tomorrow", 14.0), ("held the lantern high", 30.0)])
    _aligner(monkeypatch, starts=(10.1, 14.1, 20.0, 30.1), score=lambda i: -5.0 if i == 2 else -0.4)
    res = A.align_lyrics(path, "[Verse]\nHeld the lantern high\nWaiting for tomorrow\nNobody heard this one\n"
                               "Held the lantern high\n", language="en")
    assert res.lines == 4 and res.guessed == 1 and res.refined == 3 and not res.fine_timing_error
    with Project.open(path) as p:
        segs = p.segments()
        assert [s.text_ja for s in segs][:2] == ["Held the lantern high", "Waiting for tomorrow"]
        assert all(s.formatting["lang"] == "en" for s in segs)
        assert [float(segs[i].start) for i in (0, 1, 3)] == pytest.approx([10.1, 14.1, 30.1], abs=0.02)
        assert segs[2].flags[0]["code"] == "lyric_timing_guess"
        assert all(a.end <= b.start for a, b in zip(segs, segs[1:]))


def test_a_verse_missing_from_the_sheet_is_reported(tmp_path, monkeypatch):
    path = _song(tmp_path)
    _aligner(monkeypatch, starts=(10.1, 30.1), others=[[9.0, 9.4], [13.5, 18.0]])
    res = A.align_lyrics(path, "Held the lantern high\nHeld the lantern high", language="en")
    assert res.unlisted == [{"start": 13.5, "end": 18.0, "heard": "Waiting for tomorrow"}]  # a breath is not a verse


def test_the_aligner_finds_what_the_recogniser_missed(tmp_path, monkeypatch):
    path = _song(tmp_path, [("Waiting for tomorrow", 14.0)])
    _aligner(monkeypatch, starts=(2.0, 14.1), score=-1.0)
    res = A.align_lyrics(path, "Carry the river stones\nWaiting for tomorrow", language="en")
    assert res.guessed == 0 and res.refined == 2
    with Project.open(path) as p:
        assert [round(float(s.start), 1) for s in p.segments()] == [2.0, 14.1]


def test_try_harder_leftovers_are_not_the_song(tmp_path):
    path = _song(tmp_path)
    clip = tmp_path / "clip.vocals.wav"
    clip.write_bytes((tmp_path / "x.vocals.wav").read_bytes()[:2000])
    with Project.open(path) as p:
        src = p.segments()[0].source_id
        run = p.start_run(source_id=src, stream_index=0, range_start_ticks=0, range_end_ticks=None,
                          tb=TimeBase(1, 1000), engine="faster-whisper", model="fake", preset="lyrics-en",
                          settings={"candidate_only": True}, audio={"origin": "12", "path": str(clip), "num_samples": 900})
        p.finish_run(run, "done")
        assert A._vocals(p, p.runs(), src) == (tmp_path / "x.vocals.wav", 0.0)


# --- the picture ---------------------------------------------------------------------------------------------

def _row(start, end, text="La la"):
    return LV._Row(text, None, start, end)


def test_two_rows_take_turns():
    rows = [_row(10, 12), _row(12.5, 14), _row(14.2, 16), _row(16.1, 18), _row(30, 32)]
    got = LV._on_screen(rows, read_ahead=True)
    assert [place for _a, _b, place in got] == [0, 1, 0, 1, 0]
    assert got[0][0] == got[1][0] == 8.0  # both lines are there before the singing starts
    assert got[2][0] == got[0][1] and got[2][0] < rows[1].end  # the third is there while the second is sung
    assert got[4][0] == 28.0 and got[3][1] < 28.0  # a long pause clears the screen
    for place in (0, 1):
        same = [(a, b) for a, b, p in got if p == place]
        assert all(b <= c for (_a, b), (c, _d) in zip(same, same[1:]))
    for (a, b, _p), r in zip(got, rows):
        assert a <= r.start and b >= min(r.end, b)


def test_long_lines_are_shown_in_parts_and_fit(tmp_path):
    path = _song(tmp_path, [("Nobody ever told me that the river would remember my name", 10.0)])
    with Project.open(path) as p:
        text, shown = LV.english_ass(p, ("karaoke", "next"), (1920, 1080))
    lines = [x for x in text.splitlines() if x.startswith("Dialogue:")]
    assert len(lines) == len(shown) == 2 and "Upper" in lines[0] and "Lower" in lines[1]
    assert "\\kf" in lines[0] and "\\k" in lines[0]
    assert LV._width("a" * 42) > LV._width("i" * 42)


def test_words_cannot_inject_tags(tmp_path):
    path = _song(tmp_path, [("Held {\\pos(0,0)} high", 10.0)])
    with Project.open(path) as p:
        text, _ = LV.english_ass(p, ("karaoke",), (1920, 1080))
    assert "\\pos" not in text.replace("＼", "")


def test_the_video_asks_for_lines_that_fit_the_language(tmp_path):
    song, pic = tmp_path / "a.wav", tmp_path / "p.png"
    _sound(song)
    pic.write_bytes(b"x")
    for lines in (("romaji",), ("next",), ()):
        with pytest.raises(ValueError, match="karaoke, next"):
            LV.make_lyric_video(LV.LyricVideoRequest(song, pic, tmp_path / "o.mp4", language="en", lines=lines))


def test_only_a_song_heard_in_the_other_language_is_heard_again(tmp_path, monkeypatch):
    from kotowanko.services import transcribe as tsvc
    path = _song(tmp_path)
    song, pic = _sound(tmp_path / "a.wav", 40), tmp_path / "p.png"
    pic.write_bytes(b"x")

    class Heard(Exception):
        pass

    def transcribe(req, *a):
        raise Heard(req.preset)
    monkeypatch.setattr(tsvc, "transcribe", transcribe)
    monkeypatch.setattr(LV, "english_ass", lambda *a, **k: ("", []))
    monkeypatch.setattr(E, "retime", lambda *a, **k: None)
    with Project.open(path) as p, p.edit("a line added by hand") as g:
        seg = p.segments()[0]
        before = seg.snapshot()
        seg.formatting = {}
        g.update(seg, before)

    def make(language):
        LV.make_lyric_video(LV.LyricVideoRequest(song, pic, tmp_path / "o.mp4", project=path, language=language,
                                                 lines=("karaoke",)))
    with pytest.raises(Exception, match="no lyrics were recognised"):  # went on with the lines that are there
        make("en")
    with pytest.raises(Heard, match="^lyrics$"):
        make("ja")


# --- hearing -------------------------------------------------------------------------------------------------

def test_singing_is_found_by_its_loudness(tmp_path):
    import numpy as np
    from types import SimpleNamespace

    from kotowanko.asr import presets
    from kotowanko.services import transcribe as tsvc
    pcm = np.random.default_rng(1).normal(0, 0.0005, 16000 * 30)  # what separation leaves of the music
    for a, b in ((2, 6), (7, 9), (20, 24)):
        n = np.arange(a * 16000, b * 16000)
        pcm[n] += 0.2 * np.sin(2 * np.pi * 300 * n / 16000)
    path = tmp_path / "v.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes((pcm * 32767).astype("<i2").tobytes())
    audio = SimpleNamespace(path=path)
    assert tsvc.loud_regions(audio) == [(1.7, 9.3), (19.7, 24.3)]  # the one-second breath is sung through
    model = SimpleNamespace(path="m")
    settings = presets.get("lyrics-en").settings
    req = tsvc._build_request("faster-whisper", model, audio, settings, 4, {}, None, None)
    assert req["language"] == "en" and req["vad"] is False and req["clip_timestamps"] == [1.7, 9.3, 19.7, 24.3]
    assert "loud_regions" not in req
    plain = tsvc._build_request("faster-whisper", model, audio, dict(settings, audio_variant=None), 4, {}, None, None)
    assert plain["vad"] is True and "clip_timestamps" not in plain  # music would be loud, too
