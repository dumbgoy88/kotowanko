"""Japanese songs: which recogniser hears them, the second opinion, and syllable times for heard and corrected lines."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from kotowanko.asr import engines, presets
from kotowanko.project.store import Project
from kotowanko.services import karaoke_timing as K
from kotowanko.services import lyric_align as A
from kotowanko.services import lyrics as L
from kotowanko.services import speech_models
from kotowanko.services import transcribe as T
from kotowanko.timebase import TimeBase

from .conftest import needs_unidic

pytestmark = needs_unidic
TB = TimeBase(1, 1000)


def sung(text, start, step=0.4):
    return text, [(c, start + step * i, start + step * (i + 1)) for i, c in enumerate(text)]


def add_run(p, source, raw, engine, preset, settings):
    run = p.start_run(source_id=source, stream_index=0, range_start_ticks=0, range_end_ticks=200000, tb=TB, engine=engine,
                      model="m", preset=preset, settings=settings, audio={"origin": "0", "num_samples": 3200000})
    ids = [p.add_raw_segment(run, k, round(words[0][1] * 1000), round(words[-1][2] * 1000), TB, text,
                             [{"text": c, "start": a, "end": b} for c, a, b in words], {})
           for k, (text, words) in enumerate(raw)]
    p.finish_run(run, "done", {})
    return run, ids


def song(tmp_path, heard, engine="faster-whisper"):
    """A song as recognised: every raw segment is a line."""
    from kotowanko.project.store import Segment, new_id
    path = tmp_path / "s.koto"
    with Project.create(path) as p:
        with p.tx():
            source = p.add_source(_file(tmp_path / "song.flac"), "q1:x", {})
        run, ids = add_run(p, source, heard, engine, "lyrics", {"lyrics": True, "separator": "roformer"})
        with p.edit("Recognition run") as g:
            for n, ((text, words), raw) in enumerate(zip(heard, ids)):
                g.insert(Segment(id=new_id(), source_id=source, stream_index=0, start_ticks=round(words[0][1] * 1000),
                                 end_ticks=round(words[-1][2] * 1000), tb_num=1, tb_den=1000, text_ja=text, run_id=run,
                                 raw_segment_id=raw, flags=[], review_state="new", seq=n,
                                 formatting={"raw_span": [0, len(text)]}))
    return path


def _file(path):
    path.write_bytes(b"x")
    return path


@pytest.fixture
def second(monkeypatch):
    """What the second recogniser hears; records what it was asked."""
    asked = []

    def ask(raw):
        def transcribe(req, progress=None, cancel=None):
            asked.append(req)
            with Project.open(req.project) as p:
                run, _ = add_run(p, p.sources()[0]["id"], raw, "haas", req.preset,
                                 {"candidate_only": True, **(req.settings or {})})
            return SimpleNamespace(run_id=run)
        monkeypatch.setattr(L.tsvc, "transcribe", transcribe)
        return asked
    monkeypatch.setattr(speech_models, "installed", lambda pack: pack == "haas-ja")
    monkeypatch.setattr(K, "enabled", lambda language="ja": False)
    return ask


def lines(path):
    with Project.open(path) as p:
        return p.segments()


def test_who_hears_a_song(monkeypatch):
    whisper = SimpleNamespace(id="fw:large-v3")
    have = {"packs": set(), "models": [whisper]}
    monkeypatch.setattr(speech_models, "installed", lambda pack: pack in have["packs"])
    monkeypatch.setattr(engines, "discover_models", lambda cfg=None: have["models"])
    assert presets.get("lyrics").engine == "reazonspeech-k2"  # as before without the better separation
    have["packs"] = {"separation-hq", "haas-ja"}
    p = presets.get("lyrics")
    assert (p.id, p.engine, p.settings["language"], p.settings["separator"]) == ("lyrics", "faster-whisper", "ja",
                                                                                 "roformer")
    assert p.settings["loud_regions"] and "segmentation" not in p.settings  # Japanese lines are cut as Japanese
    run = {"engine": "faster-whisper", "settings_json": '{"separator": "roformer"}'}
    assert L._other_hearing(run) == ("haas", {"separator": "roformer"})
    have["packs"].remove("haas-ja")
    assert L._other_hearing(run) is None  # nobody else here
    have["models"] = [SimpleNamespace(id="reazon:k2-v2")]
    assert L._other_hearing(run)[0] == "reazon"
    assert L._other_hearing({**run, "engine": "reazonspeech-k2"})[0] == "accurate"
    assert presets.get("lyrics").engine == "reazonspeech-k2"  # no Whisper large-v3


def test_the_second_opinion_marks_and_does_not_replace(tmp_path, second):
    path = song(tmp_path, [sung("ゆめをみていた", 5), sung("そらへとんでいく", 10), sung("ご視聴ありがとうございました", 20),
                           sung("ありがとうございました。", 30), sung("ご視聴ありがとうございました", 40)])
    asked = second([sung("ゆめをみてた", 5), sung("まちのあかりがきえる", 10)])
    r = L.analyze(path)
    assert (asked[0].preset, asked[0].settings, asked[0].audio_variant) == ("haas", {"separator": "roformer"}, "vocals")
    got = lines(path)
    assert [s.text_ja for s in got] == ["ゆめをみていた", "そらへとんでいく"]  # what Whisper writes over music is gone
    assert (r.lines, r.dropped, r.uncertain, r.repeats, r.rewritten) == (2, 3, 1, 0, 0)
    assert not got[0].flags and got[1].flags[0]["code"] == "uncertain_lyric"
    assert got[1].formatting["candidates"][0]["text"] == "まちのあかりがきえる"
    with Project.open(path) as p:
        assert (p.undo(), p.undo()) == ("Time the lyrics", "Lyrics analysis") and len(p.segments()) == 5


def test_a_thank_you_both_heard_is_sung(tmp_path, second):
    path = song(tmp_path, [sung("ゆめをみていた", 5), sung("ありがとうございました", 10)])
    second([sung("ゆめをみていた", 5), sung("ありがとうございました", 10)])
    assert L.analyze(path).dropped == 0 and len(lines(path)) == 2


def test_without_the_aligner_the_finer_hearing_times_the_lines(tmp_path, second):
    # Whisper stamps the first word where the line before ended
    early = ("ゆめをみていた", [("ゆめ", 1.0, 5.4), ("をみていた", 5.4, 7.4)])
    path = song(tmp_path, [early])
    second([sung("ゆめをみていた", 5)])
    assert L.analyze(path).timed == 0
    seg = lines(path)[0]
    assert abs(float(seg.start) - 5.0) < 0.05 and "timed_text" not in seg.formatting
    assert len(seg.formatting["char_times"]) == len(seg.text_ja)


@pytest.fixture
def aligner(monkeypatch):
    """Finds each line 0.25 s after where the song below has it."""
    sent = []

    def listen(audio, lines, language, progress=None, cancel=None):
        sent.append(lines)
        return [{"times": [x + 0.3 * i for i in range(len(line))], "end": x + 0.3 * len(line), "score": -0.5}
                for x, line in zip((5.25, 10.25, 20.25), lines)], []
    monkeypatch.setattr(K, "enabled", lambda language="ja": True)
    monkeypatch.setattr(K, "listen", listen)
    monkeypatch.setattr(A, "_vocals", lambda proj, runs, sid: (Path("v.wav"), 0.0))
    return sent


def test_heard_lines_are_timed_once_and_corrected_ones_again(tmp_path, aligner):
    path = song(tmp_path, [sung("ゆめをみていた", 5), sung("そらへとんでいく", 10), sung("しずかなよる", 20)], "reazonspeech-k2")
    assert L.retime(path) == 3 and L.retime(path) == 0 and len(aligner) == 1
    first = lines(path)
    assert abs(float(first[0].start) - 5.25) < 0.01 and first[0].formatting["char_times"][1] == pytest.approx(5.55)
    with Project.open(path) as p:
        p.set_text(first[1].id, "うみへとんでいく")  # as long as before: the words count, not their number
        p.set_locks(first[2].id, ["timing"])
        p.set_text(first[2].id, "しずかなあさ")
    assert L.retime(path) == 2 and len(aligner[1]) == 3  # every line goes along, so none takes another's sounds
    again = lines(path)
    assert (again[0].start, again[0].formatting) == (first[0].start, first[0].formatting)
    assert again[1].formatting["timed_text"] == "うみへとんでいく"
    assert again[2].start == first[2].start  # you placed it


def test_pasted_and_imported_lyrics_are_left_alone(tmp_path, aligner):
    path = song(tmp_path, [sung("ゆめをみていた", 5)])
    A.align_lyrics(path, "夢を見ていた")
    n = len(aligner)
    assert L.retime(path) == 0 and len(aligner) == n
    from .test_lyric_video import srt
    assert L.retime(srt(tmp_path, [(1.0, 3.0, "こんにちは")])) == 0


def test_a_failing_aligner_is_reported(tmp_path, second, monkeypatch):
    path = song(tmp_path, [sung("ゆめをみていた", 5)])
    second([sung("ゆめをみていた", 5)])
    monkeypatch.setattr(K, "enabled", lambda language="ja": True)
    monkeypatch.setattr(A, "_vocals", lambda proj, runs, sid: (Path("v.wav"), 0.0))

    def broken(*a, **k):
        raise RuntimeError("out of memory\nmore")
    monkeypatch.setattr(K, "listen", broken)
    r = L.analyze(path)
    assert r.fine_timing_error == "out of memory" and r.lines == 1


def test_settings_over_a_preset_are_for_one_run(monkeypatch, tmp_path):
    from kotowanko.services import variants as V
    seen = {}

    class Stop(Exception):
        pass

    def fake(info, stream, start, end, variant, **k):
        seen.update(k, variant=variant)
        raise Stop
    monkeypatch.setattr(V, "extract_variant", fake)
    monkeypatch.setattr(speech_models, "installed", lambda pack: True)
    monkeypatch.setattr(T.engines, "find_model", lambda *a, **k: SimpleNamespace(engine="haas", id="m"))
    monkeypatch.setattr(T.engines, "engine", lambda *a, **k: SimpleNamespace(available=True, id="haas"))
    stream = SimpleNamespace(kind="audio", time_base=TB, index=1, channels=2, channel_layout="stereo")
    monkeypatch.setattr(T, "probe", lambda p: SimpleNamespace(default_audio=lambda: stream))
    with pytest.raises(Stop):
        T.transcribe(T.TranscribeRequest(media=tmp_path / "a.flac", project=tmp_path / "a.koto", preset="haas",
                                         audio_variant="vocals", settings={"separator": "roformer"}))
    assert (seen["variant"], seen["separator_kind"]) == ("vocals", "roformer")
    assert "separator" not in presets.PRESETS["haas"].settings


def test_a_line_only_the_second_recogniser_heard_is_added(tmp_path, second):
    path = song(tmp_path, [sung("ゆめをみていた", 5), sung("しずかなよる", 30)])
    second([sung("ゆめをみていた", 5), ("そらへとんでいく。まちのあかり。", sung("そらへとんでいく。まちのあかり。", 12, 0.5)[1]),
            sung("しずかなよる", 30), sung("ご視聴ありがとうございました", 40)])
    r = L.analyze(path)
    got = lines(path)
    assert [s.text_ja.rstrip("。") for s in got] == ["ゆめをみていた", "そらへとんでいく", "まちのあかり", "しずかなよる"]
    assert (r.added, r.uncertain, r.lines) == (2, 2, 4)
    assert abs(float(got[1].start) - 12) < 0.05 and abs(float(got[2].start) - 16.5) < 0.05
    assert got[1].review_state == "flagged" and "second recogniser" in got[1].flags[0]["detail"]
    assert len(got[1].formatting["char_times"]) == len(got[1].text_ja)


def test_an_added_line_keeps_its_place_between_rough_neighbours(tmp_path, second):
    # the line after it is stamped seconds early, at the end of the one before
    late = ("しずかなよる", [("しず", 8.0, 30.8), ("かなよる", 30.8, 32.4)])
    path = song(tmp_path, [sung("ゆめをみていた", 5), late])
    second([sung("ゆめをみていた", 5), sung("そらへとんでいく", 12), sung("しずかなよる", 30)])
    L.analyze(path)
    assert [s.text_ja for s in lines(path)] == ["ゆめをみていた", "そらへとんでいく", "しずかなよる"]


def test_other_words_are_no_gap(tmp_path, second):
    path = song(tmp_path, [sung("ゆめをみていた", 5), sung("そらへとんでいく", 12), sung("しずかなよる", 30)])
    second([sung("ゆめをみていた", 5), sung("まちのあかりがきえる", 12), sung("しずかなよる", 30)])
    assert L.analyze(path).added == 0


def test_a_stuck_recogniser_gives_way_to_the_other(tmp_path, second):
    path = song(tmp_path, [sung("ゆめをみていた", 5), sung("ダマ" + "ダ" * 60, 10, 0.1), sung("ララララララララ", 30)])
    second([sung("ゆめをみていた", 5), sung("そらへとんでいく", 12), sung("ララララララララ", 30)])
    L.analyze(path)
    assert [s.text_ja for s in lines(path)] == ["ゆめをみていた", "そらへとんでいく", "ララララララララ"]
    assert not L._is_stuck("パーリラ" * 6) and L._is_stuck("ダマ" + "ダ" * 60)


VERSE = ["ゆめをみていた", "そらへとんでいく", "あのひのうたがきこえる", "しずかなよる"]


def test_a_verse_that_comes_back_is_not_added_twice(tmp_path, second):
    """By the words alone the verse at 40 s was taken for the one at 80 s, and all in between for missing."""
    other = ["まちのあかり", "かぜがふいている"]
    whisper = [sung(x, 40 + 6 * i) for i, x in enumerate(VERSE + other)] + [sung(x, 80 + 6 * i) for i, x in enumerate(VERSE)]
    # the second recogniser runs its lines together, mishears one the first time, and misses the end
    haas = [sung("ゆめみた", 40.5), sung("そらえとんでいくあのひのうたがきこえるしずかなよる", 46.5, 0.6),
            sung("まちのあかりかぜがふいている", 64.5, 0.6), sung("ゆめをみていたそらへとんでいく", 80.5, 0.6),
            sung("あのひのうたがきこえる", 92.5)]
    path = song(tmp_path, whisper)
    second(haas)
    r = L.analyze(path)
    assert (r.added, r.lines) == (0, len(whisper)) and [s.text_ja for s in lines(path)] == [x[0] for x in whisper]
    marked = [s.text_ja for s in lines(path) if any(f["code"] == "uncertain_lyric" for f in s.flags)]
    assert marked == ["しずかなよる"]  # only the very last line was heard once


def test_an_added_line_the_aligner_cannot_find_is_dropped(tmp_path, second, monkeypatch):
    path = song(tmp_path, [sung("ゆめをみていた", 5), sung("しずかなよる", 30)])
    second([sung("ゆめをみていた", 5), sung("そらへとんでいく", 12), sung("まちのあかりがきえる", 20), sung("しずかなよる", 30)])
    asked = []

    def listen(audio, lines, language, progress=None, cancel=None):
        asked.append(len(lines))
        at = {7: (5.0, -0.5), 8: (12.0, -0.7), 10: (13.0, -5.0), 6: (30.0 if len(lines) == 3 else 13.5, -0.5)}
        return [{"times": [at[len(x)][0] + 0.3 * i for i in range(len(x))], "end": at[len(x)][0] + 0.3 * len(x),
                 "score": at[len(x)][1]} for x in lines], []
    monkeypatch.setattr(K, "enabled", lambda language="ja": True)
    monkeypatch.setattr(K, "listen", listen)
    monkeypatch.setattr(A, "_vocals", lambda proj, runs, sid: (Path("v.wav"), 0.0))
    r = L.analyze(path)
    got = lines(path)
    assert [s.text_ja for s in got] == ["ゆめをみていた", "そらへとんでいく", "しずかなよる"] and (r.added, r.lines) == (1, 3)
    assert asked == [4, 3] and float(got[2].start) == 30.0  # its neighbour is no longer pushed aside


def _fill(body):
    """[(centiseconds, text)] of an ASS karaoke body."""
    import re
    return [(int(k), x) for k, x in re.findall(r"\{\\kf?(\d+)\}([^{]*)", str(body))]


def test_romaji_fills_as_it_is_sung():
    text = "今日 ずっと待った"  # きょう ずっと まった
    times = [10.0, 10.6, 11.0, 11.0, 11.4, 11.8, 12.2, 12.6, 13.0]
    got = _fill(L.romaji_body("Kyō zutto matta", text, times, 10.0, 14.0, "kf"))
    assert "".join(x for _k, x in got) == "Kyō zutto matta" and sum(k for k, _x in got) == 400
    assert [x for _k, x in got] == ["Kyō ", "zu", "tto ", "ma", "tta"]  # no tag inside k|yo or t|to
    at = {x: 10 + sum(k for k, _x in got[:i]) / 100 for i, (_k, x) in enumerate(got)}
    assert (at["Kyō "], at["zu"], at["tto "], at["ma"], at["tta"]) == (10.0, 11.0, 11.4, 12.2, 12.6)


def test_romaji_of_your_own_and_without_times():
    text = "しずかなよる"
    times = [5 + 0.5 * i for i in range(6)]
    got = _fill(L.romaji_body("sizuka na {yoru}", text, times, 5.0, 8.0))  # another spelling, and braces
    assert "".join(x for _k, x in got) == "sizuka na ｛yoru｝" and [k for k, _x in got] == [50] * 6
    assert sum(k for k, _x in _fill(L.romaji_body("shizuka na yoru", text, None, 5.0, 8.0))) == 300
    assert sum(k for k, _x in _fill(L.romaji_body("???", text, times, 5.0, 8.0))) == 300  # nothing to match


def test_the_video_fills_both_rows_together(tmp_path):
    from kotowanko.services import lyric_video as V
    path = song(tmp_path, [sung("ゆめをみていた", 5)], "reazonspeech-k2")
    with Project.open(path) as p:
        ass, _shown = V.lyric_ass(p, ("karaoke", "romaji"), (1920, 1080))
        from kotowanko.services.export import export
        saved = export(p, "ass", tmp_path / "x.ass", "karaoke+romaji", overwrite=True)
    rows = {x.split(",")[3]: x.split(",", 9)[9] for x in ass.splitlines() if x.startswith("Dialogue:")}
    japanese, romaji = _fill(rows["Lyric"]), _fill(rows["Romaji"])
    assert japanese[0] == romaji[0] == (50, "")  # both wait for the singer
    assert [x for _k, x in romaji[1:]] == ["Yu", "me ", "o ", "mi", "te ", "i", "ta"]
    assert [k for k, _x in japanese] == [k for k, _x in romaji]
    look = {x.split(",")[0]: x.split(",")[3:5] for x in ass.splitlines() if x.startswith("Style:")}
    assert look["Style: Romaji"] == look["Style: Lyric"]  # the same white to yellow
    text = (tmp_path / "x.ass").read_text()
    assert saved.verified and "{\\k40}Yu{\\k40}me" in text and text.count("&H0060D8FF,&H00FFFFFF") == 2


def test_words_are_read_as_they_are_sung():
    from kotowanko.services.romanize import romanize_text
    said = {"母さんの手紙": "Kā-san no tegami", "お母さん": "Okā-san", "お父さん": "Otō-san", "お兄ちゃん": "Onii-chan",
            "お姉さん": "Onē-san", "父と母": "Chichi to haha", "兄と姉": "Ani to ane",  # on their own as before
            "私の部屋": "Watashi no heya", "明日": "Ashita", "大きな木の下": "Ōkina ki no shita", "空の下で": "Sora no shita de",
            "法の下で": "Hō no moto de", "今日一日": "Kyō ichinichi"}
    assert {k: romanize_text(k) for k in said} == said and romanize_text("四月一日").endswith("tsuitachi")
    assert romanize_text("私の部屋", overrides={"0:私": "ワタクシ"}) == "Watakushi no heya"  # yours comes first
