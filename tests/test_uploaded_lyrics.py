"""Subtitles by a video's uploader as lyrics: read, told apart from other text, and placed. All songs are invented."""

import time

import pytest

from kotowanko.project.store import Project
from kotowanko.services import lyric_align as A
from kotowanko.services import uploaded_lyrics as U
from kotowanko.services import youtube

from .conftest import needs_unidic

SONG = [(10.0, 13.0, "雨の駅で君を待つ"), (13.0, 16.0, "傘は閉じたまま"), (18.0, 21.0, "電車が歌い出す"), (21.0, 24.0, "夜を越えてゆけ")]


def vtt(*cues):
    def clock(t):
        return f"00:{int(t) // 60:02d}:{t % 60:06.3f}"
    return "WEBVTT\nKind: captions\nLanguage: ja\n\n" + "\n\n".join(f"{clock(a)} --> {clock(b)}\n{x}" for a, b, x in cues)


def heard(*lines):
    """What a recogniser makes of lines sung at these times: their sounds, evenly spread."""
    out = []
    for a, b, x in lines:
        said = [u for u, _c in A._kana(x)]
        out += [(u, a + (b - a) * i / len(said), a + (b - a) * (i + 1) / len(said)) for i, u in enumerate(said)]
    return out


def one(text):
    (lines,) = U.read(text, "ja")  # one place on the screen
    return lines


def texts(lines):
    return [x.ja for x in lines]


def test_reading_cues():
    lines = one(vtt((20, 22, "三つ目&amp;最後"), (10, 12, "♪ 一つ目 ♪"), (12, 16, "<c.red>⼆つ⽬</c>\nその続きです"),
                       (15.5, 16.5, "⼆つ⽬\nその続きです"), (30, 32, "♪～")))
    assert texts(lines) == ["一つ目", "二つ目", "その続きです", "三つ目&最後"]  # in time, without notes and markup
    assert [x.at for x in lines] == [(10.0, 12.0), (12.0, 16.5), (12.0, 16.5), (20.0, 22.0)]


def test_lines_that_roll_up_are_read_once_and_repeats_stay():
    rolling = vtt((1, 3, "あか"), (3, 5, "あか\nしろ"), (5, 7, "しろ\nくろ"), (7, 9, "くろ"), (9, 11, "くろ"))
    assert texts(one(rolling)) == ["あか", "しろ", "くろ", "くろ", "くろ"]


def test_romaji_and_translation_in_a_cue():
    lines = one(vtt((1, 4, "雨の駅\name no eki\nThe station in the rain"), (4, 8, "夜の歌\nyoru no uta\nA song of the night")))
    assert [(x.ja, x.en) for x in lines] == [("雨の駅", "The station in the rain"), ("夜の歌", "A song of the night")]
    assert lines[1].at[0] == 4.0


@needs_unidic
def test_credits_go_and_what_is_sung_stays():
    lines = one(vtt((2, 5, "作詞・作曲：山田\n「雨の駅」"), (6, 8, "Vocals\nはなこ"), *SONG, (24, 27, "誰にも聞こえない声")))
    fit = U.compare(lines, heard(*SONG), [(9.8, 27.0)], "ja")
    assert texts(fit.lines) == [x for *_t, x in SONG] + ["誰にも聞こえない声"]  # sung, as the voice shows, but not recognised
    assert fit.sung == pytest.approx(0.78, abs=0.05) and fit.whole == 1.0
    quiet = U.compare(lines, heard(*SONG), [(9.8, 24.0)], "ja")
    assert texts(quiet.lines) == [x for *_t, x in SONG] and quiet.sung == 1.0
    humming = U.compare(lines, heard(*SONG), [(0.0, 24.0)], "ja")  # a voice, but no words, under the credits
    assert texts(humming.lines) == [x for *_t, x in SONG]
    over = one(vtt((9, 12, "作詞：山田"), *SONG))  # a credit while the singing has started
    assert texts(U.compare(over, heard(*SONG), [(9.8, 24.0)], "ja").lines) == [x for *_t, x in SONG]


@needs_unidic
def test_a_translation_under_each_line_becomes_its_english():
    both = [(a, b, f"{x}\n{en}") for (a, b, x), en in zip(SONG, ("I wait for you", "My umbrella stays shut", "The train starts to sing",
                                                               "Go beyond the night"))]
    fit = U.compare(one(vtt(*both)), heard(*SONG), [(9.8, 24.0)], "ja")
    assert [(x.ja, x.en) for x in fit.lines][1] == ("傘は閉じたまま", "My umbrella stays shut") and len(fit.lines) == 4
    assert fit.sung == 1.0


@pytest.fixture
def song(tmp_path, monkeypatch):
    """A project whose song was heard as SONG; ``pick`` with subtitles."""
    path = tmp_path / "song.koto"
    Project.create(path).close()
    monkeypatch.setattr(U, "_song_runs", lambda proj, source: [{"id": "r", "source_id": "s"}])
    monkeypatch.setattr(U, "_loud", lambda proj, runs: [(9.0, 25.0)])
    sounds = {"ja": heard(*SONG)}
    monkeypatch.setattr(A, "heard_sounds", lambda proj, run: sounds["ja"])

    def pick(*files):
        paths = []
        for k, text in enumerate(files):
            paths.append(tmp_path / f"{k}.vtt")
            paths[-1].write_text(text)
        return U.pick(path, paths, "ja")
    return pick


@needs_unidic
def test_only_what_is_sung_is_used(song):
    assert song() is None
    found = song(vtt(*SONG))
    assert texts(found.lines) == [x for *_t, x in SONG] and "4 lines" in found.note
    translated = vtt((10, 13, "あなたが恋しくてたまらない"), (13, 16, "もう何も要りません"), (18, 21, "さようならは言わないで"),
                     (21, 24, "朝になれば忘れる"))
    found = song(translated)
    assert found.lines is None and "not what is sung" in found.note
    assert texts(song(translated, vtt(*SONG)).lines) == [x for *_t, x in SONG]  # of two, the right one
    found = song(vtt(SONG[0]))
    assert found.lines is None and "leave out much" in found.note
    found = song(vtt((10, 13, "ame no eki de kimi wo matsu")))  # romaji is not what the lyric line should show
    assert found.lines is None and "no lyrics" in found.note


def test_a_guessed_line_goes_where_its_subtitle_is():
    lines = [A.LyricLine("あいう", at=(1.0, 2.0)), A.LyricLine("かきく", at=(5.0, 8.0)), A.LyricLine("さしす", at=(9.0, 10.0)),
             A.LyricLine("たちつ", at=(3.0, 4.0)), A.LyricLine("なに", at=(12.0, 15.0)), A.LyricLine("ぬ", at=(12.0, 15.0))]
    timed = [(1.1, 2.0, [1.1, 1.4, 1.7], False), (2.0, 2.5, [2.0, 2.1, 2.2], True), (9.1, 10.0, [9.1, 9.4, 9.7], False),
             (10.0, 10.5, [10.0, 10.1, 10.2], True), (10.5, 10.8, [10.5, 10.6], True), (10.8, 10.9, [10.8], True)]
    A._to_cues(lines, timed)
    assert timed[0][0] == 1.1 and timed[1] == (5.0, 8.0, [5.0, 6.0, 7.0], True)  # placed, and still flagged
    assert timed[3][0] == 10.0  # its subtitle would put it before the line before it
    assert timed[4] == (12.0, 14.0, [12.0, 13.0], True) and timed[5] == (14.0, 15.0, [14.0], True)  # one cue, shared


def test_a_line_far_from_its_subtitle_goes_back_to_it():
    lines = [A.LyricLine("あい", at=(1.0, 3.0)), A.LyricLine("かき", at=(20.0, 22.0)), A.LyricLine("さし", at=(22.0, 24.0))]
    timed = [(2.4, 3.0, [2.4, 2.7], False), (9.0, 10.0, [9.0, 9.5], False), (21.9, 24.0, [21.9, 23.0], False)]
    A._to_cues(lines, timed)  # the first starts late in its cue, the last a little early: the aligner knows better
    assert timed[0][0] == 2.4 and timed[1] == (20.0, 22.0, [20.0, 21.0], True) and timed[2][0] == 21.9


def test_which_files_are_a_songs_subtitles(tmp_path):
    folder = youtube.folder()
    folder.mkdir(parents=True)
    song = folder / "Rain [abcDEF-_123].mkv"
    for name in (".mkv", ".ja.vtt", ".ja-x1_Y.vtt", ".en-US.vtt", ".jav.vtt"):
        (folder / f"Rain [abcDEF-_123]{name}").write_bytes(b"x")
    (folder / "Rain [other-_1234].ja.vtt").write_bytes(b"x")
    assert [f.name[19:] for f in youtube.subtitles(song, "ja")] == ["ja-x1_Y.vtt", "ja.vtt"]
    assert [f.name[19:] for f in youtube.subtitles(song, "en")] == ["en-US.vtt"]
    assert youtube.subtitles(tmp_path / song.name, "ja") == []


@needs_unidic
def test_animated_subtitles_in_layers(song):
    """Once per syllable in new colours, the kana above, a translation beside it, a second singer's line elsewhere."""
    def steps(a, b, text, n=4):
        for k in range(n):
            at = len(text) * k // n
            yield a + (b - a) * k / n, a + (b - a) * (k + 1) / n, f"<c.pink>\u200b{text[:at]}</c><c.white>{text[at:]}\u200b</c>"
    kana = ["あめのえきで きみをまつ", "かさは とじたまま", "でんしゃがうたいだす"]
    meant = ["I wait for you at the station", "With my umbrella shut", "And the train starts to sing"]
    cues = []
    for (a, b, text), k, en in zip(SONG, kana, meant):
        cues += [(x, y, s, "") for x, y, s in steps(a, b, text)] + [(x, y, s, " line:0%") for x, y, s in steps(a, b, k)]
        cues.append((a, b, en, " line:0% position:59%"))
    cues += [(*c, " position:20%") for c in steps(*SONG[3])]
    body = "WEBVTT\n\n" + "\n\n".join(f"00:00:{a:06.3f} --> 00:00:{b:06.3f}{where}\n{x}" for a, b, x, where in cues)
    assert [texts(x) for x in U.read(body, "ja")] == [[x for *_t, x in SONG[:3]], kana, meant, [SONG[3][2]]]
    found = song(body)
    assert texts(found.lines) == [x for *_t, x in SONG] and found.lines[0].at == (10.0, 13.0)


def test_what_reads_like_a_credit():
    for x in ("作詞・作曲：山田", "詞/曲 : Yamada", "Lyrics by Y. Yamada", "Music & Lyrics : Hanako", "Lyrics, Music & Arrangement", "Vocals", "歌：はなこ"):
        assert U._CREDIT.match(x), x
    for x in ("歌を歌おう", "Music in the night", "絵に描いた空", "Words fail me again", "詞が見つからない"):
        assert not U._CREDIT.match(x), x
    t0 = time.monotonic()
    assert not U._CREDIT.match("歌" + "と" * 5000 + "!") and time.monotonic() - t0 < 1  # files are strangers' work
