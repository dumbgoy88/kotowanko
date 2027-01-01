"""Pasted lyrics: sheet parsing, kana alignment, timing from a recognition run, filler removal."""

import json
from fractions import Fraction

import pytest

from kotowanko.project.store import Project
from kotowanko.services import lyric_align as A
from kotowanko.services.importer import import_file
from kotowanko.services.lyrics import karaoke_text
from kotowanko.timebase import TimeBase

from .conftest import needs_unidic

pytestmark = needs_unidic

SHEET = """I was dreaming
ゆめをみていた
Yume o mite ita
Flying into the sky
そらへとんでいく
Sora e tonde iku

KNOCK KNOCK KNOCK
A quiet night
しずかなよる
Shizuka na yoru
"""


def test_interleaved_sheet():
    got = [(x.ja, x.en, x.sung_english) for x in A.parse_lyrics(SHEET)]
    assert got == [("ゆめをみていた", "I was dreaming", False),
                   ("そらへとんでいく", "Flying into the sky", False),
                   ("KNOCK KNOCK KNOCK", None, True),
                   ("しずかなよる", "A quiet night", False)]


def test_site_paste_drops_headers_and_recommendations():
    paste = ("[うた「テスト」 歌詞]\n\n[ヴァース1]\n夢を見た\n空へ\nYou might also like\nほかのうた (Other)\n"
             "だれか (Someone)\nSome Song\nSomeone\n[Chorus]\nLa la la\nもっと沢山の歌詞は ※ Mojim.com\n"
             "しずかなよる\n【サビ】\n星\n12Embed\n")
    got = A.parse_lyrics(paste)
    assert [x.ja for x in got] == ["夢を見た", "空へ", "La la la", "しずかなよる", "星"]
    assert [x.sung_english for x in got] == [False, False, True, False, False]


def test_plain_sheet_keeps_every_line():
    got = A.parse_lyrics("夢を見た\nOh baby\n\n空へ\n")
    assert [x.ja for x in got] == ["夢を見た", "Oh baby", "空へ"] and not any(x.en for x in got)


def test_kana_reads_english_the_japanese_way_and_lengthens_vowels():
    assert [u for u, _ in A._kana("KNOCK ありがとう")] == list("ノックアリガトオ")
    assert A.latin_kana("check") == "チェック" and A.latin_kana("night") == "ナイト"


def test_align_finds_lyrics_among_noise():
    match, _ = A.align(list("アリガトオ"), list("エエアリカトオネ"))
    assert match == [2, 3, 4, 5, 6]  # カ for ガ still lines up (same vowel)


def _song(tmp_path, raw, lines=("仮",)):
    """A project with a recognition run whose raw segments are ``raw``: (text, [(char, start, end)])."""
    srt = tmp_path / "s.srt"
    srt.write_text("".join(f"{i + 1}\n00:00:0{i},000 --> 00:00:0{i},500\n{t}\n\n" for i, t in enumerate(lines)),
                   encoding="utf-8")
    path = import_file(srt, tmp_path / "s.koto").project
    with Project.open(path) as p:
        seg = p.segments()[0]
        tb = TimeBase(1, 1000)
        run = p.start_run(source_id=seg.source_id, stream_index=seg.stream_index, range_start_ticks=0,
                          range_end_ticks=None, tb=tb, engine="reazonspeech-k2", model="m", preset="lyrics",
                          settings={"lyrics": True}, audio={"origin": "0"})
        for k, (text, words) in enumerate(raw):
            p.add_raw_segment(run, k, round(words[0][1] * 1000), round(words[-1][2] * 1000), tb, text,
                              [{"text": c, "start": a, "end": b} for c, a, b in words], {})
        p.finish_run(run, "done", {})
    return path


def test_align_lyrics_times_lines_and_characters(tmp_path):
    heard = [("ゆめのなかで", [(c, 10 + 0.4 * i, 10.4 + 0.4 * i) for i, c in enumerate("ゆめのなかで")]),
             ("はい", [("は", 15.0, 15.3), ("い", 15.3, 15.6)]),
             ("そらへとぶ", [(c, 20 + 0.5 * i, 20.5 + 0.5 * i) for i, c in enumerate("そらへとぶ")])]
    path = _song(tmp_path, heard)
    res = A.align_lyrics(path, "夢の中で\n空へ飛ぶ\n♪♪♪\n")
    assert res.lines == 3 and res.matched > 0.9
    with Project.open(path) as p:
        segs = p.segments()
        assert [s.text_ja for s in segs] == ["夢の中で", "空へ飛ぶ", "♪♪♪"]
        assert abs(float(segs[0].start) - 10.0) < 0.05 and abs(float(segs[1].start) - 20.0) < 0.05
        assert segs[2].flags and segs[2].flags[0]["code"] == "lyric_timing_guess"
        times = segs[1].formatting["char_times"]
        assert len(times) == len("空へ飛ぶ") and times == sorted(times)
        assert karaoke_text(p, segs[1]).startswith("{\\k")
        assert p.undo() == "Paste lyrics" and [s.text_ja for s in p.segments()] == ["仮"]


def test_whisper_first_word_glitch(tmp_path):
    # 幸 stamped at the segment start, then five seconds of nothing before せ
    heard = [("幸せ", [("幸", 21.6, 21.8), ("せ", 27.0, 27.3)])]
    path = _song(tmp_path, heard)
    with Project.open(path) as p:
        run = p.runs()[-1]["id"]
        sounds = A.heard_sounds(p, run)
    assert sounds[0][0] == "シ" and sounds[0][1] > 26


def test_filler_heard_once_is_removed(tmp_path, monkeypatch):
    from kotowanko.services import lyrics as L
    assert L._is_filler("はい…") and not L._is_filler("はいけい")


def test_roformer_stft_round_trip():
    import importlib.util

    import numpy as np
    from pathlib import Path
    path = Path(A.__file__).resolve().parent.parent / "workers" / "roformer_worker.py"
    spec = importlib.util.spec_from_file_location("roformer_worker", path)
    w = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w)
    x = np.random.default_rng(0).standard_normal(w.CHUNK).astype(np.float32)
    win = w._window(np)
    spec_ = w.stft(np, x, win)
    assert spec_.shape == (1025, 801)  # what the model expects for an 8 s chunk
    assert np.max(np.abs(w.istft(np, spec_, win, w.CHUNK) - x)) < 1e-4


def test_separator_is_opt_in(monkeypatch):
    from kotowanko import paths
    from kotowanko.services import speech_models, variants
    monkeypatch.setattr(speech_models, "installed", lambda pack: True)
    monkeypatch.setattr(paths, "load_config", lambda: {})
    assert variants.separator() == "spleeter"
    monkeypatch.setattr(paths, "load_config", lambda: {"lyrics": {"separator": "roformer"}})
    assert variants.separator() == "roformer"


def test_kana_reads_digits_and_respects_spaces():
    # a space is a phrase break: without it UniDic joins ホラ+蓋 into 法螺貝 (horagai)
    assert "".join(u for u, _ in A._kana("ホラ 蓋を開けたら")) == "ホラフタオアケタラ"
    assert "".join(u for u, _ in A._kana("ホラ 20世紀の")) == "ホラニジュウセエキノ"
    assert "".join(u for u, _ in A._kana("3つの夢")) == "ミッツノユメ"
    assert [c for _u, c in A._kana("20世紀")][:4] == [0, 0, 1, 1]  # the digits' sounds point into "20"


def test_singing_missing_from_the_sheet_is_reported(tmp_path):
    chant = "ぱぴぷぺぽ" * 3
    heard = [("ゆめのなかで", [(c, 10 + 0.4 * i, 10.4 + 0.4 * i) for i, c in enumerate("ゆめのなかで")]),
             (chant, [(c, 14 + 0.6 * i, 14.6 + 0.6 * i) for i, c in enumerate(chant)]),
             ("そらへとぶ", [(c, 26 + 0.5 * i, 26.5 + 0.5 * i) for i, c in enumerate("そらへとぶ")])]
    res = A.align_lyrics(_song(tmp_path, heard), "夢の中で\n空へ飛ぶ\n")
    assert len(res.unlisted) == 1 and res.unlisted[0]["heard"] == chant
    assert 13.5 < res.unlisted[0]["start"] < 15 and 22 < res.unlisted[0]["end"] < 23.5
    with Project.open(res.project) as p:
        first, second = p.segments()
    assert float(first.end) < 14.5 and abs(float(second.start) - 26.0) < 0.05


def test_lines_are_kept_out_of_unlisted_singing():
    timed = [(10.0, 30.0, [10.0, 11.0, 12.0], False),  # sung 10–12, then shown on through 15–25
             (16.0, 28.0, [16.0, 20.0, 26.0, 27.0], False)]  # first sounds pulled into 15–25
    early = A._around_unlisted(timed, [(15.0, 25.0)])
    assert early == {1}
    assert timed[0][:2] == (10.0, 15.0)
    s, e, ct, _g = timed[1]
    assert s == 25.0 and ct[0] == 25.0 and ct[2:] == [26.0, 27.0] and e == 28.0


@needs_unidic
@pytest.mark.parametrize("apart", ["", "\n"])
@pytest.mark.parametrize("order", ["jre", "ejr", "rje", "jer", "rej", "erj"])
def test_every_order_of_romaji_and_translation(order, apart):
    lines = {"j": ["雨の駅で待つ", "夜の歌が聞こえる", "傘を閉じた"], "r": ["ame no eki de matsu", "yoru no uta ga kikoeru",
             "kasa wo tojita"], "e": ["Waiting at the station", "I hear a song at night", "I closed my umbrella"]}
    sheet = "\n".join("\n".join(group) + apart for group in zip(*(lines[c] for c in order)))
    assert [(x.ja, x.en) for x in A.parse_lyrics(sheet)] == list(zip(lines["j"], lines["e"]))
