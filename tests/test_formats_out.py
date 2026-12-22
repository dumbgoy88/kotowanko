from fractions import Fraction as F

import pytest

from kotowanko.formats import ass, lrc, vtt
from kotowanko.project.store import Project, ProjectError
from kotowanko.services import export
from kotowanko.services.importer import import_file

from .conftest import needs_unidic


def test_ass_plain_text_and_generated_tags():
    plain = r"{\p1}a,\N" + "\r\n\nDialogue: fake"
    escaped = r"｛＼p1｝a,＼N\NDialogue: fake"
    assert ass.escape_text(plain) == escaped
    raw = ass.AssRaw(r"{\k20}歌")
    data = ass.write_ass([(F(1, 3), F(2, 3), plain, "Main", 2),
                          (F(1), F(1001, 1000), raw, "Main")],
                         [ass.AssStyle("Main")], title="episode\n[Events]")
    assert data.count("\n[Events]\n") == 1
    first, second = ass.parse_ass(data).events
    assert (first.start_cs, first.end_cs, first.text, first.style) == (33, 67, escaped, "Main")
    assert first.fields["Layer"] == "2"
    assert (second.start_cs, second.end_cs, second.text) == (100, 101, raw)


def test_bilingual_layout_and_scale():
    top = ass.bilingual_styles("top")
    assert [top[k].alignment for k in ("main", "upper", "small")] == [2, 8, 8]
    assert top["small"].fontsize < top["upper"].fontsize < top["main"].fontsize
    stacked = ass.bilingual_styles("stacked", (960, 540))
    assert stacked["upper"].alignment == stacked["main"].alignment == 2
    assert stacked["upper"].margin_v > stacked["main"].margin_v
    assert stacked["main"].fontsize * 2 == top["main"].fontsize


def test_vtt_markup_and_timing():
    text = "<b>&lt; --> 日本語</b>"
    assert vtt.escape_cue(text) == "&lt;b&gt;&amp;lt; --&gt; 日本語&lt;/b&gt;"
    data = vtt.write_vtt([(F(1, 3), F(2, 3), text + "\r\n\n next "),
                          (F(1), F(2), " "), (F(3601), F(3601), "end")])
    assert data.startswith("WEBVTT\n\n") and data.count("-->") == 2
    assert vtt.parse_vtt(data) == [vtt.VttCue(333, 667, text + "\nnext"),
                                   vtt.VttCue(3601000, 3601001, "end")]


def test_lrc_only_clears_long_gaps_and_end():
    data = lrc.write_lrc([(F(1, 3), F(1), "one\ntwo"), (F(5, 2), F(3), "三"),
                          (F(5), F(6), " "), (F(61), F(62), "end")], "Song] A")
    assert data.startswith("[ti:Song) A]\n")
    assert lrc.parse_lrc(data) == [(33, "one two"), (250, "三"), (300, ""), (6100, "end"), (6200, "")]


@pytest.fixture
def project(tmp_path):
    src = tmp_path / "Song.ja.srt"
    src.write_text("1\n00:00:01,000 --> 00:00:02,000\n猫\n", encoding="utf-8")
    with Project.open(import_file(src).project) as p:
        seg, = p.segments()
        with p.edit("Translate") as edit:
            before = seg.snapshot()
            seg.translations = {"en": {"text": "Cat"}}
            edit.update(seg, before)
        yield p


@pytest.mark.parametrize("language", ["en+ja", pytest.param("en+ja+romaji", marks=needs_unidic)])
def test_multilingual_ass(project, tmp_path, language):
    name = export.default_name(project, project.sources()[0]["id"], language, "ass")
    assert name == f"Song.{language.replace('+', '-')}.ass"
    result = export.export(project, "ass", tmp_path / name, language)
    expected = {"Main": "Cat", "Upper": "猫"}
    if "romaji" in language:
        expected["Small"] = "neko"
    assert result.verified and result.events == len(expected)
    events = ass.parse_ass(result.path.read_text()).events
    assert {e.style: e.text.casefold() for e in events} == {k: v.casefold() for k, v in expected.items()}
    assert all((e.start_cs, e.end_cs) == (100, 200) for e in events)


@pytest.mark.parametrize("fmt", ["vtt", "lrc"])
def test_export_and_verify_timing(project, tmp_path, fmt):
    result = export.export(project, fmt, tmp_path / f"out.{fmt}")
    assert result.verified and result.events == 1
    assert export.verify(result.path, fmt, [(F(1), F(2), "猫")])[0]
    assert not export.verify(result.path, fmt, [(F(0), F(2), "猫")])[0]
    if fmt == "lrc":
        assert lrc.parse_lrc(result.path.read_text()) == [(100, "猫"), (200, "")]
    else:
        assert vtt.parse_vtt(result.path.read_text()) == [vtt.VttCue(1000, 2000, "猫")]


@pytest.mark.parametrize("fmt", ["srt", "txt", "vtt", "lrc", "ass"])
def test_language_limits(project, tmp_path, fmt):
    language = "en+ja+romaji+fr" if fmt == "ass" else "en+ja"
    dest = tmp_path / f"out.{fmt}"
    with pytest.raises(ProjectError, match="at most three" if fmt == "ass" else "ASS format"):
        export.export(project, fmt, dest, language)
    assert not dest.exists()


def test_lrc_verify_rejects_changed_lyrics(tmp_path):
    dest = tmp_path / "changed.lrc"
    dest.write_text(lrc.write_lrc([(F(1), F(2), "犬")]))
    assert not export.verify(dest, "lrc", [(F(1), F(2), "猫")])[0]


def test_lrc_untrusted_text_stays_one_lyric():
    data = lrc.write_lrc([(F(1), F(2), "猫\r[00:01.50]犬")])
    assert lrc.parse_lrc(data) == [(100, "猫 [00:01.50]犬"), (200, "")]


def test_sentence_continuation_is_not_reported_untranslated(tmp_path):
    src = tmp_path / "Show.ja.srt"
    src.write_text("1\n00:00:01,000 --> 00:00:02,000\n猫が\n\n2\n00:00:02,000 --> 00:00:03,000\n寝てる\n\n"
                   "3\n00:00:04,000 --> 00:00:05,000\n犬\n", encoding="utf-8")
    with Project.open(import_file(src).project) as p:
        first, second, third = p.segments()
        with p.edit("Translate") as edit:
            for seg, tr in ((first, {"text": "The cat is asleep"}), (second, {"text": "", "cont": True}),
                            (third, {"text": ""})):
                before = seg.snapshot()
                seg.translations = {"en": tr}
                edit.update(seg, before)
        result = export.export(p, "srt", tmp_path / "out.srt", "en")
    assert "1 untranslated line(s)" in result.detail  # the third line only


def test_continuation_extends_its_own_sentence(tmp_path):
    # a line recovered after translating sits inside a sentence: the sentence's English, not the recovered
    # line's, stays up over the rest of the sentence; a piece whose owner is gone shows the sentence itself
    src = tmp_path / "Show.ja.srt"
    src.write_text("1\n00:00:01,000 --> 00:00:02,000\n猫が\n\n2\n00:00:02,000 --> 00:00:02,500\nえっ\n\n"
                   "3\n00:00:02,500 --> 00:00:03,000\n寝てる\n\n4\n00:00:05,000 --> 00:00:06,000\n犬が\n",
                   encoding="utf-8")
    with Project.open(import_file(src).project) as p:
        first, inserted, third, orphan = p.segments()
        unit = [first.id, third.id]
        with p.edit("Translate") as edit:
            for seg, tr in ((first, {"text": "The cat is asleep", "unit": unit}),
                            (inserted, {"text": "Huh?"}),
                            (third, {"text": "", "cont": True, "unit": unit, "unit_text": "The cat is asleep"}),
                            (orphan, {"text": "", "cont": True, "unit": ["gone", orphan.id],
                                      "unit_text": "The dog is"})):
                before = seg.snapshot()
                seg.translations = {"en": tr}
                edit.update(seg, before)
        rows = export.display_rows(p.segments(), "en", p, export.DisplayTiming.off())
    assert rows == [(F(1), F(3), "The cat is asleep"), (F(2), F(5, 2), "Huh?"), (F(5), F(6), "The dog is")]
