from pathlib import Path

import pytest

from kotowanko.project.store import Project, ProjectError
from kotowanko.services.export import default_name, export
from kotowanko.services.importer import import_file, import_text


def test_cp932_subtitles(tmp_path):
    folder = tmp_path / "日本語 字幕"
    folder.mkdir()
    path = folder / "Episode01.ja.srt"
    data = "1\r\n00:00:02,345 --> 00:00:04,567\r\n髙橋さん①\r\n".encode("cp932")
    path.write_bytes(data)
    result = import_file(path)
    assert result.timed and result.encoding == "cp932" and result.segments == 1
    with Project.open(result.project) as project:
        cue, = project.segments(result.source_id)
        assert (cue.start_ticks, cue.end_ticks, cue.tb_den, cue.text_ja) == (2345, 4567, 1000, "髙橋さん①")
        assert default_name(project, result.source_id, "en", "srt") == "Episode01.en.srt"
    assert path.read_bytes() == data


@pytest.mark.parametrize("encoding", ["cp932", "euc_jp"])
def test_untimed_paragraphs(tmp_path, encoding):
    path = tmp_path / "日本語 台本.txt"
    text = "こんにちは。\n日本語の字幕です。\n\nさようなら。\n"
    path.write_bytes(text.replace("\n", "\r\n").encode(encoding))
    result = import_file(path)
    assert not result.timed and result.encoding == encoding and result.segments == 3
    with Project.open(result.project) as project:
        rows = project.segments()
        assert [s.text_ja for s in rows] == ["こんにちは。", "日本語の字幕です。", "さようなら。"]
        assert all(s.formatting["untimed"] for s in rows)
        assert [s.formatting.get("para_break_before", False) for s in rows] == [False, False, True]
        with pytest.raises(ProjectError, match="no timing"):
            export(project, "srt", tmp_path / "out.srt")
        out = export(project, "txt", tmp_path / "out.txt")
        assert out.verified and out.events == 3
        assert out.path.read_text(encoding="utf-8") == text


def test_pasted_text(tmp_path):
    text = " 春 \r\r夏\n"
    result = import_text(text, tmp_path / "貼り付け.koto")
    assert result.encoding_confidence == "pasted" and not result.timed
    with Project.open(result.project) as project:
        assert Path(project.source(result.source_id)["path"]).read_bytes() == text.encode("utf-8")
        first, second = project.segments()
        assert (first.text_ja, second.text_ja) == ("春", "夏")
        assert second.formatting["para_break_before"]
