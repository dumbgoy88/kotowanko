import json
from pathlib import Path

import pytest

from kotowanko.project.store import Project, ProjectError
from kotowanko.services.export import export
from kotowanko.services.importer import import_file
from kotowanko.services.translate import TranslateRequest, translate_project

from .fake_llm import fake_llm, payload
from .test_cli_translate import invoke

SOURCE = (Path(__file__).parent / "fixtures/styled.ass").read_text(encoding="utf-8").rstrip()
JA = r"{\an8}{\i1}こんにちは\N世界{\i0}"
EN = r"{\an8}{\i1}Hello,\Nworld{\i0}"


def reply(body):
    row, = payload(body)["translate"]
    assert row["ja"] == "こんにちは ⟦0⟧ 世界" and row["speaker"] == "花"
    return json.dumps({"translations": [{"id": row["id"], "text": "Hello, ⟦0⟧ world"}]})


@pytest.mark.parametrize("encoding", ["utf-8-sig", "cp932", "utf-16", "utf-16-be", "iso2022_jp"])
def test_preserve(fake_llm, tmp_path, invoke, encoding):
    path = tmp_path / "file.ass"
    text = SOURCE.replace("\n", "\r\n", 10)
    path.write_bytes(text.encode(encoding))
    fake_llm.respond = reply
    result = invoke("translate", path, "--encoding", encoding, "--export", "ass")
    assert result["translated"] == 1 and result["exports"][0]["verified"]
    assert path.read_bytes() == text.encode(encoding)
    assert (tmp_path / "file.en.ass").read_bytes() == text.replace(JA, EN).encode(encoding)
    assert len(fake_llm.requests) == 1 and not payload(fake_llm.requests[0])["context_after"]
    with Project.open(result["project"]) as project:
        dialog, song = project.segments()
        assert (dialog.start_ticks, dialog.end_ticks, dialog.tb_num, dialog.tb_den) == (312, 509, 1, 100)
        assert dialog.text_ja == "こんにちは\n世界" and dialog.speaker == "花"
        assert dialog.formatting == dict(ass_kind="dialogue", layer="2", name="花", style="Main",
                                         line_no=8, ass_text=JA, hidden=False)
        assert not song.translations
        rows = sorted(project.segments(include_hidden=True), key=lambda s: s.seq)
        assert [s.formatting["ass_kind"] for s in rows] == ["dialogue", "sign", "comment", "sign", "karaoke"]
        with pytest.raises(ProjectError, match="source"):
            export(project, "ass", path, "en", overwrite=True)
    path.unlink()
    dest = tmp_path / "both.ass"
    out, = invoke("export", result["project"], "--format", "ass", "--languages", "en+ja", "--output", dest)
    assert out["verified"] and out["events"] == 5
    assert dest.read_bytes() == text.replace(JA, EN + r"\N{\r}" + JA).encode(encoding)


def test_ssa_karaoke_and_lost_tokens(fake_llm, tmp_path, invoke):
    path = tmp_path / "file.ssa"
    source = SOURCE.replace("Layer,", "Marked,").replace("Name, Margin", "Actor, Margin")
    path.write_text(source, encoding="utf-8")
    result = invoke("translate", path, "--include-karaoke", "--export", "ass")
    assert result["translated"] == 2 and "lost formatting" in str(result["flagged"])
    assert (tmp_path / "file.en.ass").read_text() == source.replace("歌", "Hello")
    assert payload(fake_llm.requests[0])["translate"][0]["speaker"] == "花"


def test_invented_controls_not_exported(fake_llm, tmp_path):
    path = tmp_path / "file.ass"
    path.write_text(SOURCE)
    project = import_file(path).project
    fake_llm.respond = lambda body: json.dumps({"translations": [
        {"id": payload(body)["translate"][0]["id"], "text": "Hi⟦0⟧{\\p1}x\nDialogue: bad"}]})
    translate_project(TranslateRequest(project))
    with Project.open(project) as p:
        out = export(p, "ass", tmp_path / "out.ass", "en")
        assert out.verified and "formatting mismatch" in out.detail
        assert out.path.read_text() == SOURCE


def test_ass_memory_keeps_destination_style(fake_llm, tmp_path):
    from kotowanko.services.translate import approve_translation

    fake_llm.respond = reply
    path = tmp_path / "Show - 01.ass"
    path.write_text(SOURCE)
    first = import_file(path).project
    translate_project(TranslateRequest(first))
    with Project.open(first) as p:
        approve_translation(p, p.segments()[0].id, "en")
    path = tmp_path / "Show - 02.ass"
    path.write_text(SOURCE.replace(r"\an8", r"\an2"))
    second = import_file(path).project
    assert translate_project(TranslateRequest(second)).reused == 1
    assert len(fake_llm.requests) == 1
    with Project.open(second) as p:
        out = export(p, "ass", tmp_path / "second.ass", "en")
        assert out.verified
        assert out.path.read_text() == SOURCE.replace(JA, EN).replace(r"\an8", r"\an2")
