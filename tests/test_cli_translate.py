import io
import json
import sys

import pytest

from kotowanko import cli
from kotowanko.formats.srt import parse_srt
from kotowanko.project.store import Project

from .fake_llm import fake_llm, payload


@pytest.fixture
def invoke(capsys):
    def run(*args, code=0):
        status = cli.main([*map(str, args), "--json"])
        output = capsys.readouterr()
        assert status == code, output
        return json.loads(output.out)
    return run


def test_stdin(fake_llm, invoke, monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("こんにちは\n元気？"))
    result = invoke("translate", "-")
    assert result["translated"] == 2 and result["model"] == "fake"
    assert result["imported"]["encoding_confidence"] == "pasted"
    with Project.open(result["project"]) as project:
        assert [s.translations["en"]["text"] for s in project.segments()] == ["Hello", "Hello"]


def test_cp932_export(fake_llm, invoke, tmp_path):
    path = tmp_path / "file.txt"
    path.write_bytes("ｱｲ".encode("cp932"))
    result = invoke("translate", path, "--encoding", "cp932", "--export", "txt")
    assert result["imported"]["encoding_confidence"] == "override"
    assert payload(fake_llm.requests[0])["translate"][0]["ja"] == "ｱｲ"
    assert result["exports"][0]["verified"]
    assert (tmp_path / "file.en.txt").read_text(encoding="utf-8") == "Hello\n"


def test_subtitle_export_and_overwrite(fake_llm, invoke, tmp_path):
    path = tmp_path / "x.srt"
    source = "1\n00:00:01,234 --> 00:00:04,567\nこんにちは\n"
    path.write_text(source, encoding="utf-8")
    args = ("translate", path, "--export", "srt")
    dest = tmp_path / "x.en.srt"
    out, = invoke(*args)["exports"]
    assert out["verified"] and out["path"] == str(dest)
    data = dest.read_text(encoding="utf-8")
    event, = parse_srt(data)
    assert (event.start_ms, event.end_ms, event.text) == (1234, 4567, "Hello")
    dest.write_text("keep", encoding="utf-8")
    assert invoke(*args, code=1)["type"] == "FileExistsError"
    assert dest.read_text(encoding="utf-8") == "keep"
    invoke(*args, "--overwrite")
    assert dest.read_text(encoding="utf-8") == data
    assert path.read_text(encoding="utf-8") == source


def test_reject_unknown_provider(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["translate", "-", "--provider", "openai"])
    assert exc.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_missing_file(invoke, tmp_path):
    assert invoke("translate", tmp_path / "missing.txt", code=3)["type"] == "FileNotFoundError"


def test_register_and_list(fake_llm, invoke):
    bad = invoke("models", "add-translator", "remote", "--url", "http://192.0.2.1:8080", code=1)
    assert bad["type"] == "ProviderError" and "loopback" in bad["error"]
    invoke("models", "add-translator", "second", "--url", fake_llm.url, "--format", "plamo", "--default")
    listing = invoke("models", "translators")
    assert listing["default"] == "second"
    assert {m["id"]: (m["format"], m["url"]) for m in listing["models"]} == {
        "fake": ("json-batch", fake_llm.url), "second": ("plamo", fake_llm.url),
    }
