"""Exercise the real argument parser and local subtitle import/export."""
import io
import json
from pathlib import Path

from kotowanko.cli import main
from kotowanko.formats.srt import parse_srt

from .conftest import needs_unidic


@needs_unidic
def test_text(capsys):
    assert main(["romanize", "--text", "学校へ行く。"]) == 0
    assert capsys.readouterr().out.strip() == "Gakkō e iku."


@needs_unidic
def test_stdin(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO("猫がいる。\n\n東京です。"))
    assert main(["romanize", "-"]) == 0
    assert capsys.readouterr().out == "Neko ga iru.\n\nTōkyō desu.\n"


@needs_unidic
def test_hiragana(capsys):
    assert main(["romanize", "--text", "学校へ行く。", "--kana", "hiragana"]) == 0
    assert capsys.readouterr().out.strip() == "がっこうへいく。"


@needs_unidic
def test_text_json(capsys):
    assert main(["romanize", "--text", "東京です。", "--json", "--system", "kunrei",
                 "--long-vowels", "circumflex", "--no-capitalize", "--no-hyphen"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["text"] == "東京です。"
    assert data["romaji"] == "tôkyô desu."
    assert data["options"] == {"system": "kunrei", "long_vowels": "circumflex",
                               "capitalize": False, "hyphenate_honorifics": False}


@needs_unidic
def test_srt_default_name_and_json(tmp_path, capsys):
    src = tmp_path / "Episode 01.ja.srt"
    original = "1\n00:00:01,234 --> 00:00:04,567\n東京です。\n".encode()
    src.write_bytes(original)
    assert main(["romanize", str(src), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    dest = tmp_path / "Episode 01.romaji.srt"
    assert Path(data["project"]).is_file()
    assert data["romanized"] == 1 and data["locked_kept"] == 0
    assert data["options"]["system"] == "hepburn"
    result = data["export"]
    assert Path(result["path"]) == dest
    assert result["verified"] and result["events"] == 1
    assert (result["language"], result["format"]) == ("romaji", "srt")
    cue, = parse_srt(dest.read_text(encoding="utf-8"))
    assert (cue.start_ms, cue.end_ms, cue.text) == (1234, 4567, "Tōkyō desu.")
    assert src.read_bytes() == original


@needs_unidic
def test_cp932_txt(tmp_path):
    src = tmp_path / "台本.txt"
    original = "東京です。\r\n猫がいる。\r\n".encode("cp932")
    src.write_bytes(original)
    assert main(["romanize", str(src), "--encoding", "cp932"]) == 0
    dest = tmp_path / "台本.romaji.txt"
    assert dest.read_text(encoding="utf-8") == "Tōkyō desu.\nNeko ga iru.\n"
    assert src.read_bytes() == original


@needs_unidic
def test_refuses_overwrite(tmp_path, capsys):
    src = tmp_path / "sample.txt"
    src.write_text("猫がいる。", encoding="utf-8")
    dest = tmp_path / "sample.romaji.txt"
    dest.write_bytes(b"manual edits")
    assert main(["romanize", str(src)]) == 1
    assert str(dest) in capsys.readouterr().err
    assert dest.read_bytes() == b"manual edits"


@needs_unidic
def test_missing_file(tmp_path, capsys):
    missing = tmp_path / "absent.srt"
    assert main(["romanize", str(missing)]) == 3
    assert str(missing) in capsys.readouterr().err


def test_unavailable_dictionary(tmp_path, monkeypatch, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("KOTOWANKO_UNIDIC_DIR", str(empty))
    assert main(["romanize", "--text", "猫"]) == 3
    assert "morphology unavailable" in capsys.readouterr().err
