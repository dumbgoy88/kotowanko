import gzip
import json
import threading
from pathlib import Path

import pytest

from kotowanko import cli
from kotowanko.japanese import dictionary as d, morph
from kotowanko.japanese.romaji import Token
from kotowanko.project.store import Project
from kotowanko.services import glossary
from kotowanko.services.importer import import_text
from kotowanko.services.translate import set_manual_translation
from .conftest import needs_unidic

SOURCES = {key: Path(__file__).parent / "fixtures" / f"{key}.xml" for key in d.SOURCES}


@pytest.fixture(autouse=True)
def isolate_dictionary(monkeypatch):
    monkeypatch.delenv("KOTOWANKO_DICT_DIR", raising=False)


@pytest.fixture
def installed():
    return d.install(sources=SOURCES)


def test_lookup(installed):
    assert d.available() == (True, str(installed))
    assert d.info()["counts"] == {"JMdict": 6, "JMnedict": 3, "KANJIDIC2": 2}
    assert "CC BY-SA" in (installed.parent / "LICENSE.txt").read_text()
    assert d.install() == installed
    assert d.install(sources=SOURCES, progress=lambda *_: pytest.fail("unnecessary rebuild")) == installed
    assert d.lookup("アウ") == d.lookup("あう")
    assert [e.id for e in d.lookup("アウ")] == [1, 4]
    assert d.lookup("合う", "アウ", limit=1)[0].id == 4
    entry = d.lookup("会う")[0]
    assert entry.common and entry.restrictions == {"あう": ["会う"]}
    assert entry.senses[1] == d.Sense(["Godan verb"], ["see"], ["rare"], ["social"], ["local"], ["会う"], ["あう"])
    assert d.lookup_token(Token("トレーナー", "", lemma="トレーナー-trainer"))[0].id == 5
    assert d.lookup_token(Token("猫", "", lemma="missing"))[0].id == 6
    assert d.jisho_url("猫/") == "https://jisho.org/search/%E7%8C%AB%2F"


@needs_unidic
@pytest.mark.parametrize("text,word", [("会っ", "会う"), ("食べた", "食べる"), ("高かった", "高い")])
def test_inflections(installed, text, word):
    assert d.lookup_token(morph.tokenize(text)[0])[0].kanji == [word]


def test_kanji_and_names(installed):
    assert d.kanji("学") == d.KanjiInfo("学", ["study"], ["ガク"], ["まな.ぶ"], ["たか"], 1, 4, 63, 8)
    assert d.kanji("猫").grade is None
    assert d.kanji("米") is None
    assert d.names("カズキ") == [d.NameEntry(1, ["一輝"], ["かずき"], ["given name"], ["Kazuki"])]
    assert d.name_reading("一輝") == "カズキ"
    assert d.name_reading("岳") is None
    assert d.names("岳", "タケシ")[0].id == 3


@needs_unidic
def test_glossary_guess(installed):
    path = import_text("一輝さん\n一輝さん、待って\n一輝さんは？").project
    assert not glossary.build("Test", [path]).get("一輝").target
    e = glossary.build("Test", [path], romanize_kanji=True).get("一輝")
    assert e.enabled and e.target == "Kazuki"
    with Project.open(path) as project:
        for seg in project.segments():
            set_manual_translation(project, seg.id, "en", "Hello!")
    assert not glossary.build("Test", [path]).get("一輝").enabled


def test_resume_and_atomic_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("KOTOWANKO_DICT_DIR", str(tmp_path / "index"))
    xml = tmp_path / "words.xml"
    xml.write_bytes(SOURCES["JMdict"].read_bytes().replace(b"<JMdict>", b"<JMdict>" + b" " * 600000))
    sources = dict(SOURCES, JMdict=xml)
    cancel = threading.Event()
    with pytest.raises(InterruptedError):
        d.install(lambda f, s: cancel.set(), cancel, sources)
    part = d.dict_dir() / "JMdict_e.gz.part"
    assert 0 < part.stat().st_size < xml.stat().st_size
    fractions = []
    d.install(lambda f, s: fractions.append(f), sources=sources)
    assert fractions[0] > 0.1 and fractions == sorted(fractions)
    assert not part.exists()
    before = d.info()
    xml.write_bytes(gzip.compress(b"<JMdict>"))
    with pytest.raises(ValueError, match="Invalid JMdict"):
        d.install(sources=sources)
    assert d.info() == before and d.lookup("会う")


def test_cli(capsys):
    for args in (["info"], ["lookup", "猫"], ["kanji", "学"], ["names", "一輝"]):
        assert cli.main(["dict", *args, "--json"]) == 3
        assert json.loads(capsys.readouterr().out)["exit"] == 3
    d.install(sources=SOURCES)
    assert cli.main(["dict", "lookup", "猫", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["senses"][0]["glosses"] == ["cat"]
    assert cli.main(["dict", "info"]) == 0
    assert "CC BY-SA" in capsys.readouterr().out


def test_range_resume_and_server_restart(tmp_path, monkeypatch):
    """Simulate an interrupted HTTP transfer, including a server ignoring Range."""
    from io import BytesIO

    content = b"a" * 600000
    monkeypatch.setitem(d.SOURCES, "JMdict", ("test.gz", len(content)))
    monkeypatch.setenv("KOTOWANKO_DICT_DIR", str(tmp_path))
    cancel = threading.Event()
    ranges = []

    class Server:
        def open(self, request, timeout):
            assert request.full_url == d.BASE + "test.gz"
            headers = {"Content-Length": str(len(content)), "ETag": "version"}
            if request.get_method() == "HEAD":
                response = BytesIO()
            else:
                start = request.get_header("Range")
                ranges.append(start)
                if start and len(ranges) == 2:
                    assert request.get_header("If-range") == "version"
                    headers["Content-Range"] = "bytes 262144-599999/600000"
                    response = BytesIO(content[262144:])
                    response.status = 206
                else:
                    response = BytesIO(content)
                    response.status = 200
            response.headers = headers
            return response

    monkeypatch.setattr(d.urllib.request, "build_opener", lambda *args: Server())
    with pytest.raises(InterruptedError):
        d._fetch("JMdict", None, lambda *_: cancel.set(), cancel)
    path, _ = d._fetch("JMdict", None, lambda *_: None, None)
    assert path.read_bytes() == content
    path.write_bytes(b"bad")
    d._fetch("JMdict", None, lambda *_: None, None)
    assert path.read_bytes() == content
    assert ranges == [None, "bytes=262144-", "bytes=3-"]
