import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from kotowanko import cli
from kotowanko.project.store import Project
from kotowanko.services import glossary as g, pipeline
from kotowanko.services.importer import import_file, import_text
from kotowanko.services.translate import set_manual_translation

from .conftest import needs_unidic
from .fake_llm import fake_llm


@pytest.mark.parametrize("filename, series", [
    ("[Group] Trillion Game - 01 (1080p).mkv", "Trillion Game"),
    ("Show.Name.S01E03.1080p.mkv", "Show Name"),
    ("葬送のフリーレン 第3話.mkv", "葬送のフリーレン"),
    ("/v/Frieren/Season 2/Episode 03.mkv", "Frieren"),
    ("/v/Show/12.mkv", "Show"),
    ("Show DVD05 ep1.mkv", "Show"),
    ("Show 03 - The Long Road, Part 1.mkv", "Show"),
    ("[Group] Show - 03 - The Long Road.mkv", "Show"),
    ("Show Vol.2 - 05.mkv", "Show"),
    ("Show Disc 3 Episode 12.mkv", "Show"),
])
def test_series_filename(filename, series):
    assert g.series_from_filename(filename) == series


def test_series_override_and_xdg_storage(tmp_path):
    source = tmp_path / "Show - 02.txt"
    source.write_text("こんにちは", encoding="utf-8")
    path = import_file(source).project
    with Project.open(path) as project:
        assert g.series_of_project(project) == "Show"
        g.set_series(project, "My Show")
    with Project.open(path) as project:
        assert g.series_of_project(project) == "My Show"
        g.set_series(project, None)
        assert g.series_of_project(project) == "Show"

    series = "../ＭＹ Show / 春"
    assert g.slug(series) == "my-show-春"
    assert g.slug("...") == "untitled"
    glossary = g.Glossary(series, [g.Entry("春", "Haru", enabled=True)], projects=[str(path)])
    saved = g.save(glossary)
    assert saved == g.glossary_path(series)
    assert saved == Path(os.environ["XDG_DATA_HOME"]) / "kotowanko/glossaries/my-show-春.json"
    assert g.load(series) == glossary
    assert not list(source.parent.glob("*.json"))


def episode(title, spellings, series="Show"):
    lines = ["ハルくん！"] * len(spellings) + ["ユウキくん", "平学です。", "日本"]
    path = import_text("\n".join(lines), title=title).project
    with Project.open(path) as project:
        g.set_series(project, series)
        for seg, spelling in zip(project.segments(), spellings):
            set_manual_translation(project, seg.id, "en", spelling + "!")
    return path


@needs_unidic
def test_build_across_episodes_and_rebuild():
    first = episode("one", ["Haru"])
    second = episode("two", ["Halu", "Halu"])
    episode("unrelated", ["Haru"] * 4, series="Other")
    assert g.series_projects("Show", [first, first]) == [first, second]
    glossary = g.build("Show", [first])
    assert g.load("Show") == glossary
    haru = glossary.get("ハル")
    assert (haru.count, haru.episodes, haru.origin) == (3, 2, "auto")
    assert haru.english == {"Halu": 2, "Haru": 1}
    assert haru.target == "Halu" and haru.enabled
    yuki = glossary.get("ユウキ")
    assert yuki.target == "Yuki" and yuki.enabled and not yuki.english
    kanji = glossary.get("平学")
    assert kanji.reading and not kanji.target and not kanji.enabled
    assert glossary.get("日本") is None

    manual = g.set_entry("Show", "ハル", "Harry")
    g.set_enabled("Show", "ユウキ", False)
    episode("three", ["Haru"])
    rebuilt = g.build("Show")
    kept = rebuilt.get("ハル")  # your entry is unchanged except for the refreshed display counts
    assert (kept.target, kept.origin, kept.enabled, kept.reason, kept.kind) == (
        manual.target, manual.origin, manual.enabled, manual.reason, manual.kind)
    assert not rebuilt.get("ユウキ").enabled
    g.set_enabled("Show", "ユウキ", True)
    assert g.build("Show").get("ユウキ").enabled
    assert g.remove_entry("Show", "ハル")
    assert g.load("Show").get("ハル") is None
    assert not g.remove_entry("Show", "ハル")


@needs_unidic
def test_longest_match_and_enabled_filter():
    short = ("天王寺", "Tennoji")
    full = ("天王寺陽", "Haru Tennoji")
    glossary = g.Glossary("Show", [
        g.Entry(*short, enabled=True), g.Entry(*full, enabled=True),
        g.Entry("学", "Gaku", enabled=True), g.Entry("大学", "College"),
        g.Entry("日本", "", enabled=True),
    ])
    entries = glossary.enabled()
    assert g.terms_for_line(entries, "天王寺陽") == [full]
    assert g.terms_for_line(entries, "天王寺陽と天王寺") == [full, short]
    assert g.terms_for_line(entries, "日本の大学") == []


@needs_unidic
def test_embedded_substring_does_not_defeat_longest_match():
    entries = [g.Entry("平学", "Manabu Taira", enabled=True), g.Entry("学", "Manabu", enabled=True)]
    assert g.terms_for_line(entries, "平学と大学") == [("平学", "Manabu Taira")]


@needs_unidic
def test_names_cli(capsys):
    def run(*args, code=0):
        status = cli.main(["names", *map(str, args), "--json"])
        output = capsys.readouterr()
        assert status == code, output
        return json.loads(output.out) if output.out else None

    first = episode("one", ["Haru"])
    second = episode("two", ["Haru"])
    built = run("build", first, second, "--series", "Drama")
    assert built["projects"] == [str(first), str(second)]
    assert run("list", second) == built
    assert any(e["source"] == "ハル" and e["count"] == 2 for e in built["entries"])
    run("set", "ハル", "Halu", "--input", first)
    edited = run("list", "--series", "Drama")
    entry = next(e for e in edited["entries"] if e["source"] == "ハル")
    assert (entry["origin"], entry["target"]) == ("user", "Halu")
    for action, enabled in [("off", False), ("on", True)]:
        assert run(action, "ハル", "--series", "Drama")["enabled"] is enabled
        assert g.load("Drama").get("ハル").enabled is enabled
    assert run("remove", "ハル", "--input", second)["removed"]
    for action in ("on", "off", "remove"):
        run(action, "ハル", "--series", "Drama", code=3)
    assert run("series", first, "New")["series"] == "New"
    assert run("series", first)["series"] == "New"
    assert run("honorifics", "--series", "Drama")["honorifics"] == "keep"
    assert run("honorifics", "drop", "--series", "Drama")["honorifics"] == "drop"
    assert g.load("Drama").options["honorifics"] == "drop"


@pytest.mark.parametrize("mode", ["auto", "use", "off"])
def test_subtitle_recognition_order(mode, fake_llm, monkeypatch, tmp_path):
    files = [tmp_path / "one.mkv", tmp_path / "two.mkv"]
    for path in files:
        path.touch()
    calls = []

    def recognise(job, progress, cancel):
        calls.append(("recognise", job.media, job.recognise, job.names))

    def finish(job, progress, cancel, session):
        calls.append(("finish", job.media, job.recognise, job.names))
        return SimpleNamespace(files=[], to_json=lambda: {})

    monkeypatch.setattr(pipeline, "recognise", recognise)
    monkeypatch.setattr(pipeline, "make_subtitles", finish)
    assert cli.main(["subtitle", *map(str, files), "--names", mode, "--redo-recognition", "--json"]) == 0
    expected = []
    if mode == "auto":
        expected.extend(("recognise", f, "always", mode) for f in files)
    expected.extend(("finish", f, "if-needed" if mode == "auto" else "always", mode) for f in files)
    assert calls == expected


@needs_unidic
def test_tied_evidence_falls_back_to_kana_reading():
    episode("one", ["Halu", "Haru"])
    assert g.build("Show").get("ハル").target == "Haru"


@needs_unidic
def test_names_match_in_any_kana_spelling():
    names = [g.Entry("ネコ太郎", "Nekotaro", reading=g._reading("ネコ太郎"), origin="user", enabled=True),
             g.Entry("ゴロー", "Goro", origin="user", enabled=True),
             g.Entry("カナ", "Kana", origin="user", enabled=True)]
    assert g.terms_for_line(names, "ねこたろうがはんにんなわけない") == [("ねこたろう", "Nekotaro")]
    assert g.terms_for_line(names, "ごろうくんありがとう") == [("ごろう", "Goro")]
    assert g.terms_for_line(names, "かなちゃんもいっしょ") == [("かな", "Kana")]
    assert g.terms_for_line(names, "なにかなくしたのかな") == []  # the particle, not the name


@needs_unidic
def test_hiragana_name_inside_a_hiragana_run():
    names = [g.Entry("ミケ", "Mittens", origin="user", enabled=True), g.Entry("カナ", "Kana", origin="user", enabled=True)]
    # the analyser cuts ぜんぶみけちゃんが apart; in katakana the name is its own token
    assert g.terms_for_line(names, "これぜんぶみけちゃんがやったのよ") == [("みけ", "Mittens")]
    assert g.terms_for_line(names, "おさかなちゃん") == []  # a word that contains the sound


@needs_unidic
def test_enforce_names_puts_back_romanised_names():
    # localised name: the romanised reading is replaced and an honorific dropped
    assert g.enforce_names("Thanks, Goro-kun!", [("ごろう", "Rocky")]) == "Thanks, Rocky!"
    assert g.enforce_names("Rocky-chan is late.", [("ゴロー", "Rocky")]) == "Rocky is late."
    assert g.enforce_names("Thanks, Gorou-kun!", [("大将", "Rocky")]) == "Thanks, Gorou-kun!"  # not its reading
    # a name kept as its reading keeps honorifics; an unrelated name is left alone
    assert g.enforce_names("Nekotaro-kun, hi", [("ネコタロウ", "Nekotaro")]) == "Nekotaro-kun, hi"
    assert g.enforce_names("Thanks, Mika!", [("ごろう", "Rocky")]) == "Thanks, Mika!"
    assert g.enforce_names("Thanks, Taisho-kun!", [("大将", "Chief")]) == "Thanks, Chief!"
    # series option honorifics: drop — also after names kept as their reading, never after other names
    assert g.enforce_names("Nekotaro-kun and Mika-chan", [("ネコタロウ", "Nekotaro")], drop_honorifics=True) \
        == "Nekotaro and Mika-chan"


def test_fold_kana_keeps_offsets():
    assert g.fold_kana("ゴロー") == g.fold_kana("ごろう") == "ゴロウ"
    assert g.fold_kana("せんせー") == g.fold_kana("センセイ")
    assert len(g.fold_kana("ねこたろう!")) == len("ねこたろう!")


def _recognised(tmp_path, name, media, lines, translated=True):
    """A project of ``media`` with a finished recognition run and the given lines."""
    from kotowanko.project.store import Segment, new_id
    from kotowanko.timebase import TimeBase
    path = tmp_path / f"{name}.koto"
    with Project.create(path) as p:
        sid = p.add_source(media, "q1:" + media.name, {"kind": "video"})
        g.set_series(p, "Copies")
        rid = p.start_run(source_id=sid, stream_index=1, range_start_ticks=0, range_end_ticks=None,
                          tb=TimeBase(1, 1000), engine="fake", model="fake", preset="fake", settings={}, audio={})
        p.finish_run(rid, "done")
        for i, text in enumerate(lines):
            tr = {"en": {"text": "Haru!", "state": "machine"}} if translated else {}
            p.insert_segment(Segment(new_id(), sid, 1, i * 1000, i * 1000 + 900, 1, 1000, text,
                                     run_id=rid, translations=tr))
    return path


@needs_unidic
def test_copies_of_one_episode_count_once(tmp_path):
    media = tmp_path / "Copies - 01.mkv"
    media.write_bytes(b"video")
    lines = ["ハルくん！", "ハルくん、待って", "300", "クフフ"]
    first = _recognised(tmp_path, "a", media, lines)
    second = _recognised(tmp_path, "b", media, lines, translated=False)
    os.utime(first, (1, 1))  # the untranslated copy is newer; the translated one still stands for the episode
    assert g.distinct_episodes([first, second]) == [first]
    built = g.build("Copies", [first, second], save_result=False)
    haru = built.get("ハル")
    assert (haru.count, haru.episodes, haru.target) == (2, 1, "Haru")
    assert built.get("300") is None and built.get("クフフ") is None


@needs_unidic
def test_misheard_cast_names_are_suggested(capsys):
    g.save(g.Glossary("Cast", [
        g.Entry("黒鉄", "Kurogane", origin="online", enabled=True, reading="クロガネ"),
        g.Entry("ミナミ", "Minami", origin="online", enabled=True, reading="ミナミ"),
        g.Entry("クロカネ", "Kurokane", origin="auto", count=9),  # heard with the wrong sound
        g.Entry("ミナト", "Minato", origin="auto", count=3),  # sounds like Minami, but is it?
        g.Entry("ネ", "Ne", origin="auto", count=5),  # too short
        g.Entry("山田", "Yamada", origin="auto", count=4),  # nothing like the cast
    ]))
    found = g.suggest_cast_names("Cast")
    assert [(s.source, s.target, s.cast) for s in found] == [("クロカネ", "Kurogane", "黒鉄"), ("ミナト", "Minami", "ミナミ")]
    assert cli.main(["names", "suggest", "--series", "Cast", "--accept", "クロカネ"]) == 0
    e = g.load("Cast").get("クロカネ")
    assert (e.origin, e.target, e.enabled, e.alias_of) == ("user", "Kurogane", True, "黒鉄")
    import pytest as _pytest
    with _pytest.MonkeyPatch.context() as mp:  # the misheard spelling is never a recognition hotword
        mp.setattr(pipeline, "_series", lambda job: "Cast")
        mp.setattr(pipeline, "_uses_hotwords", lambda job: True)
        assert pipeline.series_hotwords(None) == []  # yours would be one, but not a misheard alias
    assert [s.source for s in g.suggest_cast_names("Cast")] == ["ミナト"]
