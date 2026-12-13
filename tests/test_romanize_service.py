"""Romanization over persisted, editable subtitle projects."""
from dataclasses import asdict

import pytest

from kotowanko.formats.srt import parse_srt
from kotowanko.japanese.romaji import Options
from kotowanko.project.store import Project
from kotowanko.services.export import export
from kotowanko.services.importer import import_file
from kotowanko.services.romanize import romanize_project, set_reading_override

from .conftest import needs_unidic

pytestmark = needs_unidic


@pytest.fixture
def project_path(tmp_path):
    source = tmp_path / "sample.ja.srt"
    source.write_text("1\n00:00:01,234 --> 00:00:02,345\n日が沈む。\n\n"
                      "2\n00:00:03,456 --> 00:00:04,567\n東京です。\n", encoding="utf-8")
    return import_file(source, tmp_path / "sample.koto").project


def test_store_settings_skip_current_refresh_stale_and_undo(project_path):
    opt = Options(system="kunrei", long_vowels="circumflex", capitalize=False)
    info = romanize_project(project_path, opt)
    assert info["romanized"] == 2
    assert info["options"] == asdict(opt)
    assert romanize_project(project_path)["romanized"] == 0
    with Project.open(project_path) as project:
        assert project.get_meta("romaji_options") == asdict(opt)
        first, second = project.segments()
        assert (first.romaji, second.romaji) == ("hi ga sizumu.", "tôkyô desu.")
        assert not first.romaji_stale and not second.romaji_stale
        edited = project.set_text(first.id, "京都です。")
        assert edited.romaji_stale and edited.romaji == first.romaji

    assert romanize_project(project_path)["romanized"] == 1
    with Project.open(project_path) as project:
        current = project.get_segment(first.id)
        assert current.romaji == "kyôto desu." and not current.romaji_stale
        assert project.get_segment(second.id).snapshot() == second.snapshot()
        project.undo()
        assert project.get_segment(first.id).snapshot() == edited.snapshot()
        project.undo()
        assert project.get_segment(first.id).snapshot() == first.snapshot()


@pytest.mark.parametrize("force", [False, True])
def test_locked_romaji_is_untouched(project_path, force):
    with Project.open(project_path) as project:
        first, second = project.segments()
        with project.edit("Manual romaji") as group:
            before = first.snapshot()
            first.locks.append("romaji")
            first.romaji = "Keep this spelling"
            first.romaji_stale = True
            group.update(first, before)
        locked = project.get_segment(first.id).snapshot()
    result = romanize_project(project_path, force=force)
    assert (result["locked_kept"], result["romanized"]) == (1, 1)
    with Project.open(project_path) as project:
        assert project.get_segment(first.id).snapshot() == locked
        assert project.get_segment(second.id).romaji == "Tōkyō desu."


def test_override_changes_reading_and_can_be_cleared(project_path):
    romanize_project(project_path)
    with Project.open(project_path) as project:
        first = project.segments()[0]
        assert first.romaji == "Hi ga shizumu."
        with pytest.raises(ValueError):
            set_reading_override(project, first.id, 1, "日", "にち")
        assert project.get_segment(first.id).snapshot() == first.snapshot()
        changed = set_reading_override(project, first.id, 0, "日", "にち")
        assert changed.romaji_stale and changed.romaji == first.romaji

    assert romanize_project(project_path)["romanized"] == 1
    with Project.open(project_path) as project:
        current = project.get_segment(first.id)
        assert current.romaji == "Nichi ga shizumu." and not current.romaji_stale
        cleared = set_reading_override(project, first.id, 0, "日", None)
        assert cleared.romaji_stale and not cleared.reading_overrides
    assert romanize_project(project_path)["romanized"] == 1
    with Project.open(project_path) as project:
        assert project.get_segment(first.id).romaji == first.romaji


@pytest.mark.parametrize("fmt", ["txt", "srt"])
@pytest.mark.parametrize("language,expected", [
    ("romaji", ["Nichi ga shizumu.", "Tōkyō desu."]),
    ("hiragana", ["にちがしずむ。", "とうきょうです。"]),
    ("katakana", ["ニチガシズム。", "トウキョウデス。"]),
])
def test_export_with_stale_reading(project_path, tmp_path, fmt, language, expected):
    romanize_project(project_path)
    dest = tmp_path / f"out.{language}.{fmt}"
    with Project.open(project_path) as project:
        first = project.segments()[0]
        set_reading_override(project, first.id, 0, "日", "にち")
        result = export(project, fmt, dest, language)
        assert result.verified and result.events == 2
        assert project.get_segment(first.id).romaji_stale
    data = dest.read_text(encoding="utf-8")
    if fmt == "txt":
        assert data.splitlines() == expected
    else:
        events = parse_srt(data)
        assert [e.text for e in events] == expected
        assert [(e.start_ms, e.end_ms) for e in events] == [(1234, 2345), (3456, 4567)]
