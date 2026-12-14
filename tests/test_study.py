import csv

import pytest

from kotowanko import cli
from kotowanko.japanese import dictionary
from kotowanko.project.store import Project
from kotowanko.services.importer import import_text
from kotowanko.services.study import export_anki
from kotowanko.services.translate import set_manual_translation
from .conftest import needs_unidic
from .test_dictionary import SOURCES


@needs_unidic
def test_anki(tmp_path, monkeypatch):
    monkeypatch.delenv("KOTOWANKO_DICT_DIR", raising=False)
    result = import_text("猫を食べた。\n猫を食べる。\n一輝さんに会った。\n三。")
    dest = tmp_path / "cards.tsv"
    with Project.open(result.project) as project:
        set_manual_translation(project, project.segments()[0].id, "en", "<test> & me")
        source = project.sources()[0]["path"]
    args = ["dict", "export-anki", str(result.project), "--output", str(dest)]
    assert cli.main(args) == 3
    dictionary.install(sources=SOURCES)
    assert export_anki(result.project, dest, result.source_id) == 3
    rows = list(csv.reader(dest.read_text().splitlines(), delimiter="\t"))
    assert [r[0] for r in rows] == ["猫", "食べる", "会う"]
    assert rows[1][:6] == ["食べる", "たべる", "eat", "verb", "猫を<b>食べ</b>た。", "&lt;test&gt; &amp; me"]
    assert len(rows[1]) == 7 and "00:00" in rows[1][-1]
    with pytest.raises(FileExistsError):
        export_anki(result.project, dest)
    with pytest.raises(ValueError):
        export_anki(result.project, source, overwrite=True)
    assert cli.main(args) == 1
    assert cli.main([*args, "--overwrite", "--include-names", "--min-len", "2"]) == 0
    assert "猫\t" not in dest.read_text() and "一輝\t" in dest.read_text()
