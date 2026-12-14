import pytest

from kotowanko.project.store import Project
from kotowanko.services import glossary
from kotowanko.services.importer import import_text
from kotowanko.services.translate import (
    TranslateRequest, approve_translation, set_manual_translation, translate_project,
)

from .fake_llm import fake_llm, payload
from .test_cli_translate import invoke
from .test_plamo_prompt import completions


def episode(text, title, series="Show"):
    path = import_text(text, title=title).project
    with Project.open(path) as p:
        glossary.set_series(p, series)
    return path


def test_no_model_needed_and_provenance():
    source = episode("こんにちは！\n今日。\n今日", "one")
    with Project.open(source) as p:
        a, b, c = p.segments()
        set_manual_translation(p, a.id, "en", "Hi!")
        set_manual_translation(p, b.id, "en", "Day")
        set_manual_translation(p, c.id, "en", "Today")
        approve_translation(p, c.id, "en")
    dest = episode("こん にちは。\n今　日！", "two")
    req = TranslateRequest(dest, names="off")
    result = translate_project(req)
    assert result.reused == result.translated == 2
    assert translate_project(req).skipped_current == 2
    with Project.open(dest) as p:
        for row, origin, text in zip(p.segments(), [a, c], ["Hi!", "Today"]):
            tr = row.translations["en"]
            assert (tr["state"], tr["text"], tr["attempts"]) == ("memory", text, 0)
            assert (tr["source_project"], tr["source_segment"]) == (str(source), origin.id)
        assert p.undo() == "Translate (en)"
        assert all(not row.translations for row in p.segments())


def test_machine_upgrade_and_protected_lines(fake_llm):
    dest = episode("一\n二\n三\n四", "two")
    translate_project(TranslateRequest(dest))
    with Project.open(dest) as p:
        a, b, c, d = p.segments()
        set_manual_translation(p, b.id, "en", "Keep")
        approve_translation(p, c.id, "en")
        with p.edit("Lock") as g:
            before = d.snapshot()
            d.locks = ["translation:en"]
            g.update(d, before)
    source = episode("一\n二\n三\n四", "one")
    with Project.open(source) as p:
        for s in p.segments():
            set_manual_translation(p, s.id, "en", "Replacement")
    fake_llm.requests.clear()
    result = translate_project(TranslateRequest(dest))
    assert result.reused == 1 and result.skipped_protected == 3
    translate_project(TranslateRequest(dest, force=True))
    assert not fake_llm.requests and fake_llm.model_queries == 1
    with Project.open(dest) as p:
        assert [s.translations["en"]["text"] for s in p.segments()] == ["Replacement", "Keep", "Hello", "Hello"]


def test_exclude_stale_machine_other_series_and_wrong_target(fake_llm):
    source = episode("昔\n機械\n外国\n一致", "one")
    translate_project(TranslateRequest(source))
    with Project.open(source) as p:
        a, _, c, d = p.segments()
        set_manual_translation(p, a.id, "en", "Old")
        p.set_text(a.id, "新")
        set_manual_translation(p, c.id, "fr", "Autre")
        set_manual_translation(p, d.id, "en", "Match")
    with Project.open(episode("別", "other", "Other")) as p:
        set_manual_translation(p, p.segments()[0].id, "en", "Other")
    fake_llm.requests.clear()
    dest = episode("一致\n新\n機械\n外国\n別", "two")
    result = translate_project(TranslateRequest(dest))
    assert result.reused == 1 and result.translated == 5
    body, = fake_llm.requests
    assert [r["ja"] for r in payload(body)["translate"]] == ["新", "機械", "外国", "別"]
    assert payload(body)["context_before"] == [{"ja": "一致", "en": "Match"}]


@pytest.mark.parametrize("fake_llm", ["plamo", "json-batch"], indirect=True)
def test_user_terms(invoke, completions, fake_llm):
    for ja, en in [("ドラゴンバンク", "Dragon Bank"), ("人材派遣", "staffing agency")]:
        entry = invoke("names", "set", ja, en, "--series", "Show", "--kind", "term")
        assert entry["kind"] == "term" and entry["enabled"]
    path = episode("ドラゴンバンクの人材派遣", "one")
    translate_project(TranslateRequest(path))
    if completions.completions:
        prompt = completions.completions[0]["prompt"]
        assert "<|plamo:tag|>glossary" in prompt
        assert "<|plamo:index|>ドラゴンバンク<|plamo:item|>Dragon Bank" in prompt
        assert "<|plamo:index|>人材派遣<|plamo:item|>staffing agency" in prompt
    else:
        prompt = fake_llm.requests[0]["messages"][0]["content"]
        assert "ドラゴンバンク → Dragon Bank" in prompt and "人材派遣 → staffing agency" in prompt
