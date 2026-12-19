import pytest

from kotowanko.japanese import dictionary as d, spelling

from .conftest import needs_unidic
from .fake_llm import fake_llm  # noqa: F401  (fixture)


def entry(kanji, reading, common=True, misc=()):
    return d.Entry(1, [kanji], [reading], [d.Sense(["noun"], ["x"], list(misc), [], [], [], [])], [], common, {})


@pytest.fixture
def jmdict(monkeypatch):
    words = {("犯人", "はんにん"): entry("犯人", "はんにん"),
             ("事件", "じけん"): entry("事件", "じけん"),
             ("事", "こと"): entry("事", "こと", misc=["word usually written using kana alone"]),
             ("枕", "まくら"): entry("枕", "まくら", common=False)}
    monkeypatch.setattr(d, "lookup", lambda text, reading=None, limit=20: [w for k, w in words.items()
                                                                           if k == (text, reading)])
    monkeypatch.setattr(spelling, "_dictionary_ready", lambda: True)
    spelling._usual.cache_clear()
    yield
    spelling._usual.cache_clear()


@needs_unidic
def test_common_hiragana_nouns_get_their_usual_kanji(jmdict):
    assert spelling.with_usual_kanji("あいつがはんにんだ") == "あいつが犯人だ"
    assert spelling.with_usual_kanji("なぞのじけん") == "なぞの事件"


@needs_unidic
def test_kana_words_rare_words_and_names_stay(jmdict):
    assert spelling.with_usual_kanji("そんなことない") == "そんなことない"  # usually written in kana
    assert spelling.with_usual_kanji("まくらがない") == "まくらがない"  # not marked common
    assert spelling.with_usual_kanji("はんにんくん", keep=("はんにん",)) == "はんにんくん"  # a name


def test_without_the_dictionary_nothing_changes(monkeypatch):
    monkeypatch.setattr(spelling, "_dictionary_ready", lambda: False)
    assert spelling.with_usual_kanji("あいつがはんにんだ") == "あいつがはんにんだ"


@needs_unidic
def test_translator_sees_kanji_but_the_subtitle_keeps_the_kana(jmdict, fake_llm):
    import json

    from kotowanko.project.store import Project
    from kotowanko.services.importer import import_text
    from kotowanko.services.translate import TranslateRequest, translate_project

    path = import_text("あいつがはんにんだ").project
    translate_project(TranslateRequest(path))
    sent = json.dumps([r for r in fake_llm.requests], ensure_ascii=False)
    assert "犯人" in sent and "はんにん" not in sent
    with Project.open(path) as p:
        seg, = p.segments()
        assert seg.text_ja == "あいつがはんにんだ" and seg.translations["en"]["source_text"] == "あいつがはんにんだ"
