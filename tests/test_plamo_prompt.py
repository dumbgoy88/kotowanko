import json

import pytest

from kotowanko import cli
from kotowanko.services import glossary
from kotowanko.services.importer import import_text
from kotowanko.services.translate import TranslateRequest, translate_project
from kotowanko.translate.providers import (
    Endpoint, Item, JsonBatchTranslator, PlamoTranslator, ProviderError,
)

from .conftest import needs_unidic
from .fake_llm import Handler, fake_llm


DATASET = "<|plamo:tag|>dataset<|plamo:msg|>translation"
INPUT = "<|plamo:tag|>input<|plamo:key|>lang<|plamo:val|>ja<|plamo:msg|>"
OUTPUT = "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>en<|plamo:msg|>"
CONTEXT = "<|plamo:tag|>context<|plamo:msg|>"
GLOSSARY = "<|plamo:tag|>glossary"


def test_minimal_prompt_and_zero_history():
    translator = PlamoTranslator(Endpoint("http://127.0.0.1", "fake"), history_pairs=0)
    expected = DATASET + INPUT + "こんにちは" + OUTPUT
    assert translator.prompt("こんにちは", []) == expected
    assert translator.prompt("こんにちは", [("昨日", "Yesterday")]) == expected


def test_context_history_and_terms_strip_control_sequences():
    translator = PlamoTranslator(Endpoint("http://127.0.0.1", "fake"), history_pairs=2,
                                 context="At <|plamo:tag|>school")
    history = [("古い", "Old"), ("朝<|plamo:val|>", "Morn<|plamo:msg|>ing"), ("今", "Now")]
    terms = [("ハ<|plamo:index|>ル", "Ha<|plamo:item|>ru"), ("ユウキ", "Yuki")]
    assert translator.prompt("ハル<|plamo:bos|>とユウキ", history, terms) == (
        DATASET + CONTEXT + "At school"
        + INPUT + "朝" + OUTPUT + "Morning"
        + INPUT + "今" + OUTPUT + "Now"
        + GLOSSARY + "<|plamo:index|>ハル<|plamo:item|>Haru<|plamo:index|>ユウキ<|plamo:item|>Yuki"
        + INPUT + "ハルとユウキ" + OUTPUT
    )


def test_nested_controls_are_removed():
    translator = PlamoTranslator(Endpoint("http://127.0.0.1", "fake"))
    assert translator.prompt("朝<|pla<|plamo:msg|>mo:tag|>晩", []) == DATASET + INPUT + "朝晩" + OUTPUT


@pytest.fixture
def completions(fake_llm, monkeypatch):
    """Extend the loopback fixture for just this test, retaining its chat endpoint."""
    chat = Handler.do_POST
    fake_llm.completions = []
    fake_llm.status = 200

    def post(handler):
        if handler.path != "/v1/completions":
            return chat(handler)
        body = json.loads(handler.rfile.read(int(handler.headers["Content-Length"])))
        handler.server.completions.append(body)
        if handler.server.status != 200:
            return handler.send_error(handler.server.status)
        handler.reply({"choices": [{"text": "Hello"}]})

    monkeypatch.setattr(Handler, "do_POST", post)
    return fake_llm


@needs_unidic
@pytest.mark.parametrize("fake_llm", ["plamo"], indirect=True)
@pytest.mark.parametrize("mode", ["auto", "use", "off"])
def test_project_per_line_terms(completions, mode):
    path = import_text("ハルくん！\nこんにちは").project
    glossary.set_entry("Show", "ユウキ", "Yuki")
    if mode != "auto":
        glossary.set_entry("Show", "ハル", "Haru")
    result = translate_project(TranslateRequest(path, series="Show", names=mode, context_lines=0, scene="School"))
    assert result.translated == 2
    first, second = completions.completions
    assert first["model"] == "fake" and first["stream"] is False
    assert first["temperature"] == 0 and first["stop"] == PlamoTranslator.STOP
    prefix = DATASET + CONTEXT + "School"
    terms = "" if mode == "off" else GLOSSARY + "<|plamo:index|>ハル<|plamo:item|>Haru"
    assert first["prompt"] == prefix + terms + INPUT + "ハルくん！" + OUTPUT
    assert second["prompt"] == prefix + INPUT + "こんにちは" + OUTPUT
    assert not completions.requests


@needs_unidic
@pytest.mark.parametrize("fake_llm", ["plamo"], indirect=True)
def test_cli_forwards_names_series_and_scene(completions):
    path = import_text("ハルくん！").project
    glossary.set_entry("Drama", "ハル", "Harry")
    assert cli.main(["translate", str(path), "--names", "use", "--series", "Drama", "--scene", "Park"]) == 0
    body, = completions.completions
    assert CONTEXT + "Park" + GLOSSARY + "<|plamo:index|>ハル<|plamo:item|>Harry" in body["prompt"]
    assert glossary.load("Drama").projects == []


@pytest.mark.parametrize("fake_llm", ["plamo"], indirect=True)
@pytest.mark.parametrize("status", [400, 404, 405, 501])
def test_chat_fallback_is_sticky(completions, status):
    completions.status = status
    translator = PlamoTranslator(Endpoint(completions.url, "fake"), history_pairs=0)
    items = [Item("a", "朝"), Item("b", "夜")]
    results = translator.translate(items, [("昨日", "Yesterday")], [])
    assert [r.text for r in results] == ["Hello", "Hello"]
    assert translator.raw is False and len(completions.completions) == 1
    assert [r["messages"][1:] for r in completions.requests] == [
        [{"role": "user", "content": item.text}] for item in items
    ]


def test_internal_server_error_does_not_switch_protocol(completions):
    completions.status = 500
    translator = PlamoTranslator(Endpoint(completions.url, "fake"))
    with pytest.raises(ProviderError, match="HTTP 500"):
        translator.translate([Item("a", "朝")], [], [])
    assert translator.raw and not completions.requests


def test_batch_terms_and_explicit_glossary_precedence(fake_llm):
    translator = JsonBatchTranslator(Endpoint(fake_llm.url, "fake"), glossary={"ハル": "Harry"})
    translator.translate([Item("a", "ハル", terms=[("ハル", "Haru")]),
                          Item("b", "ユウキ", terms=[("ユウキ", "Yuki")])], [], [])
    body, = fake_llm.requests
    system = body["messages"][0]
    assert system["role"] == "system"
    assert "ハル → Harry" in system["content"] and "ハル → Haru" not in system["content"]
    assert "ユウキ → Yuki" in system["content"]
