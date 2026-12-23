"""Several translators vote on every line (services/vote.py)."""
import json
import threading

import pytest

from kotowanko.media.extract import Cancelled
from kotowanko.project.store import Project
from kotowanko.services import vote
from kotowanko.services.importer import import_text
from kotowanko.services.translate import TranslateRequest, TranslationSession, set_manual_translation, translate_project
from kotowanko.translate.providers import ProviderError
from kotowanko.translate.server import TranslatorModel, add_model, get_model

from .fake_llm import fake_llm, payload  # noqa: F401

SAYS = {  # each voter's English for each line
    "a": {"一": "The cat sleeps on the roof.", "二": "I am leaving now.", "三": "Good evening."},
    "b": {"一": "The cat sleeps on a roof.", "二": "Potatoes everywhere.", "三": "Good evening."},
    "c": {"一": "Quarterly tax forms.", "二": "I'm leaving now.", "三": "Good evening."},
}


@pytest.fixture
def cast(fake_llm):  # noqa: F811
    def respond(body):
        voter = SAYS[body["model"]]
        return json.dumps({"translations": [{"id": r["id"], "text": voter[r["ja"]]}
                                            for r in payload(body)["translate"]]})
    fake_llm.respond = respond
    for vid in SAYS:
        add_model(TranslatorModel(vid, "endpoint", "json-batch", url=fake_llm.url))
    add_model(TranslatorModel("best", "vote", "vote", voters=list(SAYS)))
    return fake_llm


def english(path):
    with Project.open(path) as p:
        return [(s.translations.get("en") or {}).get("text") for s in p.segments()]


def test_the_odd_one_out_loses(cast):
    path = import_text("一\n二\n三").project
    result = translate_project(TranslateRequest(path, model="best"))
    assert (result.translated, result.model, result.backend["voters"]) == (3, "best", ["a", "b", "c"])
    assert english(path) == ["The cat sleeps on the roof.", "I am leaving now.", "Good evening."]
    with Project.open(path) as p:
        rec = p.segments()[0].translations["en"]
        assert (rec["model"], rec["chosen_from"], rec["state"], rec["source_text"]) == ("best", "a", "machine", "一")
        assert p.undo() == "Translate (en)"  # one step, not one per translator
    assert english(path) == [None] * 3
    assert translate_project(TranslateRequest(path, model="best")).translated == 3
    calls = len(cast.requests)
    again = translate_project(TranslateRequest(path, model="best"))
    assert (again.translated, again.skipped_current, len(cast.requests)) == (0, 3, calls)


def test_voters_never_see_each_others_english(cast):
    path = import_text("\n".join("一二三" * 5)).project  # more lines than one request holds
    translate_project(TranslateRequest(path, model="best"))
    for body in cast.requests:
        for line in payload(body)["context_before"]:
            assert line.get("en") in (None, SAYS[body["model"]][line["ja"]])


def test_manual_lines_and_selection(cast):
    path = import_text("一\n二\n三").project
    with Project.open(path) as p:
        a, b, c = p.segments()
        set_manual_translation(p, b.id, "en", "Mine")
    session = TranslationSession(get_model("best"), idle_timeout=None)  # the way the editor calls it
    result = translate_project(TranslateRequest(path, segment_ids=[a.id, b.id], force=True), session=session)
    assert (result.translated, result.skipped_protected) == (1, 1)
    assert english(path) == ["The cat sleeps on the roof.", "Mine", None]


def test_a_flagged_version_does_not_win(cast):
    rec = lambda text, bad=(): {"x": {"text": text, "problems": list(bad), "state": "machine"}}  # noqa: E731
    out = vote._choose([("a", rec("やあ", ["still Japanese"])), ("b", rec("やあ", ["still Japanese"])), ("c", rec("Hi"))], {})
    assert out["x"]["text"] == "Hi"


def test_sentences_stay_whole():
    def recs(vid, first, second):
        whole = f"{first} {second}"
        return vid, {"x": {"text": first, "unit": ["x", "y"], "unit_text": whole, "state": "machine", "problems": []},
                     "y": {"text": second, "unit": ["x", "y"], "unit_text": whole, "state": "machine", "problems": []}}
    out = vote._choose([recs("a", "We went", "home."), recs("b", "We", "went home."), recs("c", "Zebras", "sing.")], {})
    assert {out[k]["chosen_from"] for k in "xy"} == {"a"} and (out["x"]["text"], out["y"]["text"]) == ("We went", "home.")


def test_a_missing_voter_is_named_and_too_few_change_nothing(cast):
    path = import_text("一").project
    add_model(TranslatorModel("gone", "gguf", "json-batch", gguf="/nowhere/model.gguf"))
    add_model(TranslatorModel("best", "vote", "vote", voters=["a", "b", "gone", "claude"]))
    with pytest.raises(ProviderError, match="gone: model file not found.*claude: only local"):
        translate_project(TranslateRequest(path, model="best"))
    assert not cast.requests and english(path) == [None]
    add_model(TranslatorModel("best", "vote", "vote", voters=["a", "gone", "b", "c"]))
    result = translate_project(TranslateRequest(path, model="best"))
    assert result.translated == 1 and result.backend["notes"] == ["gone: model file not found"]


def test_cancel_leaves_the_project_alone(cast):
    path = import_text("一\n二").project
    cancel = threading.Event()

    def after_the_first(fraction, stage):
        if fraction >= 1 / 3:
            cancel.set()
    with pytest.raises(Cancelled):
        translate_project(TranslateRequest(path, model="best"), after_the_first, cancel)
    assert english(path) == [None, None]


def test_not_enough_memory_skips_the_model(cast, monkeypatch, tmp_path):
    big = tmp_path / "big.gguf"
    big.write_bytes(b"x")
    add_model(TranslatorModel("big", "gguf", "json-batch", gguf=str(big)))
    add_model(TranslatorModel("best", "vote", "vote", voters=["big", "a", "b", "c"]))
    monkeypatch.setattr(vote, "memory_shortfall_mib", lambda m: 2048)
    path = import_text("一").project
    result = translate_project(TranslateRequest(path, model="best"))
    assert result.translated == 1 and result.backend["notes"] == ["big: 2.0 GB too little free memory"]


def test_names_list_does_not_remember_the_copies(cast, monkeypatch):
    from kotowanko.services import glossary
    path = import_text("一").project
    with Project.open(path) as p:
        glossary.set_series(p, "Show")
    translate_project(TranslateRequest(path, model="best"))
    assert all("vote-" not in p for p in glossary.load("Show").projects)


def test_command_line(cast, capsys):
    from kotowanko.cli import main
    assert main(["models", "add-translator", "mine", "--vote", "a,b"]) != 0
    assert main(["models", "add-translator", "mine", "--vote", "a, b,c"]) == 0
    assert get_model("mine").voters == ["a", "b", "c"]
    capsys.readouterr()
    assert main(["models", "translators"]) == 0
    assert "vote of a, b, c" in capsys.readouterr().out
