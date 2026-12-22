import json
import threading

import pytest

from kotowanko.media.extract import Cancelled
from kotowanko.project.store import Project
from kotowanko.services.importer import import_file, import_text
from kotowanko.services.translate import (
    TranslateRequest, approve_translation, set_manual_translation, translate_project,
)
from kotowanko.translate.providers import Endpoint, ProviderError

from .fake_llm import batch_reply, fake_llm, payload

both_formats = pytest.mark.parametrize("fake_llm", ["plamo", "json-batch"], indirect=True)


def segments(path):
    with Project.open(path) as project:
        return project.segments()


@both_formats
def test_translation_lifecycle(fake_llm):
    path = import_text("一\n二\n三").project
    req = TranslateRequest(path)
    result = translate_project(req)
    assert result.translated == 3 and not result.flagged
    assert fake_llm.model_queries == 1
    assert all(r["model"] == "fake" and not r["stream"] for r in fake_llm.requests)
    rows = segments(path)
    for row in rows:
        tr = row.translations["en"]
        assert (tr["model"], tr["state"], tr["source_text"]) == ("fake", "machine", row.text_ja)
        assert tr["text"] == "Hello" and not tr["stale"] and not tr["problems"]
    calls = len(fake_llm.requests)
    skipped = translate_project(req)
    assert (skipped.translated, skipped.skipped_current) == (0, 3)
    assert len(fake_llm.requests) == calls
    with Project.open(path) as project:
        edited = project.set_text(rows[1].id, "新しい")
        assert edited.translations["en"]["stale"]
        previous = edited.snapshot()
    updated = translate_project(req)
    assert (updated.translated, updated.skipped_current) == (1, 2)
    assert len(fake_llm.requests) == calls + 1
    with Project.open(path) as project:
        tr = project.get_segment(edited.id).translations["en"]
        assert tr["source_text"] == "新しい" and not tr["stale"]
        assert project.undo() == "Translate (en)"
        assert project.get_segment(edited.id).snapshot() == previous


@both_formats
def test_force_respects_protection_even_when_stale(fake_llm):
    path = import_text("一\n二\n三\n四").project
    translate_project(TranslateRequest(path))
    with Project.open(path) as project:
        a, b, c, _ = project.segments()
        approve_translation(project, a.id, "en")
        set_manual_translation(project, b.id, "en", "Hand edited")
        with project.edit("Lock") as group:
            before = c.snapshot()
            c.locks = ["translation:en"]
            group.update(c, before)
        for row in (a, b, c):
            project.set_text(row.id, row.text_ja + "番")
        protected = [s.snapshot() for s in project.segments()[:3]]
    fake_llm.requests.clear()
    result = translate_project(TranslateRequest(path, force=True))
    assert (result.skipped_protected, result.translated) == (3, 1)
    assert len(fake_llm.requests) == 1
    assert [s.snapshot() for s in segments(path)[:3]] == protected


def test_context_separate_from_outputs(fake_llm):
    path = import_text("昨日\n今日\n明日").project
    with Project.open(path) as project:
        prev, current, following = project.segments()
        set_manual_translation(project, prev.id, "en", "Yesterday")
    result = translate_project(TranslateRequest(path, segment_ids=[current.id]))
    assert result.translated == 1
    body, = fake_llm.requests
    assert payload(body) == {
        "context_before": [{"ja": "昨日", "en": "Yesterday"}],
        "translate": [{"id": current.id, "ja": "今日"}],
        "context_after": ["明日"],
    }
    first, _, last = segments(path)
    assert first.translations["en"]["text"] == "Yesterday"
    assert last.id == following.id and not last.translations


@both_formats
def test_timed_formatting(fake_llm, tmp_path):
    source = tmp_path / "字幕.srt"
    source.write_text("1\n00:12:34,567 --> 00:12:39,876\n" + r"{\an8}前<i>中</i>後\N次" + "\n",
                      encoding="utf-8")
    path = import_file(source).project
    row, = segments(path)
    reply = "A⟦0⟧B⟦1⟧C ⟦2⟧ D"
    batch = json.dumps({"translations": [{"id": row.id, "text": reply}]})
    fake_llm.respond = lambda body: batch if body["messages"][-1]["content"].startswith("{") else reply
    assert not translate_project(TranslateRequest(path)).flagged
    body, = fake_llm.requests
    wire = json.dumps(body, ensure_ascii=False)
    assert "前⟦0⟧中⟦1⟧後 ⟦2⟧ 次" in wire
    assert all(token not in wire for token in (
        "00:12:", "754567", "759876", "754.567", "759.876", "start_ticks", "end_ticks", "timestamp",
    ))
    assert segments(path)[0].translations["en"]["text"] == r"{\an8}A<i>B</i>C\ND"


@pytest.mark.parametrize("fake_llm", ["plamo"], indirect=True)
def test_plamo_history_and_retry(fake_llm):
    path = import_text("昨日\n今日").project
    replies = iter(["Yesterday", "今日", "Today"])
    fake_llm.respond = lambda body: next(replies)
    assert not translate_project(TranslateRequest(path)).flagged
    system = {"role": "system", "content": "[plamo-translate]\ntarget_lang=en\nsource_lang=ja"}
    yesterday = {"role": "user", "content": "昨日"}
    today = {"role": "user", "content": "今日"}
    assert [r["messages"] for r in fake_llm.requests] == [
        [system, yesterday],
        [system, yesterday, {"role": "assistant", "content": "Yesterday"}, today],
        [system, today],
    ]
    tr = segments(path)[1].translations["en"]
    assert (tr["text"], tr["attempts"]) == ("Today", 2)


@pytest.mark.parametrize("fake_llm", ["plamo"], indirect=True)
def test_plamo_no_identical_retry(fake_llm):
    # the first line has no context: asking again without context would be the same request
    path = import_text("昨日").project
    fake_llm.respond = lambda body: "昨日"
    assert translate_project(TranslateRequest(path)).flagged
    assert len(fake_llm.requests) == 1
    assert segments(path)[0].translations["en"]["attempts"] == 1


def requested_ids(server):
    return [[row["id"] for row in payload(body)["translate"]] for body in server.requests]


@pytest.mark.parametrize("fault,reason", [
    ("missing", "missing"), ("duplicate", "duplicate"), ("blank", "blank"),
    ("empty_id", "missing"), ("invented", "missing"),
])
def test_retry_only_invalid_rows(fake_llm, fault, reason):
    path = import_text("一\n二\n三").project
    a, b, c = [s.id for s in segments(path)]

    def respond(body):
        rows = json.loads(batch_reply(body))["translations"]
        bad = next(r for r in rows if r["id"] == b)
        if fault == "missing":
            rows.remove(bad)
        elif fault == "duplicate":
            rows.append(bad)
        elif fault == "blank":
            bad["text"] = "  "
        else:
            bad["id"] = "" if fault == "empty_id" else "unknown"
        return json.dumps({"translations": rows})

    fake_llm.respond = respond
    result = translate_project(TranslateRequest(path))
    assert requested_ids(fake_llm) == [[a, b, c], [b]]
    flag, = result.flagged
    assert flag["id"] == b and reason in flag["problems"][0]
    first, failed, last = [s.translations["en"] for s in segments(path)]
    assert first["text"] == last["text"] == "Hello"
    assert not first["problems"] and not last["problems"]
    assert failed["text"] == "" and failed["problems"] == flag["problems"]


@pytest.mark.parametrize("variant", ["reordered", "extra", "fenced"])
def test_keep_valid_ids(fake_llm, variant):
    path = import_text("一\n二").project
    a, b = [s.id for s in segments(path)]
    rows = [{"id": a, "text": "One"}, {"id": b, "text": "Two"}]
    if variant == "reordered":
        rows.reverse()
    elif variant == "extra":
        rows.append({"id": "unknown", "text": "Ignore"})
    reply = json.dumps({"translations": rows})
    if variant == "fenced":
        reply = "```json\n" + reply + "\n```"
    fake_llm.respond = lambda body: reply
    assert not translate_project(TranslateRequest(path)).flagged
    assert requested_ids(fake_llm) == [[a, b]]
    assert [s.translations["en"]["text"] for s in segments(path)] == ["One", "Two"]


def test_non_json_bisects_until_singletons(fake_llm):
    path = import_text("一\n二\n三\n四").project
    ids = [s.id for s in segments(path)]

    def respond(body):
        rows = payload(body)["translate"]
        return batch_reply(body) if len(rows) == 1 and rows[0]["id"] != ids[-1] else "not JSON"

    fake_llm.respond = respond
    result = translate_project(TranslateRequest(path))
    a, b, c, d = ids
    assert requested_ids(fake_llm) == [ids, [a, b], [a], [b], [c, d], [c], [d]]
    flag, = result.flagged
    assert flag["id"] == d and "JSON" in flag["problems"][0]
    rows = segments(path)
    assert [s.translations["en"]["text"] for s in rows] == ["Hello"] * 3 + [""]
    assert rows[-1].translations["en"]["problems"] == flag["problems"]


def test_endpoint_trust():
    url = "http://192.0.2.1:8080"
    with pytest.raises(ProviderError, match="loopback"):
        Endpoint(url, "fake")
    assert Endpoint(url, "fake", trusted_hosts=["192.0.2.1"]).url == url


@both_formats
def test_cancel_after_completed_group(fake_llm):
    path = import_text("一\n二\n三").project
    a, _, c = segments(path)
    cancel = threading.Event()

    def stop_after_first(fraction, stage):
        if fraction == 0.5:
            cancel.set()

    with pytest.raises(Cancelled):
        translate_project(TranslateRequest(path, segment_ids=[a.id, c.id]), stop_after_first, cancel)
    first, middle, last = segments(path)
    assert first.translations["en"]["text"] == "Hello"
    assert not middle.translations and not last.translations
    assert len(fake_llm.requests) == 1


@pytest.mark.parametrize("fake_llm,completed", [("plamo", 1), ("json-batch", 12)], indirect=["fake_llm"])
def test_cancel_inside_group(fake_llm, completed):
    path = import_text("\n".join(f"行{i}" for i in range(completed + 1))).project
    cancel = threading.Event()

    def stop_after_response(fraction, stage):
        if 0 < fraction < 1:
            cancel.set()

    with pytest.raises(Cancelled):
        translate_project(TranslateRequest(path), stop_after_response, cancel)
    assert len(fake_llm.requests) == 1
    rows = segments(path)
    assert not rows[-1].translations
    assert [s.translations.get("en", {}).get("text") for s in rows[:-1]] == ["Hello"] * completed


def test_blank_manual_translation_is_protected(fake_llm):
    path = import_text("一").project
    with Project.open(path) as project:
        row, = project.segments()
        set_manual_translation(project, row.id, "en", "")
    result = translate_project(TranslateRequest(path, force=True))
    assert result.skipped_protected == 1 and not fake_llm.requests
    assert segments(path)[0].translations["en"]["state"] == "manual"


def test_source_edited_during_request(fake_llm):
    path = import_text("一").project
    row, = segments(path)

    def respond(body):
        with Project.open(path) as project:
            project.set_text(row.id, "二")
        return batch_reply(body)

    fake_llm.respond = respond
    translate_project(TranslateRequest(path))
    edited, = segments(path)
    assert edited.text_ja == "二"
    tr = edited.translations.get("en")
    assert tr is None or (tr["source_text"] == "一" and tr["stale"])


def test_null_translation_is_invalid(fake_llm):
    path = import_text("一").project
    row, = segments(path)
    fake_llm.respond = lambda body: json.dumps({"translations": [{"id": row.id, "text": None}]})
    result = translate_project(TranslateRequest(path))
    assert result.flagged and segments(path)[0].translations["en"]["problems"]


def test_json_retry_attempt_count(fake_llm):
    path = import_text("一\n二").project
    fake_llm.respond = lambda body: "invalid" if len(payload(body)["translate"]) > 1 else batch_reply(body)
    assert not translate_project(TranslateRequest(path)).flagged
    assert [len(ids) for ids in requested_ids(fake_llm)] == [2, 1, 1]
    assert [s.translations["en"]["attempts"] for s in segments(path)] == [2, 2]
