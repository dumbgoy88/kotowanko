"""Review synthetic drafts with in-process reviewers and temporary CLI stand-ins."""

import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from kotowanko import cli
from kotowanko.media.extract import Cancelled
from kotowanko.project.store import Project
from kotowanko.services import glossary, review, translate
from kotowanko.services.importer import import_text


@pytest.fixture(autouse=True)
def no_dictionary(monkeypatch):
    monkeypatch.setattr(translate, "idiom_hints", lambda text: [])


def episode(*lines):
    path = import_text("\n".join(lines or ["こんにちは"])).project
    with Project.open(path) as project, project.edit("Draft") as group:
        for i, seg in enumerate(project.segments(), 1):
            before = seg.snapshot()
            seg.translations["en"] = dict(text=f"Draft {i}", state="machine", stale=False)
            group.update(seg, before)
    return path


def rows(path):
    with Project.open(path) as project:
        return project.segments()


def change(key="L1", en="Hello there!", misheard=False):
    return dict(id=key, en=en, reason="Greeting", misheard=misheard)


class Reviewer:
    def __init__(self, *changes, during=None):
        self.changes = list(changes)
        self.payloads = []
        self.during = during

    def ask(self, system, payload, cancel):
        self.payloads.append(json.loads(payload))
        if self.during:
            self.during()
        return {"changes": self.changes}


def run(path, fake, **kwargs):
    return review.review_project(review.ReviewRequest(path, "claude", **kwargs), reviewer=fake)


def test_force_preserves_fixed_and_stale():
    path = episode("一", "二", "三", "四", "五", "六")
    with Project.open(path) as project, project.edit("Protect") as group:
        for seg, state in zip(project.segments(), ["manual", "approved", "kept", "locked", "stale"]):
            before = seg.snapshot()
            if state == "locked":
                seg.locks = ["translation:en"]
            elif state == "stale":
                seg.translations["en"]["stale"] = True
            else:
                seg.translations["en"]["state"] = state
            group.update(seg, before)
    originals = rows(path)
    fake = Reviewer(*(change(f"L{i}") for i in range(1, 7)))
    result = run(path, fake, force=True)
    assert (result.reviewed, result.changed) == (1, 1)
    lines = fake.payloads[0]["lines"]
    assert [line["id"] for line in lines if line.get("fixed")] == ["L1", "L2", "L3", "L4"]
    assert lines[4]["context"] is True
    assert {r["id"] for r in result.rejected} == {f"L{i}" for i in range(1, 6)}
    assert rows(path)[:5] == originals[:5]
    assert rows(path)[5].translations["en"]["text"] == "Hello there!"


def test_refuse_invalid_changes():
    path = episode("こんにちは", "こんばんは")
    result = run(path, Reviewer(change("L99"), change("L1", "  "), change("L2", "こんばんは")))
    assert {r["id"] for r in result.rejected} == {"L99", "L1", "L2"}
    assert result.changed == 0
    assert [s.translations["en"]["text"] for s in rows(path)] == ["Draft 1", "Draft 2"]


def test_reject_null_english():
    path = episode()
    result = run(path, Reviewer(change(en=None)))
    assert [r["id"] for r in result.rejected] == ["L1"]
    assert rows(path)[0].translations["en"]["text"] == "Draft 1"


def test_review_flags_and_undo():
    path = episode("こんにちは", "やあ")
    with Project.open(path) as project:
        project.set_review_state(project.segments()[1].id, "edited")
    original = rows(path)
    result = run(path, Reviewer(change(misheard=True), change("L2", misheard=True)))
    assert (result.changed, result.misheard) == (2, 2)
    first, second = rows(path)
    assert (first.review_state, second.review_state) == ("flagged", "edited")
    for i, seg in enumerate([first, second], 1):
        tr = seg.translations["en"]
        assert (tr["text"], tr["state"]) == ("Hello there!", "machine")
        assert (tr["review"]["draft"], tr["review"]["reason"]) == (f"Draft {i}", "Greeting")
        assert any(f["code"] == "review_asr" and f["heuristic"] for f in seg.flags)
    with Project.open(path) as project:
        project.undo()
    assert rows(path) == original


def test_repeat_skips_both_changed_and_accepted_drafts():
    path = episode("一", "二")
    fake = Reviewer(change())
    assert run(path, fake).reviewed == 2
    assert run(path, fake).reviewed == 0
    assert len(fake.payloads) == 1
    assert run(path, fake, force=True).reviewed == 2
    assert len(fake.payloads) == 2


def test_unit_review():
    path = episode("来て。", "座って。")
    with Project.open(path) as project, project.edit("Group pieces") as group:
        parts = project.segments()
        for seg in parts:
            before = seg.snapshot()
            seg.translations["en"].update(unit=[s.id for s in parts], unit_text="Come. Sit.")
            group.update(seg, before)
    text = "Come here. Sit down."
    fake = Reviewer(change(en=text))
    result = run(path, fake)
    assert result.reviewed == result.changed == 1
    line, = fake.payloads[0]["lines"]
    assert (line["ja"], line["en"]) == ("来て。座って。", "Come. Sit.")
    trs = [s.translations["en"] for s in rows(path)]
    assert [t["text"] for t in trs] == ["Come here.", "Sit down."]
    assert all(t["unit_text"] == text and t["review"]["draft"] == "Come. Sit." for t in trs)


def test_source_edited_during_review():
    path = episode()

    def edit():
        # Keep the draft current to isolate the Japanese snapshot check from the stale check.
        with Project.open(path) as project, project.edit("Correct source") as group:
            seg, = project.segments()
            before = seg.snapshot()
            seg.text_ja = "おはよう"
            group.update(seg, before)

    assert run(path, Reviewer(change(), during=edit)).changed == 0
    seg, = rows(path)
    assert seg.text_ja == "おはよう"
    assert seg.translations["en"]["text"] == "Draft 1"


def test_locked_during_review():
    path = episode()

    def lock():
        with Project.open(path) as project:
            project.set_locks(project.segments()[0].id, ["translation:en"])

    run(path, Reviewer(change(), during=lock))
    assert rows(path)[0].translations["en"]["text"] == "Draft 1"


def test_context_and_notes(monkeypatch):
    monkeypatch.setattr(review, "CHUNK", 2)
    monkeypatch.setattr(review, "CONTEXT", 1)
    monkeypatch.setattr(translate, "idiom_hints", lambda text: [("一目置く", "respect")] if "一目" in text else [])
    glossary.set_entry("Series", "ハル", "Haru")
    path = episode("ハルに一目置く", "二", "三", "四")
    fake = Reviewer()
    assert run(path, fake, parallel=1, series="Series").requests == 2
    first, _ = fake.payloads
    assert first["names"] == [{"ja": "ハル", "en": "Haru"}]
    assert first["lines"][0]["notes"] == ["一目置く: respect"]
    assert [[(r["id"], r.get("context", False)) for r in p["lines"]] for p in fake.payloads] == [
        [("L1", False), ("L2", False), ("L3", True)],
        [("L2", True), ("L3", False), ("L4", False)],
    ]


@pytest.mark.parametrize("raw", ['```json\n{"changes": []}\n```', 'answer: {"changes": []} end'])
def test_parse_json(raw):
    assert review._parse_json(raw) == {"changes": []}


def test_missing_changes():
    with pytest.raises(review.ReviewError, match="changes"):
        review._parse_json('{"other": []}')


def test_unknown_reviewer():
    with pytest.raises(review.ReviewError, match="unknown reviewer"):
        review.make_reviewer("unknown")


@pytest.fixture
def fake_cli(tmp_path, monkeypatch):
    record = tmp_path / "call.json"
    monkeypatch.setenv("CALL_RECORD", str(record))
    monkeypatch.setenv("ANSWER", json.dumps({"changes": [change()]}))
    monkeypatch.setenv("FAKE_MODE", "ok")
    script = r"""
import json, os, sys, time
from pathlib import Path

args = sys.argv[1:]
call = dict(args=args, stdin=sys.stdin.read(), cwd=os.getcwd(), files=os.listdir(), pid=os.getpid())
answer = os.environ["ANSWER"]
if Path(sys.argv[0]).name == "codex":
    call["schema"] = json.loads(Path(args[args.index("--output-schema")+1]).read_text())
    Path(args[args.index("-o")+1]).write_text(answer)
    print("unstructured stdout")
elif os.environ["FAKE_MODE"] == "error":
    print(json.dumps(dict(is_error=True, result="quota exhausted")))
else:
    print(json.dumps(dict(structured_output=json.loads(answer))))
record = Path(os.environ["CALL_RECORD"])
tmp = record.with_suffix(".tmp")
tmp.write_text(json.dumps(call))
tmp.replace(record)
if os.environ["FAKE_MODE"] == "sleep":
    time.sleep(5)
"""
    for name in ("claude", "codex"):
        exe = tmp_path / name
        exe.write_text(f"#!{sys.executable}\n" + script)
        exe.chmod(0o700)
    from kotowanko.translate import hosted
    monkeypatch.setattr(hosted, "find_cli", lambda name: str(tmp_path / name))
    return record


@pytest.mark.parametrize("name", ["claude", "codex"])
def test_cli_commands(name, fake_cli):
    answer = review.make_reviewer(name).ask("system instructions", "payload")
    assert answer == {"changes": [change()]}
    call = json.loads(fake_cli.read_text())
    args = call["args"]
    assert call["files"] == [] and call["cwd"] != os.getcwd()
    assert call["stdin"].endswith("payload")
    if name == "claude":
        assert args[args.index("--tools") + 1] == ""
        assert {"--strict-mcp-config", "--no-session-persistence"} <= set(args)
        assert json.loads(args[args.index("--json-schema") + 1]) == review.SCHEMA
        assert args[args.index("--system-prompt") + 1] == "system instructions"
    else:
        assert args[args.index("--sandbox") + 1] == "read-only"
        assert {"--ephemeral", "--output-schema", "-o"} <= set(args)
        assert call["schema"] == review.SCHEMA
        assert "system instructions" in call["stdin"]


def test_claude_error(fake_cli, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "error")
    with pytest.raises(review.ReviewError, match="quota exhausted"):
        review.ClaudeCli().ask("system", "payload")


def test_cancel_kills_cli(fake_cli, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "sleep")
    cancel = threading.Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(review.ClaudeCli().ask, "system", "payload", cancel)
        deadline = time.monotonic() + 2
        while not fake_cli.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        cancel.set()
        pid = json.loads(fake_cli.read_text())["pid"]
        with pytest.raises(Cancelled):
            future.result(timeout=2)
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_review_command(fake_cli, capsys):
    path = episode()
    assert cli.main(["review", str(path), "--with", "claude", "--json"]) == 0
    output = capsys.readouterr()
    assert "Sending" in output.err and "Anthropic" in output.err
    data = json.loads(output.out)
    assert (data["reviewer"], data["reviewed"], data["changed"]) == ("claude", 1, 1)
    assert rows(path)[0].translations["en"]["text"] == "Hello there!"
