from types import SimpleNamespace

import pytest

from kotowanko.project.store import Project
from kotowanko.services import escalate
from kotowanko.services.importer import import_file
from kotowanko.timebase import TimeBase


@pytest.mark.parametrize("original,a,b,hearing,expected", [
    ("前猫後", 1, 2, "前犬後", "犬"),
    ("前猫後", 1, 2, "別前猫後末", "猫"),
    ("前猫後", 1, 2, "前後", ""),
    ("前猫後", 1, 2, "", ""),
    ("猫", 0, 1, "猫だ", "猫だ"),
    ("前猫後", 1, 2, "前黒猫だ後", "猫だ"),
    ("前猫後", 1, 2, "前子犬後", "子犬"),
    ("abcd", 1, 3, "12345678", "3456"),
])
def test_map_span(original, a, b, hearing, expected):
    assert escalate._map_span(original, a, b, hearing) == expected


def _candidate(p, *texts):
    tb = TimeBase(1, 1000)
    with p.tx():
        run = p.start_run(source_id=p.sources()[0]["id"], stream_index=0, range_start_ticks=0,
                          range_end_ticks=None, tb=tb, engine="fake", model="fake", preset="fake",
                          settings={"candidate_only": True}, audio={})
        for i, text in enumerate(texts):
            p.add_raw_segment(run, i, i * 1000, (i + 1) * 1000, tb, text, [], {})
        p.finish_run(run, "done")
    return run


@pytest.fixture
def project(tmp_path):
    src = tmp_path / "lines.srt"
    src.write_text("".join(f"{i}\n00:00:0{i},000 --> 00:00:0{i+1},000\n{text}\n\n"
                           for i, text in enumerate("前猫後", 1)))
    return import_file(src).project


def test_run_text(project):
    with Project.open(project) as p:
        run = _candidate(p, "  日 本　 語 ", " です　 A B ")
        assert escalate._run_text(p, run) == "日本語ですA B"


def test_escalate_votes_rerun_and_undo(project, monkeypatch):
    other = {"text": "別", "engine": "crosscheck"}
    with Project.open(project) as p:
        target = p.segments()[1]
        with p.edit("Prior candidates") as edit:
            before = target.snapshot()
            target.formatting["candidates"] = [other]
            edit.update(target, before)

    hearings = {"plain": "前鳥後", "denoise-gtcrn": "前犬後", "vocals": "前 犬　後"}
    requests = []

    def transcribe(req, progress, cancel):
        requests.append(req)
        if req.audio_variant == "voice-band":
            raise RuntimeError("synthetic failure")
        with Project.open(req.project) as p:
            return SimpleNamespace(run_id=_candidate(p, hearings[req.audio_variant]))

    monkeypatch.setattr(escalate.tsvc, "transcribe", transcribe)
    monkeypatch.setattr(escalate.P, "PRESETS", {"fake": SimpleNamespace(available=True, label="Fake")})
    monkeypatch.setattr(escalate, "available", lambda variant: True)
    result = escalate.escalate(project, target.id, ("voice-band", "denoise-gtcrn", "vocals"), ("fake",))
    assert [r.audio_variant for r in requests] == ["plain", "voice-band", "denoise-gtcrn", "vocals"]
    assert all(r.candidate_only and not r.vad_clip and r.start < 1 and r.end > 4 for r in requests)
    assert result.candidates == 2 and "synthetic failure" in result.attempts[1]["error"]
    with Project.open(project) as p:
        first = p.get_segment(target.id).formatting["candidates"]
        assert first[0] == other
        assert [(c["text"], c["votes"]) for c in first[1:]] == [("犬", 2), ("鳥", 1)]
        assert first[1]["run"] == result.attempts[2]["run"]
        assert len(set(first[1]["heard_by"])) == 2
        assert all(c["escalated"] for c in first[1:])
        assert [s.text_ja for s in p.segments()] == list("前猫後")

    hearings["plain"] = hearings["vocals"] = "前魚後"
    escalate.escalate(project, target.id, ("vocals",), ("fake",))
    with Project.open(project) as p:
        kept, new = p.get_segment(target.id).formatting["candidates"]
        assert kept == other and (new["text"], new["votes"]) == ("魚", 2)
        assert [s.text_ja for s in p.segments()] == list("前猫後")
        p.undo()
        assert p.get_segment(target.id).formatting["candidates"] == first
        p.undo()
        assert p.get_segment(target.id).formatting["candidates"] == [other]


def test_whole_passage_includes_leading_insertion():
    assert escalate._map_span("猫", 0, 1, "黒猫") == "黒猫"
