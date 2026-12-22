"""Consensus recognition with a fake Whisper worker: the agreed version per line, protections, undo."""
from types import SimpleNamespace

import pytest

from kotowanko.project.store import Project, Segment, new_id
from kotowanko.services import consensus
from kotowanko.timebase import TimeBase


def test_medoid_prefers_agreement_and_reazonspeech_on_ties():
    assert consensus.medoid(["きょうはいいてんき", "きょうはいいてんき", "けふはよいてんき"]) == 0
    assert consensus.medoid(["きょうわいいてんき", "きょうはいいてんきね", "きょうはいいてんきね"]) == 1
    assert consensus.medoid(["あ", "いう", "えお"]) == 0  # nobody agrees: the first recognition stays


def _line(start_ms, end_ms, text, **kwargs):
    return Segment(new_id(), "source", 1, start_ms, end_ms, 1, 1000, text, **kwargs)


@pytest.fixture
def project(tmp_path, monkeypatch):
    path = tmp_path / "test.koto"
    (tmp_path / "source").touch()
    lines = [_line(1000, 2000, "きょうわいいてんき", translations={"en": {"text": "x", "stale": False}}),
             _line(3000, 4000, "まってよ"),
             _line(5000, 6000, "あかるい", review_state="edited"),
             _line(7000, 8000, "We go", formatting={"lang": "en"}),
             _line(9000, 10000, "らららー", formatting={"theme_song": True})]
    with Project.create(path) as p:
        sid = p.add_source(tmp_path / "source", "synthetic", {"kind": "text"})
        rid = p.start_run(source_id=sid, stream_index=1, range_start_ticks=0, range_end_ticks=None,
                          tb=TimeBase(1, 1000), engine="fake", model="fake", preset="fake", settings={}, audio={})
        p.finish_run(rid, "done")
        for s in lines:
            s.source_id, s.run_id = sid, rid
            p.insert_segment(s)
    track = SimpleNamespace(sample_rate=16000, origin=0, path=tmp_path / "audio.wav", stream_index=1)
    monkeypatch.setattr(consensus, "listening_audio", lambda p, sid=None, cancel=None: (p.sources()[0], track, True))
    monkeypatch.setattr(consensus, "available", lambda: (True, ""))
    monkeypatch.setattr(consensus.engines, "engine", lambda name: SimpleNamespace(python="py", worker="w"))
    monkeypatch.setattr(consensus.engines, "find_model", lambda name: SimpleNamespace(path="large-v3"))
    return path


def test_lines_take_the_agreed_version(project, monkeypatch):
    heard = {"anime": ["きょうはいいてんき", "まってよ"], "large-v3": ["きょうはいいてんき", "まってね"]}
    requests = []

    def worker(python, script, request, emit, cancel, **kw):
        requests.append(request)
        key = "large-v3" if request["model"] == "large-v3" else "anime"
        for i, text in enumerate(heard[key][:len(request["clips"])]):
            emit({"event": "clip", "index": i, "text": text})
    monkeypatch.setattr(consensus, "run_worker", worker)
    res = consensus.run(project, all_lines=True)
    assert (res.lines, res.changed) == (2, 1)  # edited, English and song lines are left alone
    assert requests[0]["clips"] == [[int(0.7 * 16000), int(2.3 * 16000)], [int(2.7 * 16000), int(4.3 * 16000)]]
    assert [r["no_repeat_ngram_size"] for r in requests] == [5, 0]
    assert requests[1]["clips"] == requests[0]["clips"][:1] and res.skipped_agreed == 1  # まってよ already agreed
    with Project.open(project) as p:
        first, second, *rest = p.segments()
        assert first.text_ja == "きょうはいいてんき" and first.review_state == "flagged"
        assert first.translations["en"]["stale"] and first.flags[-1]["code"] == "consensus"
        assert "きょうわいいてんき" in [c["text"] for c in first.formatting["candidates"]]
        assert second.text_ja == "まってよ"  # ReazonSpeech already agreed with one of them
        assert p.undo() == "Consensus recognition"
        assert p.segments()[0].text_ja == "きょうわいいてんき"


def test_only_the_slower_half_by_default():
    lines = [_line(0, 1000, "あ"), _line(1000, 2000, "あいうえおかきくけこ"), _line(2000, 4000, "あいう"),
             _line(4000, 5000, "あいうえおかき")]
    assert [s.text_ja for s in consensus.slow_half(lines)] == ["あ", "あいう", "あいうえおかき"]


def test_clips_are_packed_into_windows(monkeypatch):
    import runpy
    import sys
    from pathlib import Path
    monkeypatch.setitem(sys.modules, "_proto", SimpleNamespace(emit=lambda *a, **k: None, usage=lambda: {}))
    worker = Path(consensus.__file__).parents[1] / "workers" / "fw_worker.py"
    packs = runpy.run_path(str(worker))["_packs"]
    sr = 16000
    clips = [[0, 10 * sr], [11 * sr, 21 * sr], [22 * sr, 30 * sr], [40 * sr, 41 * sr]]
    assert packs(clips, sr, sr // 2) == [[0, 1], [2, 3]]  # 10 + 0.5 + 10 fits; adding 8 more would not


def test_pending_once_per_reazonspeech_recognition(project, monkeypatch):
    assert not consensus.pending(project)  # a Whisper (here "fake") first hearing is not rechecked automatically
    with Project.open(project) as p:
        sid = p.sources()[0]["id"]
        rid = p.start_run(source_id=sid, stream_index=1, range_start_ticks=0, range_end_ticks=None,
                          tb=TimeBase(1, 1000), engine="reazonspeech-k2", model="reazon", preset="reazon",
                          settings={}, audio={})
        p.finish_run(rid, "done")
    assert consensus.pending(project)
    monkeypatch.setattr(consensus, "run_worker", lambda *a, **k: None)
    consensus.run(project)
    assert not consensus.pending(project)  # done for this recognition, even when nothing changed
