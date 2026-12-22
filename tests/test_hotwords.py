"""Series name biasing with synthetic projects and a fake worker runtime."""
import runpy
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

from kotowanko.japanese import names
from kotowanko.project.store import Project, Segment
from kotowanko.services import glossary as g, pipeline, transcribe as tsvc
from kotowanko.timebase import TimeBase


@pytest.mark.parametrize("value, expected", [
    (None, []), (" /,、\n", []), ([], []),
    (" ユウキ,ハル/ユウキ、春子\n太郎\t次郎　三郎 ", ["ユウキ", "ハル", "春子", "太郎", "次郎", "三郎"]),
    ([" ユウキ ", "", "ハル", "ユウキ", " "], ["ユウキ", "ハル"]),
])
def test_split_hotwords(value, expected):
    assert tsvc.split_hotwords(value) == expected


@pytest.mark.parametrize("settings, expected, score", [
    ({}, [], 1.5),
    ({"hotwords": "ハル、ユウキ/ハル"}, ["ハル", "ユウキ"], 1.5),
    ({"hotwords": ["ハル"], "hotwords_score": "2.25"}, ["ハル"], 2.25),
])
def test_reazon_request(monkeypatch, settings, expected, score):
    spans = [[100, 2000]]
    monkeypatch.setattr(tsvc, "run_vad", lambda *args: spans)
    req = tsvc._build_request("reazonspeech-k2", SimpleNamespace(files={}),
                              SimpleNamespace(path=Path("fake.wav")), settings, 2, {}, None, Mock())
    assert req["spans"] == spans
    assert req["hotwords"] == expected
    assert req["hotwords_score"] == score
    assert isinstance(req["hotwords_score"], float)


@pytest.mark.parametrize("method, words, biased", [
    ("modified_beam_search", ["ユウキ", "ハル"], True),
    ("modified_beam_search", [], False),
    ("greedy_search", ["ユウキ", "ハル"], False),
])
def test_reazon_worker(monkeypatch, method, words, biased):
    events = []
    audio = np.zeros(64000, dtype=np.float32)
    proto = SimpleNamespace(read_wav_mono16k=lambda path: (audio, 16000), usage=lambda: {},
                            emit=lambda event, **data: events.append((event, data)))
    factory = Mock()
    rec = factory.return_value
    streams = [Mock() for _ in range(4)]
    rec.create_stream.side_effect = streams

    def decode(stream):
        stream.accept_waveform.assert_called_once()
        rate, samples = stream.accept_waveform.call_args.args
        assert (rate, len(samples)) == (16000, 16000)
        stream.result = SimpleNamespace(text=" ハル ", tokens=["ハ", "ル"], timestamps=[0.125, 0.75])

    rec.decode_stream.side_effect = decode
    asr = SimpleNamespace(audio_from_numpy=lambda a, sr: SimpleNamespace(waveform=a, samplerate=sr))
    pad = Mock(side_effect=lambda a, seconds: a)
    modules = {
        "_proto": proto,
        "sherpa_onnx": SimpleNamespace(__version__="fake", OfflineRecognizer=SimpleNamespace(from_transducer=factory)),
        "reazonspeech.k2.asr": asr,
        "reazonspeech.k2.asr.audio": SimpleNamespace(norm_audio=lambda a: a, pad_audio=pad),
        "reazonspeech.k2.asr.transcribe": SimpleNamespace(PAD_SECONDS=0.5),
    }
    for key, module in modules.items():
        monkeypatch.setitem(sys.modules, key, module)
    # Execute a fresh module so the worker's top-level emit binding never leaks.
    worker = Path(tsvc.__file__).parents[1] / "workers" / "reazon_worker.py"
    main = runpy.run_path(str(worker))["main"]
    main({"audio": "fake.wav", "model": {k: k for k in ("encoder", "decoder", "joiner", "tokens")},
          "spans": [[16000, 32000], [48000, 64000]], "decoding_method": method,
          "hotwords": words, "hotwords_score": 2.25})

    factory.assert_called_once()
    kwargs = factory.call_args.kwargs
    assert kwargs["decoding_method"] == method
    if biased:
        assert kwargs["modeling_unit"] == "cjkchar"
        assert kwargs["hotwords_score"] == 2.25
    else:
        assert "modeling_unit" not in kwargs and "hotwords_score" not in kwargs
    # with hotwords, every piece is also decoded without them (the same text here, so the biased one is used)
    assert rec.create_stream.call_args_list == ([call("ユウキ/ハル"), call()] if biased else [call()]) * 2
    assert [c.args[1] for c in pad.call_args_list] == [0.5, 0.5]
    segments = [data for event, data in events if event == "segment"]
    assert len(segments) == 2
    for seg, start in zip(segments, [1, 3]):
        assert (seg["start"], seg["end"], seg["text"]) == (start, start + 1, "ハル")
        assert seg["words"] == [
            {"text": "ハ", "start": start, "end": start + 0.25, "prob": None},
            {"text": "ル", "start": start + 0.25, "end": start + 1, "prob": None},
        ]
    event, done = events[-1]
    assert event == "done" and done["segments"] == 2
    assert done["backend"]["hotwords"] == (2 if biased else 0)


@pytest.mark.parametrize("plain, biased, ok", [
    ("黒金くんが何と言おうと", "黒鉄くんが何と言おうと", True),  # the name and its honorific
    ("黒金くんのこと", "黒鉄君のこと", True),
    ("教科書開いていいぞ森田さん", "いいぞ森田さん", False),  # a sentence deleted away from the name
    ("顔してる森田さん", "顔してみたい森田さん", False),  # an unrelated change elsewhere
    ("おはよう", "おはよう", True),
    ("あれおはよう", "黒鉄はおはよう", True),  # a misheard word becomes the name
    ("あれおはようまたね", "黒鉄はおはよう", False),  # and a deletion beside it
    ("今日はいい天気", "今日は良い天気", False),  # no hotword in the biased text at all
])
def test_hotword_guard(monkeypatch, plain, biased, ok):
    monkeypatch.setitem(sys.modules, "_proto", SimpleNamespace(emit=None))
    worker = Path(tsvc.__file__).parents[1] / "workers" / "reazon_worker.py"
    names_only = runpy.run_path(str(worker))["names_only"]
    assert names_only(plain, biased, ["黒鉄", "森田"]) is ok


def add_run(project, source, hotwords, status="done"):
    rid = project.start_run(source_id=source, stream_index=0, range_start_ticks=0,
                            range_end_ticks=None, tb=TimeBase(1, 1000), engine="reazonspeech-k2",
                            model="fake", preset="reazon", settings={"hotwords": hotwords}, audio={})
    project.finish_run(rid, status)
    return rid


@pytest.fixture
def job(tmp_path):
    media = tmp_path / "Different - 01.mkv"
    media.touch()
    path = tmp_path / "custom.koto"
    with Project.create(path) as project:
        g.set_series(project, "Show")
        source = project.add_source(media, "fake", {})
        rid = add_run(project, source, "ハル/ユウキ")
        project.insert_segment(Segment("line", source, 0, 0, 1000, 1, 1000, text_ja="ハル", run_id=rid))
    return pipeline.SubtitleJob(media, project=path, preset="reazon")


def test_series_hotwords(job):
    g.save(g.Glossary("Show", [
        g.Entry("花子", "Hanako", enabled=True, origin="user", kind="other"),
        g.Entry("ハル", "Haru", enabled=True, confidence="high", episodes=2),
        g.Entry("ユウキ", "Yuki", enabled=True, confidence="high", episodes=1),  # one episode: not yet
        g.Entry("ナツ", "Natsu", enabled=True, confidence="medium", episodes=3),
        g.Entry("アキ", "Aki", enabled=True, origin="online", role="MAIN"),
        g.Entry("フユ", "Fuyu", enabled=True, origin="online", role="BACKGROUND"),
        g.Entry("田中", "Tanaka", enabled=True, confidence="medium", episodes=1),
        g.Entry("春", "Haru", enabled=True, origin="user"),
        g.Entry("Bob", "Bob", enabled=True, origin="user"),
        g.Entry("東京", "Tokyo", enabled=True, origin="user", kind="place"),
        g.Entry("太郎", "Taro", enabled=False, confidence="high"),
    ]))
    expected = ["アキ", "ハル", "花子"]
    assert pipeline.series_hotwords(job) == expected
    assert pipeline.series_hotwords(replace(job, names="use")) == expected
    assert pipeline.series_hotwords(replace(job, names="off")) == []
    assert pipeline.series_hotwords(replace(job, preset="accurate")) == []


def test_last_hotwords_only_latest_done(job):
    assert pipeline._last_hotwords(job.project) == {"ハル", "ユウキ"}
    with Project.open(job.project) as project:
        source = project.sources()[0]["id"]
        add_run(project, source, ["花子", "太郎"])
        add_run(project, source, "次郎", "failed")
    assert pipeline._last_hotwords(job.project) == {"花子", "太郎"}


@pytest.mark.parametrize("fields, protected", [
    ({}, False), ({"review_state": "flagged"}, False),
    ({"review_state": "edited"}, True), ({"review_state": "approved"}, True),
    ({"review_state": "deferred"}, True), ({"locks": ["timing"]}, True),
    ({"translations": {"en": {"state": "manual"}}}, True),
    ({"translations": {"en": {"state": "approved"}}}, True),
    ({"translations": {"en": {"state": "draft"}}}, False),
])
def test_user_work(job, fields, protected):
    with Project.open(job.project) as project:
        source = project.sources()[0]["id"]
        project.insert_segment(Segment("second", source, 0, 1000, 2000, 1, 1000, **fields))
    assert pipeline._has_user_work(job.project) is protected


@pytest.mark.parametrize("changes", [
    {"names": "off"}, {"names": "use"}, {"preset": "accurate"}, {"project": None},
])
def test_refine_ineligible(job, changes, monkeypatch):
    build, recognise = Mock(), Mock()
    monkeypatch.setattr(g, "build", build)
    monkeypatch.setattr(pipeline, "recognise", recognise)
    assert pipeline.refine_names(replace(job, **changes)) is False
    build.assert_not_called()
    recognise.assert_not_called()


def test_refine_protects_user_work(job, monkeypatch):
    with Project.open(job.project) as project:
        project.set_text("line", "修正")
    build, recognise = Mock(), Mock()
    monkeypatch.setattr(g, "build", build)
    monkeypatch.setattr(pipeline, "recognise", recognise)
    assert pipeline.refine_names(job) is False
    build.assert_not_called()
    recognise.assert_not_called()


@pytest.mark.parametrize("words, rerun", [
    ([], False), (["ユウキ"], False), (["ハル", "ユウキ"], False), (["ハル", "花子"], True),
])
def test_refine_uses_rebuilt_glossary(job, monkeypatch, words, rerun):
    def rebuild(series, paths):
        g.save(g.Glossary(series, [g.Entry(w, "name", enabled=True, origin="user") for w in words]))

    build, recognise = Mock(side_effect=rebuild), Mock()
    monkeypatch.setattr(g, "build", build)
    monkeypatch.setattr(pipeline, "recognise", recognise)
    assert pipeline.refine_names(job) is rerun
    build.assert_called_once_with("Show", [job.project])
    if rerun:
        recognise.assert_called_once()
        assert recognise.call_args.args[0] == replace(job, recognise="always")
        assert recognise.call_args.kwargs["hotwords"] == words
        assert job.recognise == "if-needed"
    else:
        recognise.assert_not_called()


def test_refine_protects_manual_timing(job, monkeypatch):
    with Project.open(job.project) as project:
        project.set_times("line", 125, 875)
    g.set_entry("Show", "花子", "Hanako")
    monkeypatch.setattr(g, "build", Mock())
    recognise = Mock()
    monkeypatch.setattr(pipeline, "recognise", recognise)
    assert pipeline.refine_names(job) is False
    recognise.assert_not_called()


@pytest.mark.parametrize("override, expected", [
    (None, "ハル 花子"), (["ユウキ"], "ユウキ"), ([], None),
])
def test_recognise_request(tmp_path, monkeypatch, override, expected):
    job = pipeline.SubtitleJob(tmp_path / "Show - 01.mkv", preset="reazon", project=tmp_path / "new.koto")
    g.set_entry("Show", "花子", "Hanako")
    g.set_entry("Show", "ハル", "Haru")
    transcribe = Mock(return_value=SimpleNamespace(backend={"engine": "fake"}))
    monkeypatch.setattr(tsvc, "transcribe", transcribe)
    assert pipeline.recognise(job, hotwords=override) == {"engine": "fake"}
    transcribe.assert_called_once()
    req = transcribe.call_args.args[0]
    assert isinstance(req, tsvc.TranscribeRequest)
    assert req.hotwords == expected


def test_build_remembers_external_project_and_preserves_missing_episode(job, monkeypatch):
    def extract(lines):
        return {s: names.Candidate(s, reading=s, count=1) for s in lines}

    monkeypatch.setattr(names, "extract", extract)
    monkeypatch.setattr(names, "classify", lambda c, episodes: ("high", "fixture"))
    first = g.build("Show", [job.project])
    assert first.get("ハル").origin == "auto"
    with Project.open(job.project) as project:
        project.set_text("line", "ユウキ")
    rebuilt = g.build("Show")
    assert rebuilt.projects == [str(job.project)]
    assert rebuilt.get("ハル") is None
    assert rebuilt.get("ユウキ").origin == "auto"
    job.project.unlink()
    missing = g.build("Show")
    assert missing.projects == [str(job.project)]
    assert missing.get("ユウキ") == rebuilt.get("ユウキ")
    assert g.load("Show") == missing
