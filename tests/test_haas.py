"""Haas recognition: the worker's decoding with times, and passes that only fill gaps."""
import importlib.util
import sys
from fractions import Fraction
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from kotowanko.asr import engines, presets
from kotowanko.project.store import Project
from kotowanko.services import (consensus, diagnose, escalate, resegment, second_listen, speech_models,
                                transcribe)
from kotowanko.timebase import TimeBase

from .conftest import make_offset_media, needs_ffmpeg


@pytest.fixture(scope="module")
def worker():
    fake = ModuleType("_proto")  # the real one takes over stdout
    fake.emit = lambda *a, **k: None
    old = sys.modules.get("_proto")
    sys.modules["_proto"] = fake
    path = Path(transcribe.__file__).parents[1] / "workers/haas_worker.py"
    spec = importlib.util.spec_from_file_location("haas_worker_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    yield mod
    sys.modules.pop("_proto")
    if old is not None:
        sys.modules["_proto"] = old


class Session:
    """A joint that answers from a table: frame -> [(label, duration), …], one answer a visit; else a blank."""
    blank_id = 99

    def __init__(self, table, max_symbols=10):
        self.table = {k: list(v) for k, v in table.items()}
        self.max_symbols = max_symbols
        self.emitted = []

    def _joint(self, frame):
        left = self.table.get(int(frame[0]))
        return left.pop(0) if left else (self.blank_id, 1)

    def _emit(self, token, t):
        self.emitted.append((token, t))


def frames(n):
    import numpy as np
    return np.arange(n).reshape(-1, 1)


def test_decode_keeps_the_frame_of_each_label(worker):
    s = Session({2: [(1, 0), (2, 3)], 5: [(3, 1)]})
    assert worker.decode(s, frames(8)) == ([1, 2, 3], [2, 2, 5])
    assert s.emitted == [(1, 2), (2, 5), (3, 6)]


def test_decode_cannot_loop_on_one_frame(worker):
    s = Session({1: [(7, 0)] * 50}, max_symbols=3)
    labels, at = worker.decode(s, frames(3))
    assert labels == [7, 7, 7] and at == [1, 1, 1]


def test_silence_wins_only_by_more_than_its_cost(worker):
    import numpy as np
    weights, bias = SimpleNamespace(joint_out_b=None), np.array([0.0, 1.0, 2.0])  # the last is "nothing said here"
    worker.charge_silence(weights, 2, bias, 1.5)
    assert weights.joint_out_b.tolist() == [0.0, 1.0, 0.5]
    worker.charge_silence(weights, 2, bias, 0.0)  # the next pass starts from the model's own again
    assert weights.joint_out_b.tolist() == bias.tolist() == [0.0, 1.0, 2.0]


def test_characters_written_over_several_labels(worker):
    raw = "犬だ".encode()
    parts = [raw[:1], raw[1:3], raw[3:]]
    tok = SimpleNamespace(text=lambda ids: b"".join(parts[i] for i in ids).decode(errors="replace"))
    assert worker.pieces(tok, [0, 1, 2], [4, 5, 9]) == ("犬だ", [("犬", 5), ("だ", 9)])


def _event(which, start, text, step=0.2):
    words = [{"start": start + i * step, "end": start + (i + 1) * step, "text": c} for i, c in enumerate(text)]
    return {"start": start, "end": start + len(text) * step, "text": text, "words": words, **({"pass": which} if which else {})}


def test_later_passes_only_fill_gaps(tmp_path, monkeypatch):
    audio = SimpleNamespace(sample_rate=16000, num_samples=16000 * 30, sample_to_seconds=lambda s: Fraction(s, 16000))
    with Project.create(tmp_path / "p.koto") as p:
        sid = p.add_source(tmp_path / "p.koto", "x", {})
        tb = TimeBase(1, 16000)
        run = p.start_run(source_id=sid, stream_index=0, range_start_ticks=0, range_end_ticks=16000 * 30, tb=tb,
                          engine="haas", model="m", preset="haas", settings={}, audio={})
        audio_file = SimpleNamespace(**audio.__dict__, origin=Fraction(0))
        events = [_event(0, 1.0, "海に行こうよ"), _event(1, 1.1, "海へ行こう"), _event(1, 10.0, "待って"),
                  _event(2, 10.1, "まって"), _event(2, 20.0, "。")]
        n, flagged, *_ = transcribe._store_results(p, run, sid, 0, tb, audio, events, {}, Fraction(0), Fraction(30))
        lines = p.segments()
        assert [s.text_ja for s in lines] == ["海に行こうよ", "待って"] and n == 2
        assert [[f["code"] for f in s.flags] for s in lines] == [[], ["second_pass"]] and flagged == 1
        assert len(p.raw_segments(run, every_pass=True)) == 5 and len(p.raw_segments(run)) == 1  # everything heard is kept as evidence
        p.finish_run(run, "done")
    path = tmp_path / "p.koto"
    assert not second_listen.pending(path) and not consensus.advisable(path)[0]
    assert "a line covers" in diagnose.diagnose(path, 1.5).verdict
    d = diagnose.diagnose(path, 20.1)
    assert [x["pass"] for x in d.heard] == [3] and "on pass 3" in d.verdict
    assert "listened here three times" in diagnose.diagnose(path, 28).verdict

    monkeypatch.setattr(resegment, "_audio_for", lambda run: audio_file)
    r = resegment.resegment(path, vad_clip=False)
    with Project.open(path) as p:  # rebuilt from every pass, and still each stretch once
        assert [s.text_ja for s in p.segments()][:2] == ["海に行こうよ", "待って"] and r.replaced == 2


def test_no_speech_mark_only_where_it_means_something(tmp_path):
    audio = SimpleNamespace(sample_rate=16000, num_samples=16000 * 30, sample_to_seconds=lambda s: Fraction(s, 16000))
    with Project.create(tmp_path / "p.koto") as p:
        sid = p.add_source(tmp_path / "p.koto", "x", {})
        tb = TimeBase(1, 16000)
        run = p.start_run(source_id=sid, stream_index=0, range_start_ticks=0, range_end_ticks=16000 * 30, tb=tb,
                          engine="haas", model="m", preset="haas", settings={}, audio={})
        events = [_event(0, 1.0, "海に行こうよ"), _event(1, 10.0, "ピ"), _event(1, 15.0, "待って")]
        transcribe._store_results(p, run, sid, 0, tb, audio, events, {}, Fraction(0), Fraction(30),
                                  speech_spans=[(16000 * 25, 16000 * 26)], backend_engine="haas")
        assert [(s.text_ja, {f["code"] for f in s.flags}) for s in p.segments()] == [
            ("海に行こうよ", set()), ("待って", {"no_speech", "second_pass"})]


def test_the_pack_is_an_engine_of_its_own(monkeypatch, tmp_path):
    preset = presets.get("haas")
    assert preset.engine == "haas" and len(preset.settings["passes"]) == 3
    monkeypatch.setattr(speech_models, "pack_dir", lambda pack: tmp_path / pack)
    assert "haas" not in escalate.default_presets() and presets.default_preset() == "reazon"
    assert "haas:ja-v1.5" not in [m.id for m in engines.discover_models({"hf_cache": str(tmp_path)})]
    for name in speech_models.PACKS["haas-ja"]["assets"]:
        f = tmp_path / "haas-ja" / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.touch()
    assert escalate.default_presets()[0] == "haas" and presets.default_preset() == "haas"
    assert "haas:ja-v1.5" in [m.id for m in engines.discover_models({"hf_cache": str(tmp_path)})]
    py = tmp_path / "python"
    py.touch(mode=0o755)
    assert engines.engine("haas", {"workers": {"faster-whisper": {"python": str(py)}}}).available


def test_further_trained_weights_are_run_by_the_packs_code(monkeypatch, tmp_path, capsys):
    from kotowanko import paths
    from kotowanko.cli import main
    monkeypatch.setattr(speech_models, "pack_dir", lambda pack: tmp_path / pack)
    pack, own = tmp_path / "haas-ja", tmp_path / "trained"
    for name in speech_models.PACKS["haas-ja"]["assets"]:
        f = pack / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.touch()
    own.mkdir()
    assert main(["models", "haas-weights", str(own)]) != 0  # not a folder of weights: nothing is changed
    assert "missing" in capsys.readouterr().err and "haas_weights" not in paths.load_config()
    for name in speech_models.HAAS_WEIGHTS:
        (own / name).touch()
    assert main(["models", "haas-weights", str(own)]) == 0
    m = engines.find_model("haas:ja-v1.5")
    assert m.path == str(own) and m.files["runtime"] == str(pack) and "own weights" in m.name
    (own / "decoder.bin").unlink()  # gone since: the original, and it says so
    m = engines.find_model("haas:ja-v1.5")
    assert m.path == str(pack) and "decoder.bin missing" in m.name
    assert main(["models", "haas-weights", "--original"]) == 0
    assert engines.find_model("haas:ja-v1.5").name == "Haas-ja v1.5"


def test_doctor_can_check_haas(monkeypatch):
    from kotowanko import doctor
    asked = []
    monkeypatch.setattr(engines, "find_model", lambda *a: SimpleNamespace(id="haas:ja-v1.5", engine="haas", path="own",
                                                                          files={"runtime": "pack"}))
    monkeypatch.setattr(engines, "engine", lambda *a: SimpleNamespace(id="haas", available=True, python="", worker=""))
    monkeypatch.setattr(doctor, "run_worker", lambda py, script, req, *a, **k: asked.append(req) or {})
    assert doctor.inference_check("haas:ja-v1.5")["ok"]
    assert (asked[0]["model"], asked[0]["runtime"]) == ("own", "pack")


def test_finished_sentences_are_translated_by_themselves():
    from kotowanko.project.store import Segment, new_id
    from kotowanko.services.translate import _units

    def seg(i, text):
        return Segment(new_id(), "s", 0, i * 1000, i * 1000 + 900, 1, 1000, text, raw_segment_id="r", run_id="x",
                       formatting={"raw_span": [i, i + 1]})
    lines = [seg(0, "今日は特別だ。"), seg(1, "いっぱい"), seg(2, "食ってけよ!"), seg(3, "はい")]
    assert [[s.text_ja for s in u] for u in _units(lines)] == [["今日は特別だ。"], ["いっぱい", "食ってけよ!"], ["はい"]]


@needs_ffmpeg
def test_a_trial_run_is_not_the_recognition(tmp_path, monkeypatch):
    asked = []

    def worker(python, script, request, on_event, cancel, threads=None):
        asked.append(request)
        for ev in (_event(0, 0.1, "はい"), _event(1, 0.1, "はい")):
            on_event(dict(ev, event="segment"))
        return {}
    monkeypatch.setattr(transcribe, "run_worker", worker)
    monkeypatch.setattr(transcribe, "run_vad", lambda *a, **k: [[0, 160000]])
    monkeypatch.setattr(speech_models, "installed", lambda pack: False)
    monkeypatch.setattr(engines, "find_model", lambda *a: SimpleNamespace(id="haas:ja-v1.5", engine="haas", path="own", files={"runtime": "pack"}))
    monkeypatch.setattr(engines, "engine", lambda *a: SimpleNamespace(id="haas", available=True, python="", worker=""))
    path = tmp_path / "p.koto"
    media = make_offset_media(tmp_path, "mkv")
    first = transcribe.transcribe(transcribe.TranscribeRequest(media, path, preset="haas", hotwords="ノノ"))
    trial = transcribe.transcribe(transcribe.TranscribeRequest(media, path, preset="haas", candidate_only=True))
    assert [r["passes"] for r in asked] == [[25, 15, 8], [25]] and asked[0]["hotwords"] == ["ノノ"]
    assert (asked[0]["model"], asked[0]["runtime"]) == ("own", "pack")
    assert asked[0]["silence_cost"] == presets.get("haas").settings["silence_cost"] and asked[0]["silence_cost"][0] > 0
    with Project.open(path) as p:
        assert [r["id"] for r in p.runs()] == [first.run_id, trial.run_id]
        assert [r["id"] for r in second_listen._recognitions(p)] == [first.run_id]
        assert [s.text_ja for s in p.segments()] == ["はい"]
