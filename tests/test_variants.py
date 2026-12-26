import wave
from fractions import Fraction
from pathlib import Path
from unittest.mock import Mock

import pytest

from kotowanko.media.extract import ExtractedAudio
from kotowanko.services import diarize, speech_models, variants

from .conftest import needs_ffmpeg


def test_unknown_variant():
    with pytest.raises(ValueError, match="unknown audio variant"):
        variants.extract_variant(None, None, Fraction(0), None, "missing")


def test_voice_band(monkeypatch):
    extract = Mock()
    monkeypatch.setattr(variants, "extract_audio", extract)
    args = (object(), object(), Fraction(1, 3), Fraction(2))
    assert variants.extract_variant(*args, "voice-band", channel_mode="left") is extract.return_value
    extract.assert_called_once_with(*args, channel_mode="left", extra_filters=variants.VOICE_BAND,
                                    progress=None, cancel=None)


def test_available_requires_complete_pack():
    assert variants.available("voice-band")
    assert not any(variants.available(name) for name in variants.MODEL_PACK)
    directory = speech_models.pack_dir("enhancement")
    directory.mkdir(parents=True)
    for asset in speech_models.PACKS["enhancement"]["assets"].values():
        (directory / asset.name).touch()
    assert variants.available("denoise-gtcrn") and variants.available("denoise-dpdfnet")
    assert not variants.available("vocals")


@pytest.mark.parametrize("variant", ["denoise-gtcrn", "denoise-dpdfnet",
                                     pytest.param("vocals", marks=needs_ffmpeg)])
def test_worker_request_timeline_and_cache(tmp_path, monkeypatch, variant):
    origin = Fraction(7, 3)
    pack = "separation" if variant == "vocals" else "enhancement"
    models = {role: tmp_path / role for role in speech_models.PACKS[pack]["assets"]}
    paths = Mock(return_value=models)
    monkeypatch.setattr(speech_models, "model_paths", paths)
    monkeypatch.setattr(diarize, "tools_python", lambda: "fake")

    def extract(info, stream, start, end, sample_rate=16000, **kwargs):
        return ExtractedAudio(tmp_path / f"{sample_rate}.wav", sample_rate, origin, sample_rate,
                              1, "mix", f"base-{sample_rate}")

    def worker(python, script, request, cancel):
        rate = 44100 if variant == "vocals" else 16000
        output = Path(request["out_vocals" if variant == "vocals" else "out"])
        with wave.open(str(output), "wb") as wav:
            wav.setparams((1, 2, rate, 0, "NONE", ""))
            wav.writeframes(bytes(rate * 2))

    run = Mock(side_effect=worker)
    monkeypatch.setattr(variants, "extract_audio", extract)
    monkeypatch.setattr(variants, "run_worker", run)
    args = (object(), object(), origin, None, variant)
    result = variants.extract_variant(*args)
    paths.assert_called_once_with(pack)
    assert result.path.is_file() and result.cache_key != "base-16000"
    assert (result.origin, result.sample_rate, result.num_samples) == (origin, 16000, 16000)
    assert variants.extract_variant(*args) == result
    run.assert_called_once()
    python, script, request = run.call_args.args
    assert (python, script) == ("fake", str(diarize.WORKER))
    if variant == "vocals":
        assert request == {"mode": "separate", "audio": str(tmp_path / "44100.wav"),
                           "vocals": str(models["vocals"]), "accompaniment": str(models["accompaniment"]),
                           "out_vocals": str(result.path.with_suffix(".sep.wav")), "out_accompaniment": None}
        assert not Path(request["out_vocals"]).exists()
    else:
        kind = variant.removeprefix("denoise-")
        assert request == {"mode": "denoise", "audio": str(tmp_path / "16000.wav"), "kind": kind,
                           "model": str(models[kind]), "out": str(result.path.with_suffix(".tmp.wav"))}


def test_reazon_preset_separates_voices_when_the_pack_is_there(monkeypatch, tmp_path):
    """One-step subtitles: music removed before voice detection when possible, plain audio otherwise."""
    from kotowanko.asr import presets
    from kotowanko.services import speech_models as SM
    from kotowanko.services import transcribe as T
    from kotowanko.services import variants as V
    seen = {}

    class Stop(Exception):
        pass

    def fake_variant(info, stream, start, end, variant, **k):
        seen["variant"] = variant
        raise Stop

    def fake_plain(info, stream, start, end, **k):
        seen["variant"] = None
        raise Stop

    monkeypatch.setattr(V, "extract_variant", fake_variant)
    monkeypatch.setattr(T, "extract_audio", fake_plain)
    monkeypatch.setattr(T.engines, "find_model", lambda *a, **k: type("M", (), {"engine": "reazonspeech-k2", "id": "m"})())
    monkeypatch.setattr(T.engines, "engine", lambda *a, **k: type("E", (), {"available": True, "id": "x"})())
    stream = type("S", (), {"kind": "audio", "time_base": T.TimeBase(1, 1000), "index": 1})()
    info = type("I", (), {"default_audio": lambda self: stream, "stream": lambda self, i: stream})()
    monkeypatch.setattr(T, "probe", lambda p: info)
    assert presets.PRESETS["reazon"].settings["prefer_vocals"]
    for installed, asked, want in ((True, None, "vocals"), (False, None, None), (True, "plain", None)):
        monkeypatch.setattr(SM, "installed", lambda pack, installed=installed: installed)
        seen.clear()
        try:
            T.transcribe(T.TranscribeRequest(media=tmp_path / "x.mkv", preset="reazon", audio_variant=asked))
        except Stop:
            pass
        assert seen["variant"] == want, (installed, asked)


def test_separation_in_chunks_is_seamless(monkeypatch):
    # bounded memory: pieces of 1 s overlapping 0.25 s; an identity "separator" must give back the input exactly
    import runpy
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    import numpy as np
    monkeypatch.setitem(sys.modules, "_proto", SimpleNamespace(emit=lambda *a, **k: None, usage=lambda: {}))
    worker = Path(__file__).parents[1] / "src/kotowanko/workers/sherpa_tools_worker.py"
    chunks = runpy.run_path(str(worker))["separate_in_chunks"]
    sr, n = 100, 1037
    x = np.random.default_rng(1).standard_normal((2, n)).astype(np.float32)
    out, sizes = [[], []], []

    def process(d):
        sizes.append(d.shape[1])
        return [d, -d]

    chunks(n, sr, lambda a, c: x[:, a:a + c], process, lambda k, d: out[k].append(d), chunk_s=1, overlap_s=0.25)
    vocals, rest = (np.concatenate(o, axis=1) for o in out)
    assert vocals.shape == (2, n) and np.allclose(vocals, x, atol=1e-6) and np.allclose(rest, -x, atol=1e-6)
    assert max(sizes) <= 125 and len(sizes) == 11  # never the whole track at once


def test_ten_vad_spans_are_padded_and_merged(monkeypatch, tmp_path):
    import runpy
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    from kotowanko.services import speech_models, transcribe
    monkeypatch.setitem(sys.modules, "_proto", SimpleNamespace(emit=lambda *a, **k: None, usage=lambda: {}))
    worker = Path(__file__).parents[1] / "src/kotowanko/workers/sherpa_tools_worker.py"
    merge = runpy.run_path(str(worker))["pad_and_merge"]
    assert merge([[500, 900], [100, 300], [1000, 1200]], 50, 1220) == [[50, 350], [450, 1220]]
    # run_vad hands a "ten" request to the tools worker, with Silero's parameter names translated, and caches it
    requests = []

    def fake(python, script, request, emit, cancel, **kw):
        requests.append(request)
        emit({"event": "vad", "spans": [[0, 16000]]})
    monkeypatch.setattr(transcribe, "run_worker", fake)
    monkeypatch.setattr("kotowanko.services.diarize.tools_python", lambda: "py")
    monkeypatch.setattr(speech_models, "model_paths", lambda pack: {"model": tmp_path / f"{pack}.onnx"})
    audio = SimpleNamespace(path=tmp_path / "a.wav")
    params = {"detector": "ten", "threshold": 0.6, "min_silence_duration_ms": 300}
    assert transcribe.run_vad(audio, params) == [[0, 16000]]
    assert transcribe.run_vad(audio, params) == [[0, 16000]] and len(requests) == 1  # cached
    assert requests[0]["mode"] == "ten_vad" and requests[0]["threshold"] == 0.6 and requests[0]["min_silence_ms"] == 300
    assert requests[0]["model"].endswith("ten-vad.onnx")


def _roformer():
    import importlib.util
    from kotowanko.services import variants as V
    spec = importlib.util.spec_from_file_location("roformer_worker", V.ROFORMER_WORKER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Ort:
    """An onnxruntime whose graphics card fails when told to."""

    def __init__(self, providers, fails_at="never"):
        self.providers, self.fails_at, self.opened = providers, fails_at, []

    def get_available_providers(self):
        return self.providers

    class SessionOptions:
        intra_op_num_threads = 0

    def InferenceSession(self, model, opts, providers):  # noqa: N802 - onnxruntime's name
        gpu = not isinstance(providers[0], str)
        if gpu and self.fails_at == "open":
            raise RuntimeError("no adapter")
        self.opened.append("gpu" if gpu else "cpu")
        outer = self

        class Session:
            def get_inputs(self):
                return [type("I", (), {"name": "in"})]
            get_outputs = get_inputs

            def run(self, _out, _feed):
                if gpu and outer.fails_at == "run":
                    raise RuntimeError("out of memory")
                return [["gpu" if gpu else "cpu"]]
        return Session()


def test_separation_uses_the_gpu_and_falls_back_to_the_cpu():
    make = _roformer().Separator
    both = ["WebGpuExecutionProvider", "CPUExecutionProvider"]
    s = make(_Ort(both), "m", 4)
    assert (s.device, s.run(None)) == ("gpu", "gpu")
    s = make(_Ort(both, "open"), "m", 4)
    assert (s.device, s.run(None)) == ("cpu", "cpu")
    s = make(_Ort(both, "run"), "m", 4)
    assert s.device == "gpu" and s.run(None) == "cpu" and s.device == "cpu"
    assert make(_Ort(["CPUExecutionProvider"]), "m", 4).device == "cpu"


def test_english_songs_prefer_the_better_separator(monkeypatch):
    from kotowanko import paths
    from kotowanko.asr import presets
    from kotowanko.services import speech_models
    from kotowanko.services import variants as V
    want = presets.get("lyrics-en").settings["separator"]
    assert V.separator(want) == "spleeter"  # its pack is not installed
    monkeypatch.setattr(speech_models, "installed", lambda pack: True)
    assert V.separator(want) == "roformer" and V.separator() == "spleeter"
    monkeypatch.setattr(paths, "load_config", lambda: {"lyrics": {"separator": "spleeter"}})
    assert V.separator(want) == "spleeter"  # the user's choice wins


@needs_ffmpeg
def test_backing_track_is_the_song_minus_the_voices(tmp_path, monkeypatch):
    """Subtracted sample by sample, both channels; the slow separation runs once for the backing track and the
    recognition."""
    import subprocess

    import numpy as np

    from kotowanko.media.probe import probe
    from kotowanko.services import karaoke_timing

    song = tmp_path / "song.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=f=300:d=2:r=44100", "-f", "lavfi", "-i",
                    "sine=f=500:d=2:r=44100", "-filter_complex", "[0][1]amerge", "-y", str(song)], check=True)
    monkeypatch.setattr(speech_models, "installed", lambda pack: True)
    monkeypatch.setattr(speech_models, "model_paths", lambda pack: {"model": tmp_path / "m.onnx"})
    monkeypatch.setattr(karaoke_timing, "gpu_python", lambda: Path("fake"))

    def pcm(path):
        with wave.open(str(path), "rb") as w:
            assert (w.getnchannels(), w.getframerate()) == (2, 44100)
            return np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, 2).astype(int)
    runs = []

    def worker(python, script, request, on_event=None, cancel=None):  # the "voice": the left channel at half volume
        runs.append(script)
        voice = pcm(request["audio"]) // 2
        voice[:, 1] = 0
        with wave.open(request["out"], "wb") as w:
            w.setparams((2, 2, 44100, 0, "NONE", ""))
            w.writeframes(voice.astype("<i2").tobytes())
    monkeypatch.setattr(variants, "run_worker", worker)
    info = probe(song)
    left = pcm(variants.backing_track(info, info.default_audio(), tmp_path / "backing.wav"))
    whole = pcm(song)
    assert len(left) == len(whole)
    assert np.abs(left[:, 1] - whole[:, 1]).max() <= 2 and np.abs(left[:, 0] - whole[:, 0] / 2).max() <= 2
    variants.extract_variant(info, info.default_audio(), Fraction(0), None, "vocals", separator_kind="roformer")
    assert len(runs) == 1
    monkeypatch.setattr(speech_models, "installed", lambda pack: False)
    with pytest.raises(RuntimeError, match="separation pack"):
        variants.backing_track(info, info.default_audio(), tmp_path / "b.wav")
