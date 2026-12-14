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
