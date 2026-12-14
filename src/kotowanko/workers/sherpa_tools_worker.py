"""sherpa-onnx tools worker: speaker diarization, speech enhancement, vocal separation.

Runs in the ReazonSpeech environment (which has sherpa-onnx). Requests (JSON on stdin):
  {"mode": "diarize", "audio": wav16k, "segmentation": path, "embedding": path,
   "num_speakers": -1, "threshold": 0.5, "threads": 8}
  {"mode": "denoise", "audio": wav16k, "model": path, "kind": "gtcrn"|"dpdfnet", "out": wav}
  {"mode": "separate", "audio": wav (any rate, mono/stereo), "vocals": path, "accompaniment": path,
   "out_vocals": wav, "out_accompaniment": wav|null, "threads": 8}
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _proto  # noqa: E402
from _proto import emit  # noqa: E402


def _write_wav(path, samples, sr):
    import wave

    import numpy as np
    data = np.asarray(samples, dtype=np.float32)
    if data.ndim == 1:
        data = data[None, :]
    pcm = (np.clip(data, -1.0, 1.0) * 32767.0).astype("<i2").T.copy()
    with wave.open(path, "wb") as w:
        w.setnchannels(data.shape[0])
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(pcm.tobytes())


def _read_wav(path):
    import wave

    import numpy as np
    with wave.open(path, "rb") as w:
        ch, sr, n = w.getnchannels(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return data.reshape(-1, ch).T, sr  # (channels, samples)


def diarize(req):
    import sherpa_onnx
    audio, sr = _proto.read_wav_mono16k(req["audio"])
    threads = int(req.get("threads", 8)) or 8
    cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=req["segmentation"]),
            num_threads=threads),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=req["embedding"], num_threads=threads),
        clustering=sherpa_onnx.FastClusteringConfig(num_clusters=int(req.get("num_speakers", -1)),
                                                    threshold=float(req.get("threshold", 0.5))),
        min_duration_on=0.3, min_duration_off=0.5)
    if not cfg.validate():
        raise SystemExit("invalid diarization config")
    sd = sherpa_onnx.OfflineSpeakerDiarization(cfg)
    if sd.sample_rate != sr:
        raise SystemExit(f"diarization expects {sd.sample_rate} Hz audio")
    t0 = time.monotonic()

    def cb(done, total):
        emit("progress", fraction=done / max(1, total), stage="who speaks when")
        return 0
    result = sd.process(audio, callback=cb).sort_by_start_time()
    segs = [[round(r.start, 3), round(r.end, 3), int(r.speaker)] for r in result]
    emit("done", segments=segs, speakers=len({s[2] for s in segs}), decode_s=round(time.monotonic() - t0, 2),
         usage=_proto.usage())


def denoise(req):
    import numpy as np
    import sherpa_onnx
    audio, sr = _proto.read_wav_mono16k(req["audio"])
    kind = req.get("kind", "gtcrn")
    if kind == "dpdfnet":
        mc = sherpa_onnx.OfflineSpeechDenoiserModelConfig(
            dpdfnet=sherpa_onnx.OfflineSpeechDenoiserDpdfNetModelConfig(model=req["model"]),
            num_threads=int(req.get("threads", 4)) or 4)
    else:
        mc = sherpa_onnx.OfflineSpeechDenoiserModelConfig(
            gtcrn=sherpa_onnx.OfflineSpeechDenoiserGtcrnModelConfig(model=req["model"]),
            num_threads=int(req.get("threads", 4)) or 4)
    den = sherpa_onnx.OfflineSpeechDenoiser(sherpa_onnx.OfflineSpeechDenoiserConfig(model=mc))
    t0 = time.monotonic()
    out = den.run(np.ascontiguousarray(audio, dtype=np.float32), sr)
    samples, out_sr = np.asarray(out.samples, dtype=np.float32), out.sample_rate
    if out_sr != 16000:  # keep the 16 kHz contract of the recognisers
        idx = np.arange(0, len(samples), out_sr / 16000.0)
        samples, out_sr = np.interp(idx, np.arange(len(samples)), samples).astype(np.float32), 16000
    _write_wav(req["out"], samples, out_sr)
    emit("done", out=req["out"], decode_s=round(time.monotonic() - t0, 2), usage=_proto.usage())


def separate(req):
    import numpy as np
    import sherpa_onnx
    data, sr = _read_wav(req["audio"])
    if data.shape[0] == 1:
        data = np.vstack([data, data])
    cfg = sherpa_onnx.OfflineSourceSeparationConfig(model=sherpa_onnx.OfflineSourceSeparationModelConfig(
        spleeter=sherpa_onnx.OfflineSourceSeparationSpleeterModelConfig(vocals=req["vocals"],
                                                                         accompaniment=req["accompaniment"]),
        num_threads=int(req.get("threads", 8)) or 8))
    sep = sherpa_onnx.OfflineSourceSeparation(cfg)
    t0 = time.monotonic()
    emit("progress", fraction=0.1, stage="separating vocals")
    out = sep.process(sample_rate=sr, samples=np.ascontiguousarray(data[:2], dtype=np.float32))
    stems = out.stems
    vocals = np.stack([np.asarray(c, dtype=np.float32) for c in stems[0].data])
    _write_wav(req["out_vocals"], vocals, out.sample_rate)
    if req.get("out_accompaniment") and len(stems) > 1:
        acc = np.stack([np.asarray(c, dtype=np.float32) for c in stems[1].data])
        _write_wav(req["out_accompaniment"], acc, out.sample_rate)
    emit("done", out=req["out_vocals"], sample_rate=out.sample_rate, decode_s=round(time.monotonic() - t0, 2),
         usage=_proto.usage())


def main(req):
    mode = req.get("mode")
    {"diarize": diarize, "denoise": denoise, "separate": separate}[mode](req)


if __name__ == "__main__":
    _proto.run(main)
