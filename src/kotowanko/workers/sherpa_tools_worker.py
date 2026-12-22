"""sherpa-onnx tools worker: speaker diarization, speech enhancement, vocal separation.

Runs in the ReazonSpeech environment (which has sherpa-onnx). Requests (JSON on stdin):
  {"mode": "diarize", "audio": wav16k, "segmentation": path, "embedding": path,
   "num_speakers": -1, "threshold": 0.5, "threads": 8}
  {"mode": "denoise", "audio": wav16k, "model": path, "kind": "gtcrn"|"dpdfnet", "out": wav}
  {"mode": "separate", "audio": wav (any rate, mono/stereo), "vocals": path, "accompaniment": path,
   "out_vocals": wav, "out_accompaniment": wav|null, "threads": 8}
  {"mode": "ten_vad", "audio": wav16k, "model": ten-vad.onnx, "threshold": 0.5, "min_silence_ms": 400,
   "min_speech_ms": 250, "speech_pad_ms": 200, "max_speech_s": 20} -> {"event": "vad", "spans": [[a, b], ...]}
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


SEPARATE_CHUNK_S = 120  # Spleeter in pieces: a whole 30-minute track at once took ~18 GB and was OOM-killed
SEPARATE_OVERLAP_S = 2  # pieces overlap and cross-fade, so no seam is audible to the recogniser


def separate_in_chunks(n, sr, read, process, write, chunk_s=SEPARATE_CHUNK_S, overlap_s=SEPARATE_OVERLAP_S):
    """Separate ``n`` frames piece by piece with bounded memory. ``read(start, count)`` → (channels, count)
    float32, ``process(data)`` → list of stems (channels, count), ``write(k, data)`` appends to stem ``k``.
    Each piece starts ``overlap`` frames early; the overlap is cross-faded linearly with the previous piece."""
    import numpy as np
    chunk, ov = max(1, int(chunk_s * sr)), int(overlap_s * sr)
    tails, pos = None, 0
    while pos < n:
        start = pos - (tails[0].shape[1] if tails else 0)
        end = min(n, pos + chunk)
        stems = [np.asarray(x, dtype=np.float32) for x in process(read(start, end - start))]
        stems = [x[:, :end - start] if x.shape[1] >= end - start
                 else np.pad(x, ((0, 0), (0, end - start - x.shape[1]))) for x in stems]
        lead = pos - start  # frames shared with the previous piece
        last = end >= n
        keep = 0 if last else min(ov, end - pos)
        for k, x in enumerate(stems):
            if lead and tails is not None:
                w = np.linspace(0.0, 1.0, lead, endpoint=False, dtype=np.float32)
                write(k, tails[k] * (1 - w) + x[:, :lead] * w)
            write(k, x[:, lead:x.shape[1] - keep])
        tails = [x[:, x.shape[1] - keep:] for x in stems] if keep else None
        pos = end  # the next piece starts ``keep`` frames early and fades over the kept tail
    return n


def separate(req):
    import wave

    import numpy as np
    import sherpa_onnx
    cfg = sherpa_onnx.OfflineSourceSeparationConfig(model=sherpa_onnx.OfflineSourceSeparationModelConfig(
        spleeter=sherpa_onnx.OfflineSourceSeparationSpleeterModelConfig(vocals=req["vocals"],
                                                                         accompaniment=req["accompaniment"]),
        num_threads=int(req.get("threads", 8)) or 8))
    sep = sherpa_onnx.OfflineSourceSeparation(cfg)
    t0 = time.monotonic()
    emit("progress", fraction=0.1, stage="separating vocals")
    src = wave.open(req["audio"], "rb")
    ch, sr, n = src.getnchannels(), src.getframerate(), src.getnframes()
    outs = [req["out_vocals"]] + ([req["out_accompaniment"]] if req.get("out_accompaniment") else [])
    writers = []
    for path in outs:
        w = wave.open(path, "wb")
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        writers.append(w)

    def read(start, count):
        src.setpos(start)
        data = np.frombuffer(src.readframes(count), dtype="<i2").astype(np.float32) / 32768.0
        data = data.reshape(-1, ch).T
        return np.vstack([data, data]) if data.shape[0] == 1 else data[:2]

    def process(data):
        out = sep.process(sample_rate=sr, samples=np.ascontiguousarray(data, dtype=np.float32))
        if out.sample_rate != sr:
            raise RuntimeError(f"separator changed the sample rate ({sr} -> {out.sample_rate})")
        return [np.stack([np.asarray(c, dtype=np.float32) for c in stem.data]) for stem in out.stems[:len(writers)]]

    done = [0]

    def write(k, data):
        if k < len(writers) and data.shape[1]:
            writers[k].writeframes((np.clip(data, -1.0, 1.0) * 32767.0).astype("<i2").T.copy().tobytes())
            if k == 0:
                done[0] += data.shape[1]
                emit("progress", fraction=0.1 + 0.9 * done[0] / max(n, 1), stage="separating vocals")

    try:
        separate_in_chunks(n, sr, read, process, write)
    finally:
        src.close()
        for w in writers:
            w.close()
    emit("done", out=req["out_vocals"], sample_rate=sr, decode_s=round(time.monotonic() - t0, 2),
         usage=_proto.usage())


def pad_and_merge(spans, pad, total):
    """Pad each [start, end) sample span and merge the ones that then touch (as Silero's speech_pad does)."""
    out = []
    for a, b in sorted(spans):
        a, b = max(0, a - pad), min(total, b + pad)
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def ten_vad(req):
    """TEN VAD (optional pack; its own license) through sherpa-onnx: speech spans in samples."""
    import sherpa_onnx
    audio, sr = _proto.read_wav_mono16k(req["audio"])
    cfg = sherpa_onnx.VadModelConfig()
    cfg.ten_vad.model = req["model"]
    cfg.ten_vad.threshold = float(req.get("threshold", 0.5))
    cfg.ten_vad.min_silence_duration = float(req.get("min_silence_ms", 400)) / 1000
    cfg.ten_vad.min_speech_duration = float(req.get("min_speech_ms", 250)) / 1000
    cfg.ten_vad.max_speech_duration = float(req.get("max_speech_s", 20))
    cfg.sample_rate = sr
    cfg.num_threads = 1
    window = cfg.ten_vad.window_size
    vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=float(req.get("max_speech_s", 20)) * 3)
    spans = []

    def drain():
        while not vad.empty():
            seg = vad.front
            spans.append([int(seg.start), int(seg.start) + len(seg.samples)])
            vad.pop()
    step = window * 400  # about 6 s at a time
    for i in range(0, len(audio), step):
        chunk = audio[i:i + step]
        for j in range(0, len(chunk), window):
            vad.accept_waveform(chunk[j:j + window])
        drain()
        emit("progress", fraction=min(1.0, (i + step) / max(1, len(audio))))
    vad.flush()
    drain()
    pad = int(float(req.get("speech_pad_ms", 200)) / 1000 * sr)
    emit("vad", sample_rate=sr, spans=pad_and_merge(spans, pad, len(audio)))
    emit("done", usage=_proto.usage(), model_version=f"ten-vad / sherpa-onnx {sherpa_onnx.__version__}")


def main(req):
    mode = req.get("mode")
    {"diarize": diarize, "denoise": denoise, "separate": separate, "ten_vad": ten_vad}[mode](req)


if __name__ == "__main__":
    _proto.run(main)
