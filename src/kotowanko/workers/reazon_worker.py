"""ReazonSpeech k2 (sherpa-onnx transducer) worker.

ReazonSpeech decodes utterances of at most ~30 s, so the parent passes speech
regions (from the VAD stage).  Regions longer than ``max_chunk_s`` are cut at
the quietest 100 ms window near the middle.
"""
import time

import _proto
from _proto import emit


def _split_long(audio, sr, start, end, max_len):
    import numpy as np
    if (end - start) <= max_len * sr:
        return [(start, end)]
    lo = start + int((end - start) * 0.3)
    hi = start + int((end - start) * 0.7)
    win = int(0.1 * sr)
    seg = audio[lo:hi]
    if len(seg) <= win:
        mid = (start + end) // 2
    else:
        energy = np.convolve(seg * seg, np.ones(win, dtype="float32"), mode="valid")
        mid = lo + int(np.argmin(energy)) + win // 2
    return _split_long(audio, sr, start, mid, max_len) + _split_long(audio, sr, mid, end, max_len)


def main(req):
    import numpy as np
    import sherpa_onnx
    from reazonspeech.k2.asr import audio_from_numpy, transcribe
    from reazonspeech.k2.asr.interface import TranscribeConfig
    from reazonspeech.k2.asr.transcribe import PAD_SECONDS

    audio, sr = _proto.read_wav_mono16k(req["audio"])
    total = len(audio) / sr
    m = req["model"]  # dict of file paths
    t_load = time.monotonic()
    emit("progress", fraction=0.0, stage="loading model")
    rec = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=m["encoder"], decoder=m["decoder"], joiner=m["joiner"], tokens=m["tokens"],
        num_threads=int(req.get("threads", 8)) or 8, sample_rate=16000, feature_dim=80,
        decoding_method=req.get("decoding_method", "modified_beam_search"),
        max_active_paths=int(req.get("max_active_paths", 8)), provider="cpu")
    load_s = time.monotonic() - t_load
    backend = {"engine": "reazonspeech-k2", "sherpa_onnx": sherpa_onnx.__version__,
               "device": "cpu", "provider": "cpu", "gpu": False}
    emit("info", backend=backend, load_s=round(load_s, 2), audio_s=round(total, 3))

    spans = req.get("spans") or [[0, len(audio)]]
    chunks = []
    for s, e in spans:
        chunks += _split_long(audio, sr, int(s), int(e), float(req.get("max_chunk_s", 20.0)))
    t0 = time.monotonic()
    n = 0
    for i, (s, e) in enumerate(chunks):
        piece = audio[s:e]
        if len(piece) < int(0.1 * sr):
            continue
        res = transcribe(rec, audio_from_numpy(np.ascontiguousarray(piece), sr), TranscribeConfig(verbose=False))
        text = res.text.strip()
        words = []
        for sw in res.subwords:
            # timestamps include the library's leading pad
            t = s / sr + max(0.0, sw.seconds - PAD_SECONDS)
            words.append({"start": t, "end": None, "text": sw.token, "prob": None})
        for a, b in zip(words, words[1:]):
            a["end"] = b["start"]
        if words:
            words[-1]["end"] = e / sr
        if text:
            emit("segment", start=s / sr, end=e / sr, text=text, words=words,
                 avg_logprob=None, no_speech_prob=None, compression_ratio=None, temperature=None)
            n += 1
        emit("progress", fraction=(i + 1) / len(chunks), stage="recognising")
    decode_s = time.monotonic() - t0
    emit("done", segments=n, backend=backend, load_s=round(load_s, 2), decode_s=round(decode_s, 2),
         rtf=round(decode_s / max(total, 1e-6), 4),
         model_version=f"reazonspeech-k2-v2 / sherpa-onnx {sherpa_onnx.__version__}", usage=_proto.usage())


if __name__ == "__main__":
    _proto.run(main)
