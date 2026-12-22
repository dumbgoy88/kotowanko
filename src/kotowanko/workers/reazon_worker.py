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


def names_only(plain: str, biased: str, hotwords: list, slack: int = 3) -> bool:
    """True when every difference between a decode with hotwords and one without lies on a hotword (the name
    and a few characters around it, such as くん → 君). Biasing towards names once deleted a real sentence
    elsewhere in a line (教科書開いていいぞ → いいぞ on every biased run): such a decode is not used."""
    import difflib
    if plain == biased:
        return True
    found = []
    for w in hotwords:
        p = biased.find(w)
        while p >= 0:
            found.append((p, p + len(w), len(w)))
            p = biased.find(w, p + 1)
    if not found:
        return False
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, plain, biased, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        on_name = any(j1 < b and j2 > a and i2 - i1 <= n + slack and j2 - j1 <= n + slack for a, b, n in found)
        beside = any((j1 == b or j2 == a) and max(i2 - i1, j2 - j1) <= 2 for a, b, n in found)  # くん → 君
        if not (on_name or beside):
            return False
    return True


def main(req):
    import numpy as np
    import sherpa_onnx
    from reazonspeech.k2.asr import audio_from_numpy
    from reazonspeech.k2.asr.audio import norm_audio, pad_audio
    from reazonspeech.k2.asr.transcribe import PAD_SECONDS

    audio, sr = _proto.read_wav_mono16k(req["audio"])
    total = len(audio) / sr
    m = req["model"]  # dict of file paths
    t_load = time.monotonic()
    emit("progress", fraction=0.0, stage="loading model")
    method = req.get("decoding_method", "modified_beam_search")
    # contextual biasing (series names); needs beam search and the model's character vocabulary
    hotwords = [w for w in req.get("hotwords") or [] if w] if method == "modified_beam_search" else []
    extra = {"modeling_unit": "cjkchar", "hotwords_score": float(req.get("hotwords_score", 1.5))} if hotwords else {}
    rec = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=m["encoder"], decoder=m["decoder"], joiner=m["joiner"], tokens=m["tokens"],
        num_threads=int(req.get("threads", 8)) or 8, sample_rate=16000, feature_dim=80,
        decoding_method=method, max_active_paths=int(req.get("max_active_paths", 8)), provider="cpu", **extra)

    guard = bool(hotwords) and req.get("hotword_guard", True)
    rejected = 0

    def decode_one(audio_in, words):
        stream = rec.create_stream("/".join(words)) if words else rec.create_stream()
        stream.accept_waveform(audio_in.samplerate, audio_in.waveform)
        rec.decode_stream(stream)
        return stream.result.text, list(zip(stream.result.tokens, stream.result.timestamps))

    def decode(piece):
        # same as reazonspeech.k2.asr.transcribe(), plus per-stream hotwords; with hotwords, also without them,
        # and the biased decode is used only where it changed nothing but names
        nonlocal rejected
        audio_in = pad_audio(norm_audio(audio_from_numpy(piece, sr)), PAD_SECONDS)
        biased = decode_one(audio_in, hotwords)
        if not guard:
            return biased
        plain = decode_one(audio_in, [])
        if names_only(plain[0].strip(), biased[0].strip(), hotwords):
            return biased
        rejected += 1
        return plain
    load_s = time.monotonic() - t_load
    backend = {"engine": "reazonspeech-k2", "sherpa_onnx": sherpa_onnx.__version__,
               "device": "cpu", "provider": "cpu", "gpu": False, "hotwords": len(hotwords)}
    emit("info", backend=backend, load_s=round(load_s, 2), audio_s=round(total, 3))

    spans = req.get("spans") or [[0, len(audio)]]
    chunks = []  # (start, end, index of the requested span): callers assign text by span, not by time
    for k, (s, e) in enumerate(spans):
        chunks += [(a, b, k) for a, b in _split_long(audio, sr, int(s), int(e), float(req.get("max_chunk_s", 20.0)))]
    t0 = time.monotonic()
    n = 0
    for i, (s, e, k) in enumerate(chunks):
        piece = audio[s:e]
        if len(piece) < int(0.1 * sr):
            continue
        text, subwords = decode(np.ascontiguousarray(piece))
        text = text.strip()
        words = []
        for token, seconds in subwords:
            # timestamps include the library's leading pad
            t = s / sr + max(0.0, seconds - PAD_SECONDS)
            words.append({"start": t, "end": None, "text": token, "prob": None})
        for a, b in zip(words, words[1:]):
            a["end"] = b["start"]
        if words:
            words[-1]["end"] = e / sr
        if text:
            emit("segment", start=s / sr, end=e / sr, text=text, words=words, span=k,
                 avg_logprob=None, no_speech_prob=None, compression_ratio=None, temperature=None)
            n += 1
        emit("progress", fraction=(i + 1) / len(chunks), stage="recognising")
    decode_s = time.monotonic() - t0
    backend["hotword_guard_rejected"] = rejected
    emit("done", segments=n, backend=backend, load_s=round(load_s, 2), decode_s=round(decode_s, 2),
         rtf=round(decode_s / max(total, 1e-6), 4),
         model_version=f"reazonspeech-k2-v2 / sherpa-onnx {sherpa_onnx.__version__}", usage=_proto.usage())


if __name__ == "__main__":
    _proto.run(main)
