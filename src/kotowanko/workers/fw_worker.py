"""faster-whisper (CTranslate2) worker.  Modes: transcribe, vad, probe."""
import time

import _proto
from _proto import emit


def _backend(model):
    import ctranslate2
    return {
        "engine": "faster-whisper",
        "ctranslate2": ctranslate2.__version__,
        "device": model.model.device,
        "compute_type": model.model.compute_type,
        "cuda_devices": ctranslate2.get_cuda_device_count(),
        "gpu": False if model.model.device == "cpu" else True,
    }


def main(req):
    mode = req.get("mode", "transcribe")
    import faster_whisper
    from faster_whisper import vad as fwvad

    if mode == "probe":
        import ctranslate2
        emit("done", faster_whisper=faster_whisper.__version__, ctranslate2=ctranslate2.__version__,
             cpu_compute_types=sorted(ctranslate2.get_supported_compute_types("cpu")),
             cuda_devices=ctranslate2.get_cuda_device_count(), usage=_proto.usage())
        return

    audio, sr = _proto.read_wav_mono16k(req["audio"])
    total = len(audio) / sr

    if mode == "vad":
        opts = fwvad.VadOptions(**req.get("vad_parameters", {}))
        spans = fwvad.get_speech_timestamps(audio, opts)
        emit("vad", sample_rate=sr, spans=[[s["start"], s["end"]] for s in spans])
        emit("done", usage=_proto.usage(), model_version=f"silero-vad (faster-whisper {faster_whisper.__version__})")
        return

    from faster_whisper import WhisperModel
    t_load = time.monotonic()
    emit("progress", fraction=0.0, stage="loading model")
    model = WhisperModel(req["model"], device=req.get("device", "cpu"),
                         compute_type=req.get("compute_type", "int8"),
                         cpu_threads=int(req.get("threads", 0)), num_workers=1)
    load_s = time.monotonic() - t_load
    emit("info", backend=_backend(model), load_s=round(load_s, 2), audio_s=round(total, 3))

    kw = dict(
        language=req.get("language", "ja") or None, task="transcribe",
        beam_size=int(req.get("beam_size", 5)), best_of=int(req.get("best_of", 5)),
        patience=float(req.get("patience", 1.0)),
        temperature=req.get("temperature", [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]),
        compression_ratio_threshold=req.get("compression_ratio_threshold", 2.4),
        log_prob_threshold=req.get("log_prob_threshold", -1.0),
        no_speech_threshold=req.get("no_speech_threshold", 0.6),
        condition_on_previous_text=bool(req.get("condition_on_previous_text", False)),
        initial_prompt=req.get("initial_prompt") or None,
        hotwords=req.get("hotwords") or None,
        word_timestamps=bool(req.get("word_timestamps", True)),
        vad_filter=bool(req.get("vad", True)),
        vad_parameters=req.get("vad_parameters") or None,
        hallucination_silence_threshold=req.get("hallucination_silence_threshold"),
        repetition_penalty=float(req.get("repetition_penalty", 1.0)),
        no_repeat_ngram_size=int(req.get("no_repeat_ngram_size", 0)),
        append_punctuations="\"'.。,，!！?？:：”)]}、」』",
        prepend_punctuations="\"'“¿([{-「『",
    )
    if req.get("clip_timestamps"):
        kw["clip_timestamps"] = req["clip_timestamps"]
    if req.get("multilingual"):
        kw["multilingual"] = True  # detect the language per segment: English stays English
    t0 = time.monotonic()
    segments, info = model.transcribe(audio, **kw)
    emit("info", language=info.language, language_probability=round(info.language_probability, 4),
         duration=info.duration, duration_after_vad=info.duration_after_vad)
    n = 0
    for seg in segments:
        words = []
        for w in seg.words or []:
            words.append({"start": w.start, "end": w.end, "text": w.word, "prob": round(w.probability, 4)})
        emit("segment", start=seg.start, end=seg.end, text=seg.text,
             words=words, avg_logprob=seg.avg_logprob, no_speech_prob=seg.no_speech_prob,
             compression_ratio=seg.compression_ratio, temperature=seg.temperature,
             tokens=len(seg.tokens))
        n += 1
        emit("progress", fraction=min(1.0, seg.end / max(total, 1e-6)), stage="recognising")
    decode_s = time.monotonic() - t0
    emit("done", segments=n, backend=_backend(model), load_s=round(load_s, 2),
         decode_s=round(decode_s, 2), rtf=round(decode_s / max(total, 1e-6), 4),
         model_version=f"faster-whisper {faster_whisper.__version__}", usage=_proto.usage())


if __name__ == "__main__":
    _proto.run(main)
