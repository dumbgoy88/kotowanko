"""Haas-ja worker (Parakeet-style transducer, ONNX Runtime on the CPU). Runs in the faster-whisper environment, which
has onnxruntime and NumPy. The model pack brings Haas's own runtime (``ondevice``) beside the weights.

Request: audio, model (pack folder), spans [[start, end] samples] (default: all of it), passes [seconds, …], hotwords,
threads. Each pass hears the spans again in pieces of at most that length, divided where it is quietest: other cuts
let it hear other words. Emits one ``segment`` per piece with its ``pass`` and ``words``: each bit of text and when it
is spoken (the decoder's frames, 80 ms)."""
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # the decoder's many tiny products only slow down on more
os.environ.setdefault("OMP_NUM_THREADS", "1")

import _proto  # noqa: E402
from _proto import emit  # noqa: E402

MAX_CHUNK = 28.0
# the decoder writes a word this long after it began: against captions, lines started 0.42 s late (median; 0.27-0.65)
LATENCY = 0.40
CHAR = 0.24  # seconds a character may last; the rest of the time to the next one is a pause


def decode(session, projected):
    """Greedy transducer decoding that also keeps the frame of each label. ``session``: a fresh Haas decoder session
    (its joint and prediction steps); the rules are those of its own ``greedy_chunk``."""
    labels, at = [], []
    frames, t, last, repeats = projected.shape[0], 0, -1, 0
    while t < frames:
        here = t
        token, duration = session._joint(projected[t])
        t += duration
        if token == session.blank_id:
            continue
        labels.append(token)
        at.append(here)
        repeats = repeats + 1 if last == here else 1
        last = here
        if session.max_symbols is not None and repeats >= session.max_symbols and last == t:
            t += 1
        session._emit(token, min(t, frames - 1))
    return labels, at


def pieces(tokenizer, labels, at):
    """(text, frame) of each label: characters written over several labels appear with the last of them."""
    out, done = [], ""
    for i, frame in enumerate(at):
        text = tokenizer.text(labels[:i + 1])
        if text.startswith(done):
            if len(text) > len(done) and "\ufffd" not in text[len(done):]:
                out.append((text[len(done):], frame))
                done = text
    return done, out


def _merge(plain, hinted, chosen):
    """Timed pieces for ``chosen``, a mix of the two decodes: each stretch from the decode that has it."""
    import difflib
    out = []
    for source in (hinted, plain):
        text = "".join(x for x, _ in source)
        frames = [f for x, f in source for _ in x]
        for m in difflib.SequenceMatcher(None, chosen, text, autojunk=False).get_matching_blocks():
            for i in range(m.size):
                if all(a != m.a + i for a, _ in out):
                    out.append((m.a + i, frames[m.b + i]))
    out.sort()
    last, timed = 0, []
    where = dict(out)
    for i, c in enumerate(chosen):
        last = max(last, where.get(i, last))
        timed.append((c, last))
    return chosen, timed


def main(req: dict) -> None:
    sys.path.insert(0, req["model"])
    from ondevice.onnx.boosting import Vocabulary, choose, has_speech
    from ondevice.onnx.run import OnnxTranscriber

    audio, sr = _proto.read_wav_mono16k(req["audio"])
    total = len(audio) / sr
    t0 = time.monotonic()
    emit("progress", fraction=0.0, stage="loading model")
    asr = OnnxTranscriber(req["model"], provider="cpu", threads=int(req.get("threads") or 8))
    mode = asr._mode_index("verbatim")
    words = [w for w in req.get("hotwords") or [] if w]
    vocabulary = Vocabulary(words) if words else None
    boost = asr._boosting_tree(vocabulary) if words else None
    load_s = time.monotonic() - t0
    backend = {"engine": "haas", "device": "cpu", "provider": "cpu", "gpu": False, "hotwords": len(words)}
    emit("info", backend=backend, load_s=round(load_s, 2), audio_s=round(total, 3))

    spans = req.get("spans") or [[0, len(audio)]]
    from reazon_worker import _split_long
    chunks = [(a, b, k, n) for n, longest in enumerate(req.get("passes") or [MAX_CHUNK]) for k, (s, e) in enumerate(spans)
              for a, b in _split_long(audio, sr, int(s), int(e), float(min(longest, MAX_CHUNK)))]
    t0, n = time.monotonic(), 0
    for i, (s, e, k, which) in enumerate(chunks):
        piece = audio[s:e]
        if len(piece) >= int(0.1 * sr):
            # no silence added around the piece: the model normalises each piece by its own level, and padding made
            # it mishear more (16.7 → 20.4% of the sounds on one episode)
            mel = asr.frontend(piece)
            projected, _ = asr._run_encoder(mel, None)
            labels, at = decode(asr._make_decoder_session(mode, None), projected)
            text, timed = pieces(asr.tokenizer, labels, at)
            plain = None
            if boost is not None:
                blabels, bat = decode(asr._make_decoder_session(mode, boost), projected)
                btext, btimed = pieces(asr.tokenizer, blabels, bat)
                # Haas's own guard: the boosted decode only where it changed whole words of the vocabulary
                unhinted = (text, timed)
                chosen = choose(text, btext, vocabulary, has_speech(piece, sr))
                if chosen == btext:
                    text, timed = btext, btimed
                elif chosen != text:  # only some of its changes: which times belong to them is lost, so keep ours
                    text, timed = _merge(timed, btimed, chosen)
                if text != unhinted[0]:
                    plain = unhinted
            text = text.strip()
            if text or plain:
                step = asr.config["subsampling"] * asr.config["mel"]["hop"] / sr

                def times(pairs):
                    ws = [{"start": max(s / sr, t - LATENCY), "end": min(e / sr, t + CHAR * max(1, len(x))), "text": x,
                           "prob": None} for x, t in ((x, min(e / sr, s / sr + f * step)) for x, f in pairs)]
                    for a, b in zip(ws, ws[1:]):
                        a["end"] = max(a["start"], min(a["end"], b["start"]))
                    return ws
                more = {"pass": which}
                if plain:  # what it heard without the hints, so that the caller can compare the sounds
                    more["plain"] = {"text": plain[0], "words": times(plain[1])}
                emit("segment", start=s / sr, end=e / sr, text=text, words=times(timed), span=k, **more, avg_logprob=None,
                     no_speech_prob=None, compression_ratio=None, temperature=None)
                n += 1
        emit("progress", fraction=(i + 1) / len(chunks), stage="recognising")
    decode_s = time.monotonic() - t0
    emit("done", segments=n, backend=backend, load_s=round(load_s, 2), decode_s=round(decode_s, 2),
         rtf=round(decode_s / max(total, 1e-6), 4), model_version=asr.config.get("model", "Haas-ja"),
         usage=_proto.usage())


if __name__ == "__main__":
    _proto.run(main)
