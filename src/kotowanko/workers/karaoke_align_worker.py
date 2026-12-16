"""Syllable timing for sung Japanese: CTC forced alignment with a karaoke-tuned wav2vec2 model
(NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn, the model behind Japan7's yohane; CC BY-NC-SA 4.0).

Runs in its own environment (CPU PyTorch + transformers, made by the "karaoke-timing" pack).

Request: {"audio": 16 kHz mono 16-bit WAV (separated vocals), "model": model directory,
          "lines": [{"start": s, "end": e, "units": ["yu", "me", "no", ...]}, ...], "threads": n,
          "pad": seconds of slack around each line, "chunk"/"overlap": seconds of audio the model hears at once}
Every line is aligned on its own, inside [start - pad, end + pad], so a misheard line cannot pull the
others out of place. Done event: "lines": [{"times": [start of each unit or null], "end": s, "score": mean
log-probability of the aligned letters} or null when the line could not be aligned].
"""
def ctc_align(logp, tokens, blank):
    """Viterbi CTC forced alignment (numpy). logp: [frames, vocab] log-probabilities; tokens: label ids.
    Returns (first frame, last frame) of each token, or None when the tokens don't fit in the frames."""
    import numpy as np
    T, L = logp.shape[0], len(tokens)
    if L == 0:
        return []
    need = L + sum(1 for a, b in zip(tokens, tokens[1:]) if a == b)
    if T < need:
        return None
    S = 2 * L + 1
    labels = np.full(S, blank, dtype=np.int64)
    labels[1::2] = tokens
    skip = np.zeros(S, dtype=bool)  # s may come from s-2 (a letter, different from the letter before it)
    skip[3::2] = np.asarray(tokens[1:]) != np.asarray(tokens[:-1])
    neg = -1e30
    score = np.full(S, neg)
    score[0] = logp[0, blank]
    score[1] = logp[0, tokens[0]]
    back = np.zeros((T, S), dtype=np.int8)  # 0 stay, 1 from s-1, 2 from s-2
    for t in range(1, T):
        stay = score
        one = np.concatenate([[neg], score[:-1]])
        two = np.where(skip, np.concatenate([[neg, neg], score[:-2]]), neg)
        best = np.maximum(stay, np.maximum(one, two))
        back[t] = np.where(best == stay, 0, np.where(best == one, 1, 2))
        score = best + logp[t, labels]
    s = S - 1 if S == 1 or score[S - 1] >= score[S - 2] else S - 2
    if score[s] <= neg / 2:
        return None
    path = np.empty(T, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= int(back[t, s])
    spans = [None] * L
    for t, st in enumerate(path):
        if st % 2:
            j = st // 2
            spans[j] = (t, t) if spans[j] is None else (spans[j][0], t)
    return spans


def main(req):
    from _proto import emit, read_wav_mono16k, usage
    import numpy as np
    import torch
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
    if req.get("threads"):
        torch.set_num_threads(int(req["threads"]))
    audio, sr = read_wav_mono16k(req["audio"])
    if sr != 16000:
        raise ValueError("expected 16 kHz audio")
    processor = Wav2Vec2Processor.from_pretrained(req["model"])
    model = Wav2Vec2ForCTC.from_pretrained(req["model"]).eval()
    blank = model.config.pad_token_id
    vocab = processor.tokenizer.get_vocab()
    pad = float(req.get("pad", 0.6))
    chunk, overlap = float(req.get("chunk", 30.0)), float(req.get("overlap", 5.0))

    def emissions(wav):
        inputs = processor(audio=wav, sampling_rate=sr, return_tensors="pt")
        with torch.inference_mode():
            logits = model(**inputs).logits[0]
        return torch.log_softmax(logits.float(), dim=-1).numpy().astype(np.float64)

    # the model hears long stretches (30 s, overlapping by 5 s; the middle of each overlap is kept): measured on
    # a song, syllables were placed better than when it heard each line with only a little audio around it
    lines = req["lines"]
    total = len(audio) / sr
    step = 0.02  # seconds per frame (wav2vec2: 320 samples at 16 kHz)
    n_frames = int(total / step) + 1
    logp = None
    pos, starts = 0.0, []
    while True:
        starts.append(pos)
        if pos + chunk >= total:
            break
        pos += chunk - overlap
    for k, a in enumerate(starts):
        emit("progress", fraction=0.8 * k / len(starts), stage="listening for each syllable")
        b = min(total, a + chunk)
        part = emissions(audio[int(a * sr):int(b * sr)])
        if logp is None:
            logp = np.zeros((n_frames, part.shape[1]))
        f0 = int(round(a / step))
        keep_from = 0 if k == 0 else int(round(overlap / 2 / step))
        keep_to = part.shape[0] if b >= total else part.shape[0] - int(round(overlap / 2 / step))
        lo, hi = f0 + keep_from, min(n_frames, f0 + keep_to)
        logp[lo:hi] = part[keep_from:keep_from + hi - lo]
    out = []
    for k, line in enumerate(lines):
        emit("progress", fraction=0.8 + 0.2 * k / max(1, len(lines)), stage="timing each syllable")
        tokens, owner = [], []
        for u, text in enumerate(line["units"]):
            for ch in text:
                if ch in vocab:
                    tokens.append(vocab[ch])
                    owner.append(u)
        f0 = int(max(0.0, line["start"] - pad) / step)
        f1 = min(n_frames, int(min(total, line["end"] + pad) / step) + 1)
        spans = ctc_align(logp[f0:f1], tokens, blank) if tokens and f1 - f0 >= 10 else None
        if not spans:
            out.append(None)
            continue
        times = [None] * len(line["units"])
        for (fa, _fb), u in zip(spans, owner):
            if times[u] is None:
                times[u] = round((f0 + fa) * step, 3)
        letters = [logp[f0 + fa:f0 + fb + 1, tok].max() for (fa, fb), tok in zip(spans, tokens)]
        out.append({"times": times, "end": round((f0 + spans[-1][1] + 1) * step, 3),
                    "score": round(float(np.mean(letters)), 3)})
    emit("done", lines=out, usage=usage())


if __name__ == "__main__":
    from _proto import run
    run(main)
