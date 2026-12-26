"""Syllable timing for singing: CTC forced alignment with a karaoke-tuned wav2vec2 model whose labels are letters
(the models are listed in services/karaoke_timing.py: one for Japanese in romaji, one for English).

Runs in its own environment (CPU PyTorch + transformers, made by the "karaoke-timing" packs).

Request: {"audio": 16 kHz mono 16-bit WAV (separated vocals), "model": model directory,
          "lines": [{"start": s, "end": e, "units": ["yu", "me", "no", ...]}, ...], "threads": n,
          "pad": seconds of slack, "chunk"/"overlap": seconds of audio the model hears at once,
          "together": align all lines in one pass (default) or each on its own,
          "wildcard": let singing that is in none of the lines pass between them, at this cost per frame}
In one pass the letters may fall anywhere in [first start - pad, last end + pad]; on its own, a line's in
[start - pad, end + pad]. Done event: "lines": [{"times": [start of each unit or null], "ends": [its
last letter's end or null], "end": s, "score": mean log-probability of the aligned letters} or null when the line could not be aligned],
"others": [[start, end] of what passed between the lines, with "wildcard"].
"""
STEP = 0.02  # seconds per frame (wav2vec2: 320 samples at 16 kHz)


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


def time_units(logp, lines, total, vocab, blank, pad=2.0, together=True, report=None, wildcard=None):
    """The start of every unit, from the letter probabilities of the whole song ([frames, vocab], 20 ms apart).

    Measured on a song: one alignment of all the lines placed syllables better (45 ms median from the sung onsets)
    than aligning each line in a window around its estimated time (60 ms); the caller checks that no line moved
    far from where the lyric alignment put it.

    ``wildcard``: a label between the lines that stands for any sound, a little less likely than the likeliest one:
    singing the lyrics lack goes there instead of stretching the lines around it. Returns (lines, what went there)."""
    import numpy as np
    n_frames = logp.shape[0]
    others = []
    if wildcard is not None:
        logp = np.concatenate([logp, logp.max(axis=1, keepdims=True) - wildcard], axis=1)
    anything = logp.shape[1] - 1
    groups = [list(range(len(lines)))] if together else [[i] for i in range(len(lines))]
    out = [None] * len(lines)
    for k, group in enumerate(groups):
        if report:
            report(k / max(1, len(groups)))
        tokens, owner = [], []  # owner: (line, unit) of each letter
        for li in group:
            if wildcard is not None:
                tokens.append(anything)
                owner.append(None)
            for u, text in enumerate(lines[li]["units"]):
                for ch in text:
                    if ch in vocab:
                        tokens.append(vocab[ch])
                        owner.append((li, u))
        if all(o is None for o in owner):
            continue
        if wildcard is not None:
            tokens.append(anything)
            owner.append(None)
        f0 = int(max(0.0, min(lines[li]["start"] for li in group) - pad) / STEP)
        f1 = min(n_frames, int(min(total, max(lines[li]["end"] for li in group) + pad) / STEP) + 1)
        spans = ctc_align(logp[f0:f1], tokens, blank) if f1 - f0 >= 10 else None
        if not spans:
            continue
        res = {li: {"times": [None] * len(lines[li]["units"]), "ends": [None] * len(lines[li]["units"]), "end": None,
                    "letters": []} for li in group}
        for (fa, fb), tok, of in zip(spans, tokens, owner):
            if of is None:
                others.append([round((f0 + fa) * STEP, 3), round((f0 + fb + 1) * STEP, 3)])
                continue
            li, u = of
            r = res[li]
            if r["times"][u] is None:
                r["times"][u] = round((f0 + fa) * STEP, 3)
            r["end"] = r["ends"][u] = round((f0 + fb + 1) * STEP, 3)
            r["letters"].append(float(logp[f0 + fa:f0 + fb + 1, tok].max()))
        for li, r in res.items():
            if r["letters"]:
                out[li] = {"times": r["times"], "ends": r["ends"], "end": r["end"],
                           "score": round(sum(r["letters"]) / len(r["letters"]), 3)}
    return out, others


def main(req):
    from _proto import emit, read_wav_mono16k, usage
    import numpy as np
    import json
    import os
    import torch
    from transformers import Wav2Vec2ForCTC
    if req.get("threads"):
        torch.set_num_threads(int(req["threads"]))
    audio, sr = read_wav_mono16k(req["audio"])
    if sr != 16000:
        raise ValueError("expected 16 kHz audio")
    model = Wav2Vec2ForCTC.from_pretrained(req["model"]).eval()
    blank = model.config.pad_token_id
    with open(os.path.join(req["model"], "vocab.json"), encoding="utf-8") as f:
        vocab = json.load(f)
    pad = float(req.get("pad", 2.0))
    chunk, overlap = float(req.get("chunk", 360.0)), float(req.get("overlap", 40.0))

    norm = ((audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)).astype(np.float32)  # the processor's do_normalize

    def emissions(a, b):
        with torch.inference_mode():
            logits = model(input_values=torch.from_numpy(norm[int(a * sr):int(b * sr)])[None]).logits[0]
        return torch.log_softmax(logits.float(), dim=-1).numpy().astype(np.float64)

    # The model hears the whole song at once (up to 6 minutes; longer audio in 6-minute stretches overlapping by
    # 40 s, the middle of each overlap kept). Its output depends on long context: measured on a 5½-minute song,
    # syllables landed 40 ms (median) from the sung onsets heard whole, 45 in 2-minute stretches, 60 in 30 s ones.
    # Memory grows with the length: ~7.5 GB for 5½ minutes.
    lines = req["lines"]
    total = len(audio) / sr
    step = STEP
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
        part = emissions(a, b)
        if logp is None:
            logp = np.zeros((n_frames, part.shape[1]))
        f0 = int(round(a / step))
        keep_from = 0 if k == 0 else int(round(overlap / 2 / step))
        keep_to = part.shape[0] if b >= total else part.shape[0] - int(round(overlap / 2 / step))
        lo, hi = f0 + keep_from, min(n_frames, f0 + keep_to)
        logp[lo:hi] = part[keep_from:keep_from + hi - lo]
    def report(f):
        emit("progress", fraction=0.8 + 0.2 * f, stage="timing each syllable")
    out, others = time_units(logp, lines, total, vocab, blank, pad, req.get("together", True), report,
                             req.get("wildcard"))
    emit("done", lines=out, others=others, usage=usage())


if __name__ == "__main__":
    from _proto import run
    run(main)
