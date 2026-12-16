"""Vocal separation with Mel-Band RoFormer (ONNX, audiojs/mel-roformer) — runs in the faster-whisper
environment, which already has numpy and onnxruntime.

Request: {"audio": stereo 44.1 kHz 16-bit WAV, "model": mel-roformer.fp16.onnx, "out": WAV, "threads": n}
Writes the vocals as stereo 44.1 kHz 16-bit WAV.

The model takes and returns spectrograms; the STFT around it follows the model card exactly: n_fft 2048,
hop 441, periodic Hann window, centred with reflect padding, unnormalised; 8 s chunks every 4 s, overlap-added
with 0.8 s fades (Music-Source-Separation-Training's demix with num_overlap 2).
"""
import wave

SR = 44100
N_FFT, HOP = 2048, 441
CHUNK = 8 * SR  # 352,800 samples -> 801 frames
STEP = CHUNK // 2
FADE = int(0.8 * SR)


def _window(np):
    n = np.arange(N_FFT)
    return (0.5 - 0.5 * np.cos(2 * np.pi * n / N_FFT)).astype(np.float32)  # periodic Hann


def stft(np, x, win):
    """x: [samples] -> [1025, frames] complex (torch.stft, center=True, reflect)."""
    pad = N_FFT // 2
    xp = np.pad(x, (pad, pad), mode="reflect")
    frames = 1 + (len(xp) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(frames)[:, None]
    return np.fft.rfft(xp[idx] * win[None, :], axis=1).T


def istft(np, spec, win, length):
    """[1025, frames] complex -> [length] (torch.istft, center=True)."""
    frames = spec.shape[1]
    y = np.fft.irfft(spec.T, n=N_FFT, axis=1) * win[None, :]
    total = N_FFT + HOP * (frames - 1)
    out = np.zeros(total, dtype=np.float64)
    norm = np.zeros(total, dtype=np.float64)
    w2 = (win.astype(np.float64)) ** 2
    for t in range(frames):
        out[t * HOP:t * HOP + N_FFT] += y[t]
        norm[t * HOP:t * HOP + N_FFT] += w2
    out /= np.where(norm > 1e-10, norm, 1.0)
    pad = N_FFT // 2
    return out[pad:pad + length]


def main(req):
    from _proto import emit, usage
    import numpy as np
    import onnxruntime as ort
    with wave.open(req["audio"], "rb") as w:
        if w.getsampwidth() != 2 or w.getframerate() != SR:
            raise ValueError("expected 16-bit 44.1 kHz WAV")
        ch = w.getnchannels()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    mix = data.reshape(-1, ch).T if ch > 1 else np.stack([data, data])
    mix = mix[:2]
    n = mix.shape[1]
    opts = ort.SessionOptions()
    if req.get("threads"):
        opts.intra_op_num_threads = int(req["threads"])
    sess = ort.InferenceSession(req["model"], opts, providers=["CPUExecutionProvider"])
    in_name, out_name = sess.get_inputs()[0].name, sess.get_outputs()[0].name
    win = _window(np)
    # reflect-pad so every sample is covered by two chunks, like demix()
    border = CHUNK - STEP
    padded = np.pad(mix, ((0, 0), (border, border + CHUNK)), mode="reflect" if n > border + CHUNK else "constant")
    out = np.zeros_like(padded, dtype=np.float64)
    weight = np.zeros(padded.shape[1], dtype=np.float64)
    fade = np.ones(CHUNK, dtype=np.float64)
    fade[:FADE] = np.linspace(0, 1, FADE)
    fade[-FADE:] = np.linspace(1, 0, FADE)
    starts = list(range(0, n + border, STEP))
    for k, s in enumerate(starts):
        seg = padded[:, s:s + CHUNK]
        if seg.shape[1] < CHUNK:
            seg = np.pad(seg, ((0, 0), (0, CHUNK - seg.shape[1])))
        L, R = stft(np, seg[0], win), stft(np, seg[1], win)
        spec = np.stack([L.real, L.imag, R.real, R.imag])[None].astype(np.float32)
        res = sess.run([out_name], {in_name: spec})[0][0]
        vl = istft(np, res[0] + 1j * res[1], win, CHUNK)
        vr = istft(np, res[2] + 1j * res[3], win, CHUNK)
        out[0, s:s + CHUNK] += vl * fade
        out[1, s:s + CHUNK] += vr * fade
        weight[s:s + CHUNK] += fade
        emit("progress", fraction=(k + 1) / len(starts), stage="separating vocals (RoFormer)")
    vocals = out / np.where(weight > 1e-6, weight, 1.0)
    vocals = vocals[:, border:border + n]
    pcm = (np.clip(vocals.T, -1, 1) * 32767).astype("<i2")
    with wave.open(req["out"], "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    emit("done", usage=usage(), chunks=len(starts))


if __name__ == "__main__":
    from _proto import run
    run(main)
