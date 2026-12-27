"""Opening and ending songs: audio that repeats across episodes of a series.

Recognisers mishear sung lyrics, and a translator turns the mishearing into confident nonsense
(an invented-looking title for every misheard line). An episode's opening and ending are the same recording in every episode,
so they are found by comparing audio fingerprints with the episode's siblings (same series, same
folder; only read). Lines inside audio shared with at least ``MIN_EPISODES`` other episodes are marked
``theme_song``: they keep the Japanese as heard, are not translated, and show ♪ in translated tracks.

Fingerprint: the Haitsma–Kalker (Philips) method, computed here with numpy from ffmpeg audio, so no
extra tool is needed. One 32-bit value every 46 ms: the signs of energy differences between 33 bands
(300–2000 Hz), across frequency and time.

Heuristic, not a song detector: a recap shared with one episode is not marked; a series whose
episodes share long stretches of identical audio besides the songs (reused scenes) would be.
"""

from __future__ import annotations

import hashlib
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .. import paths
from ..media.probe import require_tool
from ..project.store import Project
from .translate import PROTECTED_STATES

if TYPE_CHECKING:
    import numpy as np

SR, WIN, HOP = 5512, 2048, 256  # 0.37 s window, 46 ms hop
STEP = HOP / SR
BANDS = 33
MIN_EPISODES = 2  # shared with at least this many other episodes
MIN_SECONDS = 20.0  # a shared run shorter than this is not a song (a jingle, an eyecatch)
MAX_SIBLINGS = 4
MAX_BIT_ERRORS = 0.25  # share of differing bits, averaged over ~1 s
SMOOTH = 24  # frames (~1.1 s)
VIDEO = {".mkv", ".mp4", ".avi", ".m4v", ".webm", ".ts", ".m2ts", ".mov", ".wmv", ".flv", ".mpg", ".mpeg", ".vob"}


@dataclass
class ThemeResult:
    spans: list[tuple[float, float]]
    compared: list[str]  # sibling file names
    marked: int
    reason: str = ""


def _decode(path: Path) -> "np.ndarray":
    import numpy as np

    out = subprocess.run([require_tool("ffmpeg"), "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0",
                          "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(out, np.int16).astype(np.float32)


def fingerprint_audio(x) -> "np.ndarray":
    import numpy as np

    n = 1 + (len(x) - WIN) // HOP
    if n < 2:
        return np.zeros(0, np.uint32)
    edges = np.geomspace(300, 2000, BANDS + 1)
    band = np.searchsorted(edges, np.fft.rfftfreq(WIN, 1 / SR)) - 1
    masks = [band == m for m in range(BANDS)]
    window = np.hanning(WIN).astype(np.float32)
    energy = np.empty((n, BANDS), np.float32)
    for a in range(0, n, 2048):
        b = min(n, a + 2048)
        frames = x[np.arange(a, b)[:, None] * HOP + np.arange(WIN)[None, :]] * window
        spec = np.abs(np.fft.rfft(frames, axis=1)) ** 2
        for m, mask in enumerate(masks):
            energy[a:b, m] = spec[:, mask].sum(1)
    energy = np.log(energy + 1e-9)
    d = energy[:, :-1] - energy[:, 1:]
    bits = (d[1:] - d[:-1]) > 0
    return np.packbits(bits, axis=1, bitorder="little").view(np.uint32)[:, 0].copy()


def fingerprint(path: Path) -> "np.ndarray":
    """Cached by path, size and modification time (fingerprints only; no audio is kept)."""
    import numpy as np

    st = path.stat()
    key = hashlib.sha1(f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}|{SR}|{WIN}|{HOP}".encode()).hexdigest()
    cache = paths.cache_dir() / "fingerprints" / f"{key}.npy"
    if cache.exists():
        return np.load(cache)
    fp = fingerprint_audio(_decode(path))
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp.npy")
    np.save(tmp, fp)
    tmp.replace(cache)
    return fp


def _popcount(x) -> "np.ndarray":
    import numpy as np

    x = x.astype(np.uint32)
    x = x - ((x >> 1) & 0x55555555)
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F
    return ((x * 0x01010101) & 0xFFFFFFFF) >> 24


def _runs(a, b) -> list[tuple[int, int, int, float]]:
    """(lag, from, to, how well) wherever frames of ``a`` are the same audio as ``b``, ``lag`` frames on (runs ≥
    MIN_SECONDS). How well: longer and closer is more."""
    import numpy as np

    out = []
    index: dict[int, list[int]] = {}
    for j, v in enumerate(b.tolist()):
        index.setdefault(v, []).append(j)
    votes: Counter = Counter()
    for i, v in enumerate(a.tolist()):
        for j in index.get(v, ())[:20]:  # a value repeated everywhere (silence) is no evidence
            votes[j - i] += 1
    min_frames = int(MIN_SECONDS / STEP)
    for lag, n in votes.most_common(30):
        if n < 10:
            break
        i0, i1 = max(0, -lag), min(len(a), len(b) - lag)
        if i1 - i0 < min_frames:
            continue
        errors = _popcount(a[i0:i1] ^ b[i0 + lag:i1 + lag]) / 32
        good = np.convolve(errors, np.ones(SMOOTH) / SMOOTH, mode="same") < MAX_BIT_ERRORS
        edges = np.flatnonzero(np.diff(np.concatenate(([0], good.astype(np.int8), [0]))))
        for s, e in zip(edges[::2], edges[1::2]):
            if e - s >= min_frames:
                out.append((lag, i0 + int(s), i0 + int(e), float((0.5 - errors[s:e]).sum())))
    return out


def shared_frames(a, b) -> "np.ndarray":
    """Boolean per frame of ``a``: the same audio occurs somewhere in ``b``."""
    import numpy as np

    out = np.zeros(len(a), bool)
    for _lag, s, e, _score in _runs(a, b):
        out[s:e] = True
    return out


def position(x, b, tries: int = 4) -> float | None:
    """Where the recording ``x`` (samples) starts in the audio with the fingerprint ``b``, in seconds; below 0 when that
    one starts later. None: it is not in there.

    Two recordings rarely fall on the same 46 ms grid, and half a step apart far fewer values agree. So ``x`` is tried at
    several places within a step, which also tells the position more exactly."""
    found = []
    for skip in (HOP * k // tries for k in range(tries)):
        found += [(score, lag * STEP - skip / SR) for lag, _s, _e, score in _runs(fingerprint_audio(x[skip:]), b)]
    return max(found)[1] if found else None


def find(recording: Path, media: Path) -> float | None:
    """``position`` of a song in another file. Both count from their first sound."""
    return position(_decode(recording), fingerprint(media))


def _spans(mask) -> list[tuple[float, float]]:
    import numpy as np

    edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(np.int8), [0]))))
    return [(round(float(s * STEP), 3), round(float(e * STEP), 3)) for s, e in zip(edges[::2], edges[1::2])]


def siblings(media: Path, limit: int = MAX_SIBLINGS) -> list[Path]:
    """Other episodes of the same series in the same folder, nearest in name order first."""
    from .glossary import series_from_filename

    media = media.resolve()
    series = series_from_filename(media)
    try:
        files = sorted(p for p in media.parent.iterdir()
                       if p.is_file() and p.suffix.lower() in VIDEO and p.resolve() != media)
    except OSError:
        return []
    same = [p for p in files if series_from_filename(p) == series]
    names = sorted([*(p.name for p in same), media.name])
    here = names.index(media.name)
    return sorted(same, key=lambda p: (abs(names.index(p.name) - here), p.name))[:limit]


def theme_spans(media: Path, others: list[Path] | None = None) -> tuple[list[tuple[float, float]], list[str]]:
    import numpy as np

    others = siblings(media) if others is None else others
    if len(others) < MIN_EPISODES:
        return [], [p.name for p in others]
    a = fingerprint(media)
    count = np.zeros(len(a), np.int16)
    for p in others:
        count += shared_frames(a, fingerprint(p))
    return _spans(count >= MIN_EPISODES), [p.name for p in others]


def is_theme(seg) -> bool:
    return bool(seg.formatting.get("theme_song"))


def mark(project: Path, media: Path, others: list[Path] | None = None) -> ThemeResult:
    """Mark the lines of ``media`` that sit (mostly) inside its opening/ending; clear stale marks."""
    spans, compared = theme_spans(media, others)
    if len(compared) < MIN_EPISODES:
        return ThemeResult([], compared, 0, f"needs {MIN_EPISODES} other episodes of the series in the same folder")
    marked = 0
    with Project.open(project) as p:
        sources = p.sources()
        sid = next((s["id"] for s in sources if Path(s["path"]).resolve() == media.resolve()), None)
        p.set_meta("theme_songs", {"spans": spans, "compared": compared})
        with p.edit("Mark opening/ending songs") as edit:
            for seg in p.segments(sid):
                a, b = float(seg.start), float(seg.end)
                inside = sum(max(0.0, min(b, e) - max(a, s)) for s, e in spans)
                want = b > a and inside >= 0.5 * (b - a)
                if want != is_theme(seg):
                    before = seg.snapshot()
                    if want:
                        seg.formatting["theme_song"] = True
                        # machine English of misheard lyrics goes; yours (manual/approved) stays
                        seg.translations = {k: v for k, v in seg.translations.items()
                                            if isinstance(v, dict) and v.get("state") in PROTECTED_STATES}
                    else:
                        seg.formatting.pop("theme_song", None)
                    edit.update(seg, before)
                marked += want
    return ThemeResult(spans, compared, marked)


def describe(spans: list[tuple[float, float]]) -> str:
    def mmss(t: float) -> str:
        return f"{int(t // 60)}:{int(t % 60):02d}"
    return ", ".join(f"{mmss(s)}–{mmss(e)}" for s, e in spans) or "none"

