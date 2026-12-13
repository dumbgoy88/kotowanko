"""Subtitle evaluation against a reference track (e.g. official English subtitles).

Segmentations differ between our output and a reference, so both sides are
concatenated per fixed time window (default 30 s) and scored with chrF
(character n-gram F-score, n=1..6, beta=2; Popović 2015), the standard
segmentation-robust MT metric.  Scores compare pipeline variants on the same
material; one reference is one valid translation among many, so absolute
values are not "accuracy".
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction

_WS = re.compile(r"\s+")


def normalize_en(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace(" ", " ")
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').replace("—", "-")
    return _WS.sub(" ", text).strip()


def _ngrams(text: str, n: int) -> Counter:
    s = text.replace(" ", "")  # chrF ignores whitespace
    return Counter(s[i:i + n] for i in range(len(s) - n + 1))


def chrf_stats(hyp: str, ref: str, n_max: int = 6) -> list[tuple[int, int, int]]:
    """Per order: (matches, hyp_count, ref_count) — summed over windows for corpus chrF."""
    out = []
    for n in range(1, n_max + 1):
        h, r = _ngrams(hyp, n), _ngrams(ref, n)
        out.append((sum((h & r).values()), sum(h.values()), sum(r.values())))
    return out


def chrf_from_stats(stats: list[tuple[int, int, int]], beta: float = 2.0) -> float:
    precs, recs = [], []
    for m, h, r in stats:
        if h == 0 or r == 0:
            continue
        precs.append(m / h)
        recs.append(m / r)
    if not precs:
        return 0.0
    p, r = sum(precs) / len(precs), sum(recs) / len(recs)
    if p + r == 0:
        return 0.0
    b2 = beta * beta
    return 100 * (1 + b2) * p * r / (b2 * p + r)


@dataclass
class WindowScore:
    start: float
    end: float
    chrf: float
    hyp: str
    ref: str


@dataclass
class EvalResult:
    chrf: float  # corpus-level chrF over all windows with reference text
    windows: list[WindowScore]
    hyp_chars: int
    ref_chars: int
    coverage: float  # share of reference windows where we produced any text

    def to_json(self) -> dict:
        return {"chrf": round(self.chrf, 2), "hyp_chars": self.hyp_chars, "ref_chars": self.ref_chars,
                "coverage": round(self.coverage, 3), "windows": len(self.windows)}


def _bucket(lines: list[tuple[float, float, str]], start: float, end: float, window: float) -> list[str]:
    n = max(1, int((end - start) // window) + (1 if (end - start) % window else 0))
    buckets = [[] for _ in range(n)]
    for s, e, t in lines:
        mid = (s + e) / 2
        if mid < start or mid >= end:
            continue
        buckets[min(n - 1, int((mid - start) // window))].append(t)
    return [normalize_en(" ".join(b)) for b in buckets]


def evaluate(hyp: list[tuple[float, float, str]], ref: list[tuple[float, float, str]],
             start: float, end: float, window: float = 30.0) -> EvalResult:
    """``hyp``/``ref`` are (start_s, end_s, text); assignment by line midpoint."""
    hb = _bucket(hyp, start, end, window)
    rb = _bucket(ref, start, end, window)
    total = [(0, 0, 0)] * 6
    windows = []
    covered = with_ref = 0
    for i, (h, r) in enumerate(zip(hb, rb)):
        if not r:
            continue
        with_ref += 1
        covered += bool(h)
        st = chrf_stats(h, r)
        total = [(a[0] + b[0], a[1] + b[1], a[2] + b[2]) for a, b in zip(total, st)]
        windows.append(WindowScore(start + i * window, min(end, start + (i + 1) * window),
                                   chrf_from_stats(st), h, r))
    return EvalResult(chrf_from_stats(total), windows, sum(len(h) for h in hb), sum(len(r) for r in rb),
                      covered / with_ref if with_ref else 0.0)


def _union(iv: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def _overlap(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> float:
    i = j = 0
    tot = 0.0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if hi > lo:
            tot += hi - lo
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return tot


def timing(hyp: list[tuple[float, float, str]], ref: list[tuple[float, float, str]], start: float,
           end: float) -> dict:
    """Subtitle sync vs reference cues: on-screen time recall/precision and start offsets."""
    h = _union([(max(s, start), min(e, end)) for s, e, _ in hyp if e > start and s < end])
    r = _union([(max(s, start), min(e, end)) for s, e, _ in ref if e > start and s < end])
    ov = _overlap(h, r)
    ht, rt = sum(b - a for a, b in h), sum(b - a for a, b in r)
    offs = []
    for rs, re_, _ in ref:
        if not (start <= rs < end):
            continue
        best = min(hyp, key=lambda x: abs(x[0] - rs), default=None)
        if best is not None and min(best[1], re_) > max(best[0], rs):
            offs.append(best[0] - rs)
    offs.sort()
    med = offs[len(offs) // 2] if offs else None
    within = sum(1 for o in offs if abs(o) <= 0.5) / len(offs) if offs else 0.0
    return {"time_recall": round(ov / rt, 3) if rt else 0.0, "time_precision": round(ov / ht, 3) if ht else 0.0,
            "start_offset_median_ms": round(med * 1000) if med is not None else None,
            "starts_within_500ms": round(within, 3), "matched_cues": len(offs)}


def reference_from_ass(ass_text: str) -> list[tuple[float, float, str]]:
    from .formats.ass import parse_ass
    return [(e.start_cs / 100, e.end_cs / 100, e.visible_text.replace("\n", " ")) for e in parse_ass(ass_text).dialogue()]


def hyp_from_project(project, language: str = "en", display: bool = True,
                     exclude_flags: set[str] | None = None) -> list[tuple[float, float, str]]:
    """What a viewer sees: the same display timing as SRT export (merge, min duration, lead-out)."""
    from .services.export import DisplayTiming, display_rows
    segs = project.segments()
    if exclude_flags:
        segs = [s for s in segs if not any(f.get("code") in exclude_flags for f in s.flags)]
    rows = display_rows(segs, language, project, None if display else DisplayTiming.off())
    return [(float(a), float(b), t.replace("\n", " ")) for a, b, t in rows]


def as_seconds(x) -> float:
    return float(Fraction(x)) if not isinstance(x, float) else x
