"""Translate whole sentences, then distribute the English over subtitle pieces.

Pieces cut from one recognised segment are translated together (better
grammar and context), and the translation is split at natural English
boundaries proportional to the pieces' durations.  When the English cannot be
split sensibly a piece is marked ``cont`` and merged into the previous
subtitle at export, instead of showing an empty or broken line.
"""

from __future__ import annotations

import re

_STRONG = re.compile(r"[.!?…][\"”')\]]*\s+")
_SPEAKER = re.compile(r"\s+/\s+")  # "Really? / Yes." – hosted translators mark a change of speaker this way
_EDGE_SLASH = re.compile(r"^/\s*|\s*/$")
_WEAK = re.compile(r"[,;:—–-]\s+|\s+(?=(?:and|but|so|because|or|then|when|if|that|which|who)\b)", re.I)


def split_translation(text: str, weights: list[float], min_chars: int = 6) -> list[str | None]:
    """Split ``text`` into len(weights) parts; ``None`` marks a piece merged into its predecessor."""
    n = len(weights)
    text = text.strip()
    if n <= 1 or not text:
        return [text] + [None] * (n - 1)
    total_w = sum(w for w in weights) or n
    cands: dict[int, float] = {}
    for m in _SPEAKER.finditer(text):
        cands[m.end()] = 3.5
    for m in _STRONG.finditer(text):
        cands.setdefault(m.end(), 3.0)
    for m in _WEAK.finditer(text):
        cands.setdefault(m.end(), 1.5)
    if len(text) > 60:  # bare word breaks only when the line is long enough to need splitting anyway
        for m in re.finditer(r"\s+", text):
            cands.setdefault(m.end(), 0.0)
    L = len(text)
    cut_points: list[int | None] = []
    prev = 0
    acc = 0.0
    for i in range(n - 1):
        acc += weights[i]
        target = L * acc / total_w
        best, best_score = None, float("-inf")
        for pos, bonus in cands.items():
            if pos - prev < min_chars or L - pos < min_chars:
                continue
            if cut_points and any(c is not None and pos <= c for c in cut_points):
                continue
            dist = abs(pos - target) / L
            score = bonus - 12.0 * dist
            if score > best_score:
                best, best_score = pos, score
        # a cut far from its target is worse than merging the pieces
        if best is not None and abs(best - target) / L > 0.35 and cands.get(best, 0) < 3.0:
            best = None
        cut_points.append(best)
        if best is not None:
            prev = best
    # drop bare-space cuts when the joined text still fits a two-line subtitle (~84 chars)
    bounds = [0] + [c for c in cut_points if c is not None] + [L]
    for i, c in enumerate(cut_points):
        if c is None or cands.get(c, 0.0) > 0.0:
            continue
        k = bounds.index(c)
        if bounds[k + 1] - bounds[k - 1] <= 84:
            cut_points[i] = None
            bounds.pop(k)
    # cut i sits between piece i and piece i+1; a failed cut makes piece i+1 a continuation
    out: list[str | None] = []
    seg_start = 0
    owner_idx = 0
    out.append("")
    for i, c in enumerate(cut_points):
        if c is None:
            out.append(None)
            continue
        out[owner_idx] = text[seg_start:c].strip()
        seg_start = c
        owner_idx = i + 1
        out.append("")
    out[owner_idx] = text[seg_start:].strip()
    # a cut at a speaker change leaves the slash on one side of it
    return [p if p is None else _EDGE_SLASH.sub("", p).strip() for p in out]
