""""Try harder" on one line: recognise a short passage again from cleaned-up audio variants with
each available recogniser, and offer every distinct hearing as an alternative (keys 1–9).

Nothing is replaced automatically. Each attempt is a candidate-only recognition run, so the raw
evidence (engine, model, variant, words with times) is stored and the rest of the project is
untouched. Model agreement is shown, never treated as proof.
"""

from __future__ import annotations

import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Callable

from ..asr import presets as P
from ..project.store import Project, ProjectError
from . import transcribe as tsvc
from .variants import VARIANTS, available

ProgressFn = Callable[[float, str], None]


def default_presets() -> tuple[str, ...]:
    """Every recogniser worth asking about one line; Haas first when it is installed."""
    from . import speech_models
    return (("haas",) if speech_models.installed("haas-ja") else ()) + ("reazon", "accurate")


@dataclass
class EscalateResult:
    segment_id: str
    window: tuple[float, float]
    attempts: list[dict] = field(default_factory=list)  # engine, variant, text, run
    candidates: int = 0
    elapsed_s: float = 0.0

    def to_json(self) -> dict:
        return dict(self.__dict__)


_JA_SPACE = __import__("re").compile(r"(?<=[^\x00-\x7f])[ \u3000]+|[ \u3000]+(?=[^\x00-\x7f])")


def _run_text(proj: Project, run_id: str, english: bool = False, skip: Callable[[str], bool] | None = None,
              without: dict[str, list[tuple[int, int]]] | None = None) -> str:
    """Joined hearing, without the segments ``skip`` picks and the characters in ``without`` (segment id → spans); spaces
    Whisper puts inside Japanese are dropped so equal hearings compare equal."""
    texts = []
    for raw in proj.raw_segments(run_id):
        text = raw["text"].strip()
        if skip is not None and skip(text):
            continue
        for a, b in sorted((without or {}).get(raw["id"], []), reverse=True):
            text = text[:a] + text[b:]
        texts.append(text)
    return " ".join(texts) if english else _JA_SPACE.sub("", "".join(texts))


def _map_span(original: str, a: int, b: int, hearing: str) -> str:
    """The part of ``hearing`` that corresponds to ``original[a:b]`` (character alignment).

    Token times at the edges of a short passage are unreliable (they pile up at the window start or
    drift late), so the line is located by aligning texts instead of by time.
    """
    import difflib
    sm = difflib.SequenceMatcher(None, original, hearing, autojunk=False)
    pos = [0] * (len(original) + 1)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        for k in range(i1, i2 + 1):
            if op == "equal":
                pos[k] = j1 + (k - i1)
            elif op == "replace":
                pos[k] = j1 + round((k - i1) * (j2 - j1) / max(1, i2 - i1))
            elif op == "delete":
                pos[k] = j1
        if op == "insert" and i1 == i2:
            pos[i1] = j1 if i1 < a else j2  # text heard only in the hearing goes to the line it borders
    start = 0 if a == 0 else pos[a]  # heard before the first line of the passage: belongs to it
    end = len(hearing) if b == len(original) else pos[b]  # likewise after the last
    return hearing[start:end].strip()


def escalate(project: Path, segment_id: str, variants: tuple[str, ...] | None = None,
             presets: tuple[str, ...] | None = None, window: float = 5.0,
             progress: ProgressFn | None = None, cancel: threading.Event | None = None) -> EscalateResult:
    progress = progress or (lambda f, s: None)
    t0 = time.monotonic()
    with Project.open(project) as proj:
        seg = proj.get_segment(segment_id)
        src = proj.source(seg.source_id) if seg.source_id else proj.sources()[0]
        media = Path(src["path"])
        start, end = float(seg.start), float(seg.end)
        segs = proj.segments(src["id"])
        i = next(k for k, s in enumerate(segs) if s.id == segment_id)
        # whole neighbouring lines, so recognition never starts or stops mid-sentence
        lo, hi = i, i
        while (lo > 0 and float(segs[i].end) - float(segs[lo - 1].start) <= max(window, 8.0)
               and start - float(segs[lo - 1].end) < 2.0):
            lo -= 1
        while (hi + 1 < len(segs) and float(segs[hi + 1].end) - float(segs[lo].start) <= max(window, 8.0) + 4
               and float(segs[hi + 1].start) - end < 2.0):
            hi += 1
        context = segs[lo:hi + 1]
        english = seg.formatting.get("lang") == "en" and any(r["preset"] == "lyrics-en" for r in proj.runs())
        gap = " " if english else ""
        before_text = "".join(s.text_ja + gap for s in segs[lo:i])
        original = gap.join(s.text_ja for s in context)
        span = (len(before_text), len(before_text) + len(seg.text_ja))
    ws = max(0.0, float(context[0].start) - 0.3)
    we = max(float(context[-1].end) + 0.3, ws + window)
    use_variants = [None] + [v for v in (variants or VARIANTS) if available(v)]
    use_presets = [p for p in presets or (("lyrics-en",) if english else default_presets()) if p in P.PRESETS and P.PRESETS[p].available]
    if not use_presets:
        raise ProjectError("no recogniser preset available")
    res = EscalateResult(segment_id, (round(ws, 3), round(we, 3)))
    total = len(use_variants) * len(use_presets)
    n = 0
    for preset in use_presets:
        for variant in use_variants:
            if cancel is not None and cancel.is_set():
                break
            label = f"{P.PRESETS[preset].label} · {variant or 'original audio'}"
            base = n / total

            def sub(f, s, base=base):
                progress(base + f / total, f"{label}: {s}")
            try:
                r = tsvc.transcribe(tsvc.TranscribeRequest(
                    media=media, project=Path(project), start=Fraction(ws).limit_denominator(1000),
                    end=Fraction(we).limit_denominator(1000), preset=preset, candidate_only=True,
                    audio_variant=variant or "plain", vad_clip=False), sub, cancel)  # None: the original audio
            except Exception as exc:  # one failing variant must not stop the others
                res.attempts.append({"engine": label, "variant": variant, "error": f"{type(exc).__name__}: {exc}"})
                n += 1
                continue
            with Project.open(project) as proj:
                text = _map_span(original, span[0], span[1], _run_text(proj, r.run_id, english)).strip()
            res.attempts.append({"engine": label, "variant": variant, "text": text, "run": r.run_id})
            n += 1
    # distinct hearings, most-agreed first (agreement is shown, not trusted)
    texts = Counter(a["text"] for a in res.attempts if a.get("text"))
    with Project.open(project) as proj:
        with proj.edit("Try harder") as g:
            seg = proj.get_segment(segment_id)
            before = seg.snapshot()
            keep = [c for c in seg.formatting.get("candidates", []) if not c.get("escalated")]
            for text, votes in texts.most_common():
                first = next(a for a in res.attempts if a.get("text") == text)
                engines = sorted({a["engine"] for a in res.attempts if a.get("text") == text})
                keep.append({"text": text, "engine": f"{first['engine']}" + (f" +{votes - 1} more" if votes > 1 else ""),
                             "run": first["run"], "escalated": True, "votes": votes, "heard_by": engines})
            seg.formatting = dict(seg.formatting, candidates=keep[:12])
            g.update(seg, before)
    res.candidates = len(texts)
    res.elapsed_s = round(time.monotonic() - t0, 1)
    progress(1.0, "done")
    return res
