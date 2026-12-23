"""Why is a sentence missing? The trail of one moment of a project through recognition (read-only).

For a time in the episode: the lines there now, what the first recognition heard (its raw pieces), where
its voice detector found speech (from the cache, never recomputed), and what second listen decided for
every stretch it listened to again (``second_listen_log``: gaps, thin lines and the sweep of undetected
audio). The verdict is a heuristic summary of that evidence, not a judgement of what was said.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from ..project.store import Project


@dataclass
class Diagnosis:
    at: float
    window: float
    lines: list = field(default_factory=list)  # lines there now
    heard: list = field(default_factory=list)  # first recognition's raw pieces
    speech: list | None = None  # first recognition's voice-detector spans (None: not cached)
    second_listen: list = field(default_factory=list)  # decisions near the time
    second_listen_ran: bool = False
    engine: str = ""  # what made the latest recognition
    verdict: str = ""

    def to_json(self) -> dict:
        return dict(self.__dict__)


def _near(a: float, b: float, lo: float, hi: float) -> bool:
    return a < hi and b > lo


def _cached_speech(run) -> list | None:
    """Voice-detector spans the recognition used, if they are still in the cache (seconds)."""
    import hashlib
    audio = json.loads(run["audio_json"] or "{}")
    settings = json.loads(run["settings_json"] or "{}")
    vad = settings.get("vad_parameters")
    path = audio.get("path")
    if not path or vad is None:
        return None
    key = json.dumps(vad, sort_keys=True)
    cache = Path(path).with_suffix(f".vad-{hashlib.sha256(key.encode()).hexdigest()[:10]}.json")
    try:
        data = json.loads(cache.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if data.get("key") != key:
        return None
    sr = int(audio.get("sample_rate") or 16000)
    origin = float(Fraction(str(audio.get("origin") or 0)))
    return [(origin + a / sr, origin + b / sr) for a, b in data.get("spans", [])]


def diagnose(project: Path, at: float, window: float = 3.0, source_id: str | None = None) -> Diagnosis:
    lo, hi = at - window, at + window
    d = Diagnosis(at, window)
    with Project.open(project) as proj:
        runs = [r for r in proj.runs() if r["status"] == "done"
                and not json.loads(r["settings_json"] or "{}").get("candidate_only")]
        if source_id is None:  # the source the latest recognition heard (or the first one)
            source_id = runs[-1]["source_id"] if runs else (proj.sources()[0]["id"] if proj.sources() else None)
        runs = [r for r in runs if r["source_id"] == source_id]
        for s in proj.segments(source_id):
            if s.formatting.get("untimed") or not _near(float(s.start), float(s.end), lo, hi):
                continue
            tr = s.translations.get("en")
            d.lines.append({"start": round(float(s.start), 2), "end": round(float(s.end), 2), "text": s.text_ja,
                            "english": tr.get("text", "") if isinstance(tr, dict) else "",
                            "flags": [f.get("code") for f in s.flags]})
        if runs:
            run = runs[-1]
            d.engine = run["engine"]
            for r in proj.raw_segments(run["id"], every_pass=d.engine == "haas"):
                a, b = r["start_ticks"] * r["tb_num"] / r["tb_den"], r["end_ticks"] * r["tb_num"] / r["tb_den"]
                if not _near(a, b, lo, hi):
                    continue
                if d.engine == "haas":  # it hears 25 s at a time: show the words near this moment, not the whole piece
                    scale = r["tb_num"] / r["tb_den"]
                    near = [w for w in json.loads(r["words_json"] or "[]") if w.get("start_ticks") is not None
                            and _near(w["start_ticks"] * scale, (w.get("end_ticks") or w["start_ticks"]) * scale, lo, hi)]
                    if near:
                        d.heard.append({"start": round(near[0]["start_ticks"] * scale, 2),
                                        "end": round((near[-1].get("end_ticks") or near[-1]["start_ticks"]) * scale, 2),
                                        "text": "".join(w["text"] for w in near),
                                        "pass": json.loads(r["metrics_json"] or "{}").get("pass", 0) + 1})
                    continue
                d.heard.append({"start": round(a, 2), "end": round(b, 2), "text": r["text"]})
            spans = _cached_speech(run)
            if spans is not None:
                d.speech = [(round(a, 2), round(b, 2)) for a, b in spans if _near(a, b, lo, hi)]
        log = proj.get_meta("second_listen_log")
    # a record from another recognition run describes lines that are no longer there
    if isinstance(log, dict) and runs and log.get("run") == runs[-1]["id"]:
        d.second_listen_ran = True
        for kind in ("gaps", "thin", "sweep"):
            for e in log.get(kind) or []:
                if _near(e["a"], e["b"], lo, hi):
                    d.second_listen.append(dict(e, kind=kind))
    d.verdict = _verdict(d)
    return d


def _verdict(d: Diagnosis) -> str:
    """One heuristic sentence from the evidence at the exact time."""
    t = d.at
    here = [x for x in d.lines if x["start"] - 0.3 <= t <= x["end"] + 0.3]
    if here:
        return "a line covers this time: " + " / ".join(x["text"] for x in here)
    if d.engine == "haas":
        near = [x for x in d.heard if x["start"] - 0.3 <= t <= x["end"] + 0.3]
        if near:
            return "Haas heard " + "; ".join(f"{x['text']!r} on pass {x['pass']}" for x in near) + (
                "; a later pass is used only where the first left a gap, and lines may have been removed or edited since")
        return "Haas listened here three times and heard no words (noise, a shout, or very quiet speech)"
    reasons = []
    if d.speech is not None:
        detected = any(a - 0.2 <= t <= b + 0.2 for a, b in d.speech)
        reasons.append("the first voice detector found speech here" if detected
                       else "the first voice detector found no speech here")
    elif d.heard:
        reasons.append("the first voice detector's spans are no longer cached")
    heard = [x for x in d.heard if x["start"] - 0.3 <= t <= x["end"] + 0.3]
    if heard:
        reasons.append("the first recognition heard " + " / ".join(repr(x["text"]) for x in heard)
                       + " (its lines here were later removed or edited)")
    if not d.second_listen_ran:
        reasons.append("second listen has not run since the latest recognition")
    else:
        at_t = [e for e in d.second_listen if e["a"] - 0.3 <= t <= e["b"] + 0.3]
        if not at_t:
            reasons.append("second listen did not listen here again (no detector heard speech and the audio "
                           "was too quiet or too short for the sweep)")
        for e in at_t:
            what = {"gaps": "a more sensitive detector heard speech", "thin": "a thin line was re-heard",
                    "sweep": "the sweep of undetected audio listened"}[e["kind"]]
            words = ", ".join(f"{k} {e[k]!r}" for k in ("reazonspeech", "whisper", "vocals", "mix") if e.get(k))
            reasons.append(f"{what} ({e['a']:.1f}–{e['b']:.1f} s): {e['outcome']}" + (f"; heard {words}" if words else ""))
    return "; ".join(reasons) or "nothing recorded near this time"
