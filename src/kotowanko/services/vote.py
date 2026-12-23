"""Best-quality translation: several translators, one after the other, vote on every line.

Each translator works on its own copy of the project, so it sees only its own earlier English, and is unloaded
before the next one starts. Of the versions of a line, the one that agrees most with the others is kept (mean chrF:
one translator's slip rarely looks like the others). Different models are what helps: eight versions from one model
changed nothing (BENCHMARKS.md, "Several translators vote"). The project gets one undoable change at the end.
"""

from __future__ import annotations

import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path

from .. import paths
from ..evaluate import chrf_from_stats, chrf_stats, normalize_en
from ..media.extract import Cancelled
from ..project.store import Project, now
from ..translate.providers import ProviderError
from ..translate.server import TranslatorModel, get_model, memory_shortfall_mib
from . import translate as trsvc

MIN_VOTERS = 3  # two versions cannot outvote each other


def medoid(versions: list[str]) -> int:
    """Index of the version closest to all others; the earliest wins a tie."""
    texts = [normalize_en(v) or "-" for v in versions]

    def alike(a: str, b: str) -> float:
        return 100.0 if a == b else chrf_from_stats(chrf_stats(a, b))
    totals = [round(sum(alike(t, u) for j, u in enumerate(texts) if j != i), 6) for i, t in enumerate(texts)]
    return max(range(len(texts)), key=lambda i: (totals[i], -i))


def voters(model: TranslatorModel) -> tuple[list[TranslatorModel], list[str]]:
    """(translators that can run, why the others cannot)."""
    ready, missing = [], []
    for vid in model.voters:
        try:
            m = get_model(vid)
        except KeyError:
            missing.append(f"{vid}: not configured")
            continue
        if m.kind not in ("gguf", "endpoint"):  # hosted translators only ever run when picked by name
            missing.append(f"{vid}: only local translators can vote")
        elif m.kind == "gguf" and not m.to_json()["present"]:
            missing.append(f"{vid}: model file not found")
        else:
            ready.append(m)
    return ready, missing


def _records(path: Path, target: str) -> dict[str, dict]:
    with Project.open(path) as p:
        return {s.id: s.translations[target] for s in p.segments() if isinstance(s.translations.get(target), dict)}


def _choose(cast: list[tuple[str, dict[str, dict]]], before: dict[str, dict]) -> dict[str, dict]:
    """{line: record to save} from each translator's records; ``before``: what the project already had."""
    out: dict[str, dict] = {}
    for sid in dict.fromkeys(i for _, recs in cast for i, r in recs.items() if r != before.get(i)):
        if sid in out:
            continue
        cands = []
        for vid, recs in cast:
            r = recs.get(sid)
            unit = (r or {}).get("unit") or [sid]
            if r is None or r == before.get(sid) or unit[0] != sid or any(u not in recs for u in unit):
                continue
            cands.append((vid, unit, r.get("unit_text") or r.get("text") or "", bool(r.get("problems")), recs))
        if not cands:
            continue  # a later piece of a sentence: saved with its first piece
        cands = [c for c in cands if not c[3]] or cands  # a flagged version only wins when all are flagged
        vid, unit, _text, _bad, recs = cands[medoid([c[2] for c in cands])]
        for u in unit:
            rec = dict(recs[u])
            if rec.get("state") == "machine":
                rec["chosen_from"] = vid
            out[u] = rec
    return out


def translate_vote(req: trsvc.TranslateRequest, model: TranslatorModel, progress: trsvc.ProgressFn | None = None,
                   cancel: threading.Event | None = None) -> trsvc.TranslateResult:
    progress = progress or (lambda f, s: None)
    t0 = time.monotonic()
    ready, notes = voters(model)
    if len(ready) < MIN_VOTERS:
        raise ProviderError(f"{model.label or model.id} needs at least {MIN_VOTERS} translators "
                            f"({len(ready)} ready). " + "; ".join(notes))
    with Project.open(req.project) as p:
        series = req.series or trsvc._glossary.series_of_project(p)
        submitted = {s.id: s.text_ja for s in p.segments()}
        # the names list is refreshed once, from the real project: a copy would be remembered as another episode
        trsvc._name_glossary(p, req)
    names = "off" if req.names == "off" else "use"
    before = _records(req.project, req.target)
    cast: list[tuple[str, dict[str, dict]]] = []
    result = None
    root = paths.cache_dir()
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vote-", dir=root) as tmp:
        for n, voter in enumerate(ready):
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            label = voter.label or voter.id

            def sub(f: float, stage: str, n=n, label=label) -> None:
                progress((n + f) / len(ready), f"{n + 1}/{len(ready)} {label}: {stage}")
            if voter.kind == "gguf" and (short := memory_shortfall_mib(voter)):
                notes.append(f"{voter.id}: {short / 1024:.1f} GB too little free memory")
                continue
            copy = Path(tmp) / f"{n}.koto"
            with Project.open(req.project) as p:
                p.save_copy(copy)
            session = trsvc.TranslationSession(voter, idle_timeout=None)
            try:
                res = trsvc.translate_project(replace(req, project=copy, model=voter.id, series=series, names=names),
                                              sub, cancel, session)
            except (ProviderError, FileNotFoundError) as exc:
                notes.append(f"{voter.id}: {str(exc).splitlines()[0]}")
                continue
            finally:
                session.close()  # one model in memory at a time
            result = result or res
            cast.append((voter.id, _records(copy, req.target)))
            if not res.translated:
                break  # nothing to translate: the others would find the same
        chosen = _choose(cast, before)
    if result is None or (chosen and len(cast) < MIN_VOTERS):
        raise ProviderError(f"only {len(cast)} translator(s) finished, {MIN_VOTERS} are needed; "
                            "the project is unchanged. " + "; ".join(notes))
    flagged, changed, saved = [], 0, 0
    if chosen:
        with Project.open(req.project) as p, p.edit(f"Translate ({req.target})") as group:
            for sid, rec in chosen.items():
                seg = p.get_segment(sid)
                if trsvc.needs_translation(seg, req.target, True) == "protected":
                    continue  # approved or locked while we were working
                if seg.text_ja != submitted.get(sid):
                    changed += 1
                    continue
                old = seg.snapshot()
                if rec.get("state") == "machine":
                    rec = {**rec, "model": model.id, "at": now()}
                seg.translations[req.target] = rec
                group.update(seg, old)
                saved += 1
                if rec.get("problems"):
                    flagged.append({"id": sid, "ja": seg.text_ja, "text": rec["text"], "problems": rec["problems"]})
    progress(1.0, "done")
    return trsvc.TranslateResult(req.project, req.target, model.id, saved, result.skipped_protected,
                                 result.skipped_current, flagged,
                                 {"kind": "vote", "voters": [v for v, _ in cast], "notes": notes},
                                 round(time.monotonic() - t0, 2), reused=result.reused, changed_during=changed)
