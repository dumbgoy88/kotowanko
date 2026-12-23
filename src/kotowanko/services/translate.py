"""Translation service shared by the GUI and the CLI.

Rules: never send timestamps; never overwrite approved/manual/locked
translations; mark failures visibly; record model, style and source text so
later Japanese edits can mark the translation stale.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..formats.ass import styled_translation, visible_text
from ..japanese.spelling import with_usual_kanji
from ..media.extract import Cancelled
from ..project.store import Project, Segment, now
from ..translate.protect import protect, restore
from ..translate.providers import Endpoint, Item, ProviderError
from ..translate.units import split_translation
from . import glossary as _glossary
from ..translate.server import (CLI_BATCH, ManagedServer, TranslatorModel, endpoint_for, get_model,
                                make_translator)

ProgressFn = Callable[[float, str], None]
MAX_PARALLEL = 3  # hosted requests at a time
PROTECTED_STATES = {"approved", "manual"}


@dataclass
class TranslateRequest:
    project: Path
    target: str = "en"
    model: str | None = None
    style: str = "natural"
    segment_ids: list[str] | None = None
    force: bool = False  # re-translate machine lines that are current (never approved/manual)
    glossary: dict = field(default_factory=dict)
    source_id: str | None = None
    context_lines: int = 20
    sentence_units: bool = True  # translate pieces of one recognised segment together
    names: str = "auto"  # series name glossary: "auto" (refresh, then use) | "use" (as saved) | "off"
    series: str | None = None  # override the series the project belongs to
    include_karaoke: bool = False
    scene: str | None = None  # optional PLaMo context note (who/where), e.g. "drama about two founders"
    idioms: bool = True  # give the translator the meaning of idioms/set phrases found in a line (offline JMdict)
    usual_kanji: bool = True  # local translator reads はんにん as 犯人 (japanese/spelling.py; subtitles unchanged)


@dataclass
class TranslateResult:
    project: Path
    target: str
    model: str
    translated: int
    skipped_protected: int
    skipped_current: int
    flagged: list[dict]
    backend: dict
    elapsed_s: float
    reused: int = 0
    changed_during: int = 0  # results discarded because the Japanese was edited meanwhile

    def to_json(self) -> dict:
        d = dict(self.__dict__)
        d["project"] = str(self.project)
        return d


def needs_translation(seg: Segment, target: str, force: bool) -> str | None:
    """Return a skip reason, or None if the segment should be translated."""
    if not seg.text_ja.strip():
        return "empty"
    if f"translation:{target}" in seg.locks:
        return "protected"
    tr = seg.translations.get(target)
    if isinstance(tr, dict) and tr.get("state") in PROTECTED_STATES:
        return "protected"  # even an intentionally empty manual translation
    if isinstance(tr, dict) and (tr.get("text") or tr.get("cont")):
        if not tr.get("stale") and tr.get("state") in ("machine", "memory") and not tr.get("problems") and not force:
            return "current"
    return None


UNIT_MAX_GAP = 0.8  # seconds: a sentence continuing after a short pause
UNIT_MAX_PIECES = 4


def _continues(prev: Segment, nxt: Segment) -> bool:
    """True if ``prev`` ends mid-sentence (particle/connective) and ``nxt`` follows closely."""
    if not prev.run_id or prev.run_id != nxt.run_id:
        return False
    if float(nxt.start - prev.end) > UNIT_MAX_GAP:
        return False
    text = prev.text_ja.rstrip()
    if not text or text[-1] in "。！？!?…":
        return False
    try:
        from ..japanese.morph import tokenize
        toks = [t for t in tokenize(text) if t.pos1 != "補助記号"]
    except Exception:
        return False
    if not toks:
        return False
    last = toks[-1]
    if last.pos1 == "助詞" and last.pos2 != "終助詞":
        return True  # 僕らのゲームは | 始まった
    if last.pos1 == "接頭辞" or last.cform.startswith(("連用形", "未然形", "連体形", "仮定形")):
        return True  # inflection that cannot end a sentence
    return False


def _units(segs: list[Segment]) -> list[list[Segment]]:
    """Translation units: pieces of one recognised segment, plus sentences that continue
    across recognition segments after a short pause."""
    units: list[list[Segment]] = []
    for s in segs:
        prev = units[-1][-1] if units else None
        # Haas hears 25 s at a time and writes punctuation: a finished sentence is not one unit with the next
        same_raw = (prev is not None and s.raw_segment_id and prev.raw_segment_id == s.raw_segment_id
                    and "raw_span" in s.formatting and "raw_span" in prev.formatting
                    and prev.text_ja.rstrip()[-1:] not in tuple("。！？!?…」』"))
        if prev is not None and len(units[-1]) < UNIT_MAX_PIECES and (same_raw or _continues(prev, s)):
            units[-1].append(s)
        else:
            units.append([s])
    return units


def _history(prev: list[Segment], target: str, keep_untranslated: bool = False,
             redo: set[str] = frozenset()) -> list[tuple[str, str]]:
    """(Japanese, English) for the lines before a chunk. With ``keep_untranslated`` (hosted translators),
    lines without a usable translation, or being retranslated in this run (``redo``), stay in as
    (Japanese, "") so the translator sees the conversation without copying the old draft."""
    pairs = []
    for unit in _units(prev):
        trs = [u.translations.get(target) for u in unit]
        ja = "".join(u.text_ja for u in unit)
        unusable = any(not isinstance(t, dict) or t.get("problems") for t in trs)
        if keep_untranslated:
            unusable = unusable or any(u.id in redo or (t or {}).get("stale") for u, t in zip(unit, trs))
        if unusable:
            if keep_untranslated and ja.strip():
                pairs.append((ja, ""))
            continue
        en = " ".join(t["text"] for t in trs if t.get("text"))
        if en:
            pairs.append((ja, en))
        elif keep_untranslated and ja.strip():
            pairs.append((ja, ""))
    return pairs


class TranslationSession:
    """Owns a translator endpoint; reuse across calls (GUI) or use once (CLI).

    A model Kotowanko started itself is unloaded after ``idle_timeout`` seconds without a
    translation (default: ``idle_hours`` in config.json, 3 h). The next request loads it again.
    """

    def __init__(self, model: TranslatorModel, device: str | None = None,
                 idle_timeout: float | None | bool = True,
                 on_unload: Callable[[str], None] | None = None):
        self.model = model
        self.server: ManagedServer | None = None
        self.endpoint: Endpoint | None = None
        self.backend: dict = {}
        self.device = device
        if idle_timeout is True:
            from .. import paths
            idle_timeout = paths.idle_seconds()
        self.idle_timeout: float | None = idle_timeout or None
        self.on_unload = on_unload
        self.last_used = time.monotonic()
        self._busy = 0
        self._lock = threading.RLock()
        self._closed = threading.Event()
        self._watchdog: threading.Thread | None = None

    @property
    def loaded(self) -> bool:
        return self.server is not None and self.server.alive()

    def ensure(self) -> Endpoint:
        with self._lock:
            self.last_used = time.monotonic()
            if self.endpoint and (self.server is None or self.server.alive()):
                if self.server is not None:
                    self._start_watchdog()  # idle_timeout may have been changed in Settings
                return self.endpoint
            if self.model.kind == "gguf":
                self.server = ManagedServer(self.model, self.device)
                self.endpoint = self.server.start()
                self.backend = {"kind": "managed llama-server", **self.server.info}
                self._start_watchdog()
            elif self.model.kind == "cli":
                from ..translate.hosted import HOSTED, CliEndpoint, split_id
                name, alias = split_id(self.model.id)
                self.endpoint = CliEndpoint(name, alias)
                self.backend = {"kind": "hosted CLI", "service": HOSTED[name], "model": alias or "CLI default"}
            else:
                self.endpoint = endpoint_for(self.model)
                if not self.endpoint.models():
                    raise ProviderError(f"translation endpoint {self.model.url} is not reachable")
                self.backend = {"kind": "external endpoint", "url": self.model.url}
            return self.endpoint

    def begin(self) -> None:
        """Mark the session busy (never unloaded mid-job) and refresh its idle clock."""
        with self._lock:
            self._busy += 1
            self.last_used = time.monotonic()

    def end(self) -> None:
        with self._lock:
            self._busy = max(0, self._busy - 1)
            self.last_used = time.monotonic()

    @contextmanager
    def using(self):
        self.begin()
        try:
            yield self
        finally:
            self.end()

    def idle_for(self) -> float:
        return time.monotonic() - self.last_used

    def unload_if_idle(self, now: float | None = None) -> bool:
        """Stop a model we started when it has been unused for ``idle_timeout``. True if unloaded."""
        with self._lock:
            if self.idle_timeout is None or self._busy or not self.loaded:
                return False
            if (now if now is not None else time.monotonic()) - self.last_used < self.idle_timeout:
                return False
            self._stop_server()
        if self.on_unload:
            self.on_unload(f"Translation model unloaded after {self.idle_timeout / 3600:g} h unused; "
                           "it loads again on the next translation.")
        return True

    def _start_watchdog(self) -> None:
        if self.idle_timeout is None or (self._watchdog and self._watchdog.is_alive()):
            return
        self._closed.clear()
        period = max(1.0, min(60.0, self.idle_timeout / 10))

        def watch() -> None:
            while not self._closed.wait(period):
                if not self.loaded:
                    return
                if self.unload_if_idle():
                    return
        self._watchdog = threading.Thread(target=watch, name="kotowanko-idle-unload", daemon=True)
        self._watchdog.start()

    def _stop_server(self) -> None:
        if self.server:
            self.server.stop()
        self.server = None
        if self.model.kind == "gguf":
            self.endpoint = None

    def close(self) -> None:
        self._closed.set()
        with self._lock:
            self._stop_server()
            self.endpoint = None


def _memory_text(seg: Segment, hit: _glossary.MemoryEntry) -> str | None:
    source = seg.formatting.get("ass_text")
    if not source:
        return hit.text
    # Keep the destination's overrides, never another episode's. If the inline
    # structure differs we need the translator to place the new placeholders.
    dest = protect(source)
    previous = protect(hit.styled or hit.text.replace("\n", r"\N"))
    if len(previous.tokens) == len(dest.tokens):
        text, problems = restore(dest, previous.body)
        if not problems:
            return styled_translation(source, text)
    if not dest.tokens:
        return styled_translation(source, hit.text.replace("\n", " "))
    return None


def translate_project(req: TranslateRequest, progress: ProgressFn | None = None,
                      cancel: threading.Event | None = None,
                      session: TranslationSession | None = None) -> TranslateResult:
    try:
        asked = session.model if session else get_model(req.model)
    except KeyError:
        asked = None  # no translator yet: lines reused from other episodes need none; the rest reports it below
    if asked is not None and asked.kind == "vote":
        from .vote import translate_vote
        return translate_vote(req, asked, progress, cancel)
    progress = progress or (lambda f, s: None)
    t0 = time.monotonic()
    own = session is None
    proj = Project.open(req.project)
    busy = False
    try:
        segs = proj.segments(req.source_id)
        if not req.include_karaoke:
            # karaoke lines, and opening/ending songs found by theme_songs (misheard lyrics, ♪ on export)
            segs = [s for s in segs if s.formatting.get("ass_kind") != "karaoke" and not s.formatting.get("theme_song")]
        wanted = set(req.segment_ids) if req.segment_ids is not None else None
        todo: list[Segment] = []
        series = req.series or _glossary.series_of_project(proj)
        memory = _glossary.translation_memory(series, req.project, req.target) if series else {}
        matches = {}
        skipped_p = skipped_c = 0
        for s in segs:
            if wanted is not None and s.id not in wanted:
                continue
            why = needs_translation(s, req.target, req.force)
            if why == "protected":
                skipped_p += 1
                continue
            if why == "empty":
                continue
            if s.formatting.get("lang") == req.target and why is None:
                todo.append(s)  # already in the target language: passed through below, never "remembered"
                continue
            hit = memory.get(_glossary.memory_key(s.text_ja))
            if hit and (why != "current" or s.translations[req.target]["state"] == "machine"):
                text = _memory_text(s, hit)
                if text:
                    matches[s.id] = _PieceResult(s.id, text, [], 0, memory=hit)
                    continue
            if why == "current":
                skipped_c += 1
            else:
                todo.append(s)
        # keep sentence units whole: a stale piece pulls its (unprotected) machine siblings back in
        todo_ids = {s.id for s in todo}
        for unit in _units(segs):
            if any(u.id in todo_ids for u in unit) and len(unit) > 1:
                for u in unit:
                    if u.id not in todo_ids and needs_translation(u, req.target, True) is None:
                        todo_ids.add(u.id)
        todo = [s for s in segs if s.id in todo_ids and s.id not in matches]
        flagged: list[dict] = []
        changed: list[str] = []
        reused = 0
        # lines already in the target language (English heard in the audio) pass through unchanged
        spoken = [s for s in todo if s.formatting.get("lang") == req.target]
        if spoken:
            todo = [s for s in todo if s.formatting.get("lang") != req.target]
            reused += _save(proj, req, None, [_PieceResult(s.id, s.text_ja, [], 0, kept=True) for s in spoken],
                            {s.id: s.text_ja for s in spoken}, flagged, changed)
        if matches:
            if cancel and cancel.is_set():
                raise Cancelled()
            submitted = {s.id: s.text_ja for s in segs if s.id in matches}
            reused = _save(proj, req, None, matches.values(), submitted, flagged, changed)
            for s in segs:
                if s.id in matches:
                    s.translations = proj.get_segment(s.id).translations
        if not todo:
            label = "memory" if reused else (session.model.id if session else req.model or "none")
            return TranslateResult(req.project, req.target, label, reused, skipped_p, skipped_c, [],
                                   {}, round(time.monotonic() - t0, 2), reused=reused, changed_during=len(changed))
        model = session.model if session else get_model(req.model)
        session = session or TranslationSession(model)
        name_entries, name_series = _name_glossary(proj, req)
        drop_honorifics = bool(name_entries) and _glossary.load(name_series).options.get("honorifics") == "drop"
        hosted = model.kind == "cli"
        progress(0.0, f"sending lines to {model.label or model.id}" if hosted else "loading translation model")
        session.begin()
        busy = True
        ep = session.ensure()
        extra = {}
        if hosted:
            from .review import show_info
            ep.cancel = cancel
            extra["show"] = show_info(req.series or _glossary.series_of_project(proj))
        translator = make_translator(model, ep, req.target, req.style, req.glossary,
                                     history_pairs=req.context_lines, context=req.scene, **extra)
        # PLaMo copies glossary wording verbatim ("goddamn idiot; moron"), so idiom meanings only go to
        # instruction-following translators; for PLaMo they are used by the review pass (services/review.py)
        use_hints = req.idioms and req.target == "en" and model.format != "plamo"
        index = {s.id: i for i, s in enumerate(segs)}
        done = 0
        # group consecutive lines so each chunk carries neighbouring context
        chunks: list[list[Segment]] = []
        chunk_max = CLI_BATCH if hosted else 24
        for s in todo:
            if chunks and index[s.id] == index[chunks[-1][-1].id] + 1 and len(chunks[-1]) < chunk_max:
                chunks[-1].append(s)
            else:
                chunks.append([s])
        redo = {s.id for s in todo} if hosted else set()
        unit_terms: dict[str, list[tuple[str, str]]] = {}  # unit id -> glossary names given with it

        def prepare(chunk: list[Segment]):
            first, last = index[chunk[0].id], index[chunk[-1].id]
            history = _history(segs[max(0, first - req.context_lines):first], req.target, hosted, redo)
            following = [s.text_ja for s in segs[last + 1:last + 1 + (8 if hosted else 3)]]
            units = _units(chunk) if req.sentence_units else [[s] for s in chunk]
            items = []
            for u in units:
                text = "".join(s.text_ja for s in u)
                # Both providers protect inline formatting before constructing their prompts.
                tagged = u[0].formatting.get("ass_text")
                terms = _glossary.terms_for_line(name_entries, text) if name_entries else []
                if tagged and visible_text(tagged) == text:
                    body = tagged
                elif req.usual_kanji and not hosted:
                    body = with_usual_kanji(text, tuple(src for src, _ in terms))
                else:
                    body = text
                unit_terms[u[0].id] = terms
                items.append(Item(u[0].id, body, u[0].speaker, terms,
                                  idiom_hints(text, terms) if use_hints else []))
            return items, history, following, {u[0].id: u for u in units}, {s.id: s.text_ja for s in chunk}

        if hosted:
            done = _translate_parallel(proj, req, model, translator, [(c, prepare(c)) for c in chunks],
                                       len(todo), progress, cancel, flagged, changed, unit_terms, drop_honorifics)
        for chunk in chunks if not hosted else []:
            items, history, following, by_unit, submitted = prepare(chunk)
            base = done

            def sub(f, stage, base=base, n=len(chunk)):
                progress((base + f * n) / len(todo), stage)

            try:
                results = translator.translate(items, history, following, sub, cancel)
            except Cancelled as exc:
                _save(proj, req, model, _spread(getattr(exc, "partial", []), by_unit, unit_terms, drop_honorifics),
                      submitted, flagged, changed)
                raise
            done += _save(proj, req, model, _spread(results, by_unit, unit_terms, drop_honorifics), submitted,
                          flagged, changed)
        progress(1.0, "done")
        return TranslateResult(req.project, req.target, model.id, done + reused, skipped_p, skipped_c, flagged,
                               session.backend, round(time.monotonic() - t0, 2), reused=reused, changed_during=len(changed))
    finally:
        proj.close()
        if busy:
            session.end()
        if own and session:
            session.close()


def _translate_parallel(proj, req, model, translator, jobs, total, progress, cancel, flagged, changed,
                        unit_terms=None, drop_honorifics=False) -> int:
    """Hosted translators: every request is a slow CLI run, so send up to MAX_PARALLEL chunks at once.
    Each chunk's context is the Japanese around it (plus English that is not being redone); finished
    chunks are saved as they come back, and a failure or cancel still keeps the chunks that finished."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    done, error = 0, None
    with ThreadPoolExecutor(max_workers=max(1, min(MAX_PARALLEL, len(jobs)))) as pool:
        futures = {pool.submit(translator.translate, items, history, following, None, cancel): (by_unit, submitted)
                   for _chunk, (items, history, following, by_unit, submitted) in jobs}
        for fut in as_completed(futures):
            by_unit, submitted = futures[fut]
            try:
                results = fut.result()
            except Cancelled as exc:
                results, error = getattr(exc, "partial", []), error or exc
            except Exception as exc:  # keep what the other requests return; report the first failure
                results, error = [], error or exc
                for f in futures:
                    f.cancel()
            done += _save(proj, req, model, _spread(results, by_unit, unit_terms, drop_honorifics), submitted,
                          flagged, changed)
            progress(min(1.0, done / max(1, total)), f"translating with {model.label or model.id}")
    if error is not None:
        raise error
    return done


def idiom_hints(text: str, terms: list[tuple[str, str]] = ()) -> list[tuple[str, str]]:
    """(words in the line, meaning) for idioms and set phrases; names already in ``terms`` win."""
    from ..japanese import idioms
    try:
        found = idioms.find(text)
    except Exception:  # hints are optional: a broken dictionary must never block translation
        return []
    named = [a for a, _ in terms]
    return [(h.surface, h.meaning) for h in found if not any(h.surface in n or n in h.surface for n in named)]


def _name_glossary(proj: Project, req: TranslateRequest) -> tuple[list, str | None]:
    """Enabled series-glossary entries for this translation (refreshed from all episodes in "auto")."""
    if req.names == "off" or req.target != "en":
        return [], None
    series = req.series or _glossary.series_of_project(proj)
    if not series:
        return [], None
    try:
        g = _glossary.build(series, [Path(req.project)]) if req.names == "auto" else _glossary.load(series)
    except Exception as exc:  # a broken dictionary must never block translation
        import sys
        print(f"kotowanko: name glossary skipped ({exc})", file=sys.stderr)
        return [e for e in _glossary.load(series).enabled() if e.kind == "term"], series
    return g.enabled(), series


@dataclass
class _PieceResult:
    id: str
    text: str
    problems: list
    attempts: int
    cont: bool = False
    unit: list | None = None
    unit_text: str | None = None
    memory: _glossary.MemoryEntry | None = None
    kept: bool = False  # the line already is in the target language (English heard in the audio)


def _spread(results, by_unit: dict[str, list[Segment]], unit_terms: dict | None = None,
            drop_honorifics: bool = False) -> list[_PieceResult]:
    """Distribute each unit translation over its pieces (by duration), after putting back glossary names the
    translator romanised instead (PLaMo ignores the glossary now and then: ネコ → "Neko" for Kitty)."""
    out: list[_PieceResult] = []
    for r in results:
        terms = (unit_terms or {}).get(r.id)
        if terms and r.text:
            r.text = _glossary.enforce_names(r.text, terms, drop_honorifics)
        unit = by_unit.get(r.id, [])
        if len(unit) <= 1:
            out.append(_PieceResult(r.id, r.text, r.problems, r.attempts))
            continue
        parts = split_translation(r.text, [max(0.1, float(s.duration)) for s in unit])
        ids = [s.id for s in unit]
        for s, part in zip(unit, parts):
            out.append(_PieceResult(s.id, part or "", r.problems, r.attempts, cont=part is None,
                                    unit=ids, unit_text=r.text))
    return out


def _save(proj: Project, req: TranslateRequest, model: TranslatorModel | None, results, submitted: dict,
          flagged: list, changed: list) -> int:
    saved = 0
    if not results:
        return 0
    with proj.edit(f"Translate ({req.target})") as g:
        for r in results:
            seg = proj.get_segment(r.id)
            if needs_translation(seg, req.target, True) == "protected":
                continue  # became protected while we were working
            if seg.text_ja != submitted.get(r.id):
                changed.append(r.id)  # Japanese edited meanwhile: the result is for old text
                continue
            before = seg.snapshot()
            seg.translations[req.target] = {
                "text": r.text, "stale": False,
                "source_text": seg.text_ja, "problems": r.problems, "attempts": r.attempts,
                "at": now(),
            }
            if r.kept:
                seg.translations[req.target].update(state="kept", model="as spoken (already English)")
            elif r.memory:
                seg.translations[req.target].update(state="memory", source_project=str(r.memory.project),
                                                    source_segment=r.memory.segment)
            else:
                seg.translations[req.target].update(state="machine", model=model.id,
                                                    style=req.style if model.format != "plamo" else "natural")
            if r.unit:
                seg.translations[req.target].update(cont=r.cont, unit=r.unit, unit_text=r.unit_text)
            g.update(seg, before)
            saved += 1
            if r.problems:
                flagged.append({"id": r.id, "ja": seg.text_ja, "text": r.text, "problems": r.problems})
    return saved


def set_manual_translation(project: Project, seg_id: str, target: str, text: str) -> Segment:
    with project.edit(f"Edit translation ({target})") as g:
        seg = project.get_segment(seg_id)
        if f"translation:{target}" in seg.locks:
            from ..project.store import ProjectError
            raise ProjectError("this translation is locked")
        before = seg.snapshot()
        old = seg.translations.get(target) or {}
        seg.translations[target] = {**old, "text": text, "state": "manual", "stale": False,
                                    "source_text": seg.text_ja, "problems": [], "at": now()}
        g.update(seg, before)
        return seg


def approve_translation(project: Project, seg_id: str, target: str) -> Segment:
    with project.edit(f"Approve translation ({target})") as g:
        seg = project.get_segment(seg_id)
        tr = seg.translations.get(target)
        if not tr or not tr.get("text"):
            from ..project.store import ProjectError
            raise ProjectError("nothing to approve")
        before = seg.snapshot()
        tr.update(state="approved", stale=False, source_text=seg.text_ja)
        g.update(seg, before)
        return seg
