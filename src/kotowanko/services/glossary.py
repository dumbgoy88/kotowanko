"""Series name glossary: built automatically from every episode's Japanese, editable by the user.

One JSON file per series in ``$XDG_DATA_HOME/kotowanko/glossaries/`` (never next to the media).
Auto entries are recomputed on every build; entries the user set (``origin: "user"``) are never
changed by a build. The translator receives only the enabled entries that occur in each line.

English spellings, in order of preference:
1. what the user typed;
2. the spelling the translator already used for this name in context (majority over all
   episodes, matched to the reading so an unrelated word is never picked);
3. a subtitle-style romanisation of the reading, only when the reading is trustworthy
   (katakana written name, or a dictionary person name).
Otherwise the entry has no English yet and stays disabled until someone fills it in.
"""

from __future__ import annotations

import functools
import json
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .. import paths
from ..project.store import Project, now

VERSION = 1

_BRACKETS = re.compile(r"\[[^\]]*\]|\([^)]*\)|【[^】]*】|（[^）]*）")
_EPISODE = re.compile(r"(?:\s+[-–—]\s*\d{1,4}(?:v\d)?\b.*$)|(?:\bS\d{1,2}\s*E\d{1,4}\b.*$)|(?:第\s*\d+\s*[話回].*$)"
                      r"|(?:(?:^|\s+)(?:Ep?|Episode)\.?\s*\d{1,4}\b.*$)|(?:\s+#\d{1,4}\b.*$)", re.I)

_NUMBER_TITLE = re.compile(r"\s+\d{1,4}(?:v\d)?\s+[-–—]\s+\D.*$")
_VOLUME = re.compile(r"\s+(?:DVD|BD|Blu-?ray|Vol(?:ume)?|Disc|Disk)\.?\s*\d{1,3}\s*$", re.I)


def series_from_filename(path: str | Path) -> str:
    """``[Group] Trillion Game - 01 (1080p).mkv`` → ``Trillion Game``; falls back to the folder."""
    p = Path(path)
    stem = _BRACKETS.sub(" ", p.stem)
    stem = re.sub(r"[._]+", " ", stem)
    stem = _NUMBER_TITLE.sub("", stem)  # "Show 03 - Episode Title"
    stem = _EPISODE.sub("", stem)
    stem = _VOLUME.sub("", stem)  # "Show DVD05", "Show Vol.2": every disc is the same series
    stem = re.sub(r"\s+\d{1,4}\s*$", "", stem)  # "Show 03"
    stem = re.sub(r"\s+", " ", stem).strip(" -–—")
    if stem and not re.fullmatch(r"(?:(?:ep?|episode|#)\s*)?\d+", stem, re.I):
        return stem
    folder = p.parent
    if re.fullmatch(r"(?:season|series|s)\s*\d+|シーズン\s*\d+|第\s*\d+\s*期", folder.name.strip(), re.I):
        folder = folder.parent
    return re.sub(r"\s+", " ", _BRACKETS.sub(" ", folder.name)).strip() or "untitled"


def series_of_project(project: Project) -> str | None:
    s = project.get_meta("series")
    if s:
        return str(s)
    sources = project.sources()
    if sources:
        return series_from_filename(sources[0]["path"])
    return None


def set_series(project: Project, series: str | None) -> None:
    project.set_meta("series", series or "")


def slug(series: str) -> str:
    s = unicodedata.normalize("NFKC", series).strip().lower()
    s = re.sub(r"[^\w]+", "-", s, flags=re.UNICODE).strip("-")
    return s[:80] or "untitled"


def glossary_dir() -> Path:
    return paths.data_dir() / "glossaries"


def glossary_path(series: str) -> Path:
    return glossary_dir() / f"{slug(series)}.json"


@dataclass
class Entry:
    source: str
    target: str = ""
    kind: str = "person"
    reading: str = ""
    confidence: str = "low"  # heuristic label: high / medium / low
    reason: str = ""
    enabled: bool = False
    origin: str = "auto"  # auto | online (looked up, then kept like yours) | user
    count: int = 0
    episodes: int = 0
    english: dict = field(default_factory=dict)  # spelling → times the translator used it
    examples: list = field(default_factory=list)
    ref: str = ""  # where an online entry came from (URL)
    role: str = ""  # online: MAIN / SUPPORTING / BACKGROUND
    gender: str = ""  # online: as the cast list gives it (Female, Male…); for pronouns in the review pass only
    alias_of: str = ""  # yours: a misheard spelling of this cast name (translated as it, never a hotword)

    @classmethod
    def from_json(cls, d: dict) -> "Entry":
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        return cls(**known)


@dataclass
class Glossary:
    series: str
    entries: list[Entry] = field(default_factory=list)
    updated: str = ""
    projects: list = field(default_factory=list)
    options: dict = field(default_factory=dict)  # romanize_kanji: bool; honorifics: "keep" | "drop"
    online: dict = field(default_factory=dict)  # last cast lookup: source, id, title, url, fetched

    def get(self, source: str) -> Entry | None:
        return next((e for e in self.entries if e.source == source), None)

    def enabled(self) -> list[Entry]:
        return [e for e in self.entries if e.enabled and e.target]

    def to_json(self) -> dict:
        return {"version": VERSION, "series": self.series, "updated": self.updated, "projects": self.projects,
                "options": self.options, "online": self.online, "entries": [asdict(e) for e in self.entries]}


def load(series: str) -> Glossary:
    p = glossary_path(series)
    if not p.is_file():
        return Glossary(series)
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return Glossary(series)
    return Glossary(d.get("series", series), [Entry.from_json(e) for e in d.get("entries", [])],
                    d.get("updated", ""), d.get("projects", []), d.get("options", {}) or {}, d.get("online", {}) or {})


def save(g: Glossary) -> Path:
    p = glossary_path(g.series)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(g.to_json(), ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(p)
    return p


def series_projects(series: str, extra: list[Path] | None = None) -> list[Path]:
    """Projects of this series in the projects folder, plus any given explicitly."""
    found: dict[str, Path] = {}
    for p in [*(extra or [])]:
        found[str(Path(p).resolve())] = Path(p).resolve()
    d = paths.projects_dir()
    if d.is_dir():
        for f in sorted(d.glob("*.koto")):
            key = str(f.resolve())
            if key in found:
                continue
            try:
                with Project.open(f) as proj:
                    if series_of_project(proj) == series:
                        found[key] = f.resolve()
            except Exception:  # unreadable or foreign file: skip
                continue
    return list(found.values())


def distinct_episodes(projects: list[Path]) -> list[Path]:
    """One project per episode: several projects of the same media file (re-runs, tests, copies) would
    count every name once per copy (84 sightings of a misheard name were 21 sightings × 4 projects).
    The most recently changed translated project of each file stands for it (its English is evidence)."""
    newest: dict[str, tuple[tuple, Path]] = {}
    for path in projects:
        key = str(path)
        try:
            with Project.open(path) as proj:
                src = proj.sources()
                if src and any(r["status"] == "done" for r in proj.runs()):  # recognised media, not pasted text
                    key = src[0]["fingerprint"] or key
                translated = any(_segment_english(s, "en") for s in proj.segments())
            rank = (translated, Path(path).stat().st_mtime)
        except Exception:
            continue
        if key not in newest or rank > newest[key][0]:
            newest[key] = (rank, Path(path))
    order = {str(p): i for i, p in enumerate(projects)}
    return sorted((p for _m, p in newest.values()), key=lambda p: order.get(str(p), 0))


def _segment_english(seg, target: str) -> str:
    tr = seg.translations.get(target) if isinstance(seg.translations, dict) else None
    if not isinstance(tr, dict):
        return ""
    return tr.get("unit_text") or tr.get("text") or ""


def build(series: str, projects: list[Path] | None = None, target: str = "en", save_result: bool = True,
          romanize_kanji: bool | None = None) -> Glossary:
    """Recompute the auto entries from all episodes of the series; user and online entries stay untouched.

    ``romanize_kanji`` (saved per series; default off): give kanji names without any English their
    romanised dictionary reading. Off by default because readings are guesses (岳 → "Takeshi" where
    the dialogue says Gaku); when the translator already rendered such a name's lines without that
    reading, the guess is shown but stays switched off.
    """
    from ..japanese import dictionary, names as N

    old = load(series)
    # projects used before stay in (custom locations too); ones that no longer exist are reported below
    remembered = [Path(p) for p in old.projects if Path(p).exists()]
    missing = [p for p in old.projects if not Path(p).exists()]
    projects = series_projects(series, [*(projects or []), *remembered])
    per_episode: list[tuple[list[str], list[tuple[str, str]]]] = []
    for path in distinct_episodes(projects):
        with Project.open(path) as proj:
            segs = proj.segments()
            per_episode.append(([s.text_ja for s in segs], [(s.text_ja, _segment_english(s, target)) for s in segs]))
    found: dict[str, N.Candidate] = {}
    episodes: Counter = Counter()
    for lines, _ in per_episode:
        for s, c in N.extract(lines).items():
            episodes[s] += 1
            if s in found:
                found[s].merge(c)
            else:
                found[s] = c
    for c in found.values():
        c.reading = c.readings.most_common(1)[0][0] if c.readings else c.reading

    if romanize_kanji is None:
        romanize_kanji = bool(old.options.get("romanize_kanji", False))
    use_names = romanize_kanji and dictionary.available()[0]
    user = {e.source: e for e in old.entries if e.origin in ("user", "online")}
    entries: list[Entry] = list(user.values())
    for e in entries:  # keep counts current for display
        if e.source in found:
            e.count, e.episodes = found[e.source].count, episodes[e.source]
    for s, c in found.items():
        if s in user or N.not_a_name(s):
            continue
        conf, reason = N.classify(c, episodes[s])
        hold = N.suggest_only(c, episodes[s])
        if c.kind == "place" and not c.honorific and not c.unknown:
            continue  # well-known places (日本, フランス): the translator already knows them
        if use_names and c.kind == "person" and any("一" <= ch <= "鿿" for ch in s):
            c.reading = dictionary.name_reading(s) or c.reading
        romaji = N.romanize_name(c.reading) if c.reading else ""
        english: Counter = Counter()
        translated_lines = 0
        if romaji or s.isascii():
            for lines, pairs in per_episode:
                for ja, en in pairs:
                    if en and s in ja and N.count_at_boundaries(ja, s):
                        translated_lines += 1
                        if s.isascii():
                            if re.search(rf"\b{re.escape(s)}\b", en, re.I):
                                english[s] += 1
                            continue
                        m = N.best_mention(romaji, en)
                        if m:
                            english[m] += 1
        target_text, why_target = "", ""
        if english:
            top, n = english.most_common(1)[0]
            if n > sum(english.values()) / 2:  # strict majority; a tie falls back below
                target_text, why_target = top, f"translator used it {n}×"
        if not target_text and romaji and c.kind == "person" and N.is_kana_name(s):
            # kanji readings are guesses (岳: Gaku or Takeshi), so only kana-written names are romanised
            target_text, why_target = romaji, "romanised reading"
        guess_blocked = False
        if not target_text and romanize_kanji and romaji and c.kind == "person":
            target_text = romaji
            if translated_lines:  # the translator rendered these lines and never used this reading
                guess_blocked = True
                why_target = f"reading guess, but the translator never wrote it in {translated_lines} line(s)"
            else:
                why_target = "romanised reading (guess)"
        if conf == "low" and not english:
            continue  # one-off noise; keeps the list reviewable
        enabled = bool(target_text) and conf in ("high", "medium") and not guess_blocked and not hold
        entries.append(Entry(source=s, target=target_text, kind=c.kind, reading=c.reading, confidence=conf,
                             reason=reason + (f"; English: {why_target}" if why_target else "; no English yet")
                             + (f"; off until you check it ({hold})" if hold and target_text else ""),
                             enabled=enabled, origin="auto", count=c.count, episodes=episodes[s],
                             english=dict(english.most_common(5)), examples=c.examples[:2]))
    # names learned from episodes whose projects were deleted are kept as they were
    if missing:
        have = {e.source for e in entries}
        entries.extend(e for e in old.entries if e.origin == "auto" and e.source not in have)
    # an auto entry the user switched off stays off across rebuilds
    off = {e.source for e in old.entries if e.origin == "auto" and e.reason.startswith("[off]")}
    for e in entries:
        if e.source in off:
            e.enabled = False
            e.reason = "[off] " + e.reason
    rank = {"user": -2, "online": -1, "high": 0, "medium": 1, "low": 2}
    entries.sort(key=lambda e: (e.origin != "user", rank.get(e.confidence, 3), -e.count, e.source))
    options = dict(old.options, romanize_kanji=romanize_kanji)
    g = Glossary(series, entries, now(), [str(p) for p in projects] + [p for p in missing], options, old.online)
    if save_result:
        save(g)
    return g


def apply_online(series: str, entries: list[Entry], info: dict) -> Glossary:
    """Replace the series' online entries with a new lookup. Your own entries always win."""
    g = load(series)
    mine = {e.source for e in g.entries if e.origin == "user"}
    fresh = {e.source: e for e in entries if e.source not in mine}
    kept = [e for e in g.entries if e.origin != "online" and e.source not in fresh]
    counts = {e.source: (e.count, e.episodes) for e in g.entries}
    for e in fresh.values():
        e.count, e.episodes = counts.get(e.source, (0, 0))
    g.entries = [*[e for e in kept if e.origin == "user"], *fresh.values(), *[e for e in kept if e.origin != "user"]]
    g.online = dict(info, fetched=now())
    g.updated = now()
    save(g)
    return g


def set_option(series: str, key: str, value) -> Glossary:
    g = load(series)
    g.options[key] = value
    save(g)
    return g


def set_entry(series: str, source: str, target: str, kind: str = "person") -> Entry:
    g = load(series)
    e = g.get(source)
    if e is None:
        e = Entry(source=source)
        g.entries.insert(0, e)
    e.target, e.kind, e.origin, e.enabled = target, kind, "user", True
    e.confidence, e.reason = "user", "set by you"
    e.reading = e.reading or _reading(source)
    g.updated = now()
    save(g)
    return e


def accept_alias(series: str, source: str, target: str, cast: str) -> Entry:
    """A misheard spelling of a cast name becomes yours: the translator writes the cast name for it, but it is
    never a recognition hotword (that would pull recognition towards the misspelling)."""
    e = set_entry(series, source, target)
    g = load(series)
    e = g.get(source)
    e.alias_of, e.reason = cast, f"misheard form of {cast}; set by you"
    save(g)
    return e


def set_enabled(series: str, source: str, enabled: bool) -> Entry:
    g = load(series)
    e = g.get(source)
    if e is None:
        raise KeyError(f"{source!r} is not in the {series} glossary")
    e.enabled = enabled
    if e.origin == "auto":
        e.reason = ("" if enabled else "[off] ") + e.reason.removeprefix("[off] ")
    g.updated = now()
    save(g)
    return e


def remove_entry(series: str, source: str) -> bool:
    g = load(series)
    before = len(g.entries)
    g.entries = [e for e in g.entries if e.source != source]
    if len(g.entries) != before:
        save(g)
        return True
    return False


def terms_for_line(entries: list[Entry], line: str, tokens=None) -> list[tuple[str, str]]:
    """Enabled entries that occur in ``line`` at token boundaries; longer names win over their parts."""
    from ..japanese import morph

    folded = fold_kana(line)
    hits = [e for e in entries if e.source and any(sp in folded for sp in _spellings(e))]
    if not hits:
        return []
    if tokens is None:
        try:
            tokens = morph.tokenize(line) if any(e.kind != "term" for e in hits) else []
        except morph.MorphUnavailable:
            tokens = []
    taken: list[tuple[int, int]] = []
    out: list[tuple[str, str]] = []
    starts = {t.offset for t in tokens if t.offset >= 0}
    ends = {t.offset + len(t.surface) for t in tokens if t.offset >= 0}
    for e in sorted(hits, key=lambda e: -len(e.source)):
        spans = []
        for sp in _spellings(e):
            pos = folded.find(sp)
            while pos >= 0:
                end = pos + len(sp)
                if ((e.kind == "term" or (pos in starts and end in ends)  # 学 inside 大学 is not an occurrence
                     or _kana_boundary(line, pos, end))
                        and (line[pos:end] == e.source or _variant_ok(line, end, sp))):
                    spans.append((pos, end))
                pos = folded.find(sp, pos + 1)
        if not spans:
            continue
        if all(any(a >= ta and b <= tb for ta, tb in taken) for a, b in spans):
            continue  # every occurrence is inside a longer name already given
        taken.extend(spans)
        a, b = min(spans)
        out.append((line[a:b], e.target))  # as written in this line: ねこたろう → Nekotaro
    return out


_O_U_ROW = set("オコゴソゾトドノホボポモヨョロヲウクグスズツヅヌフブプムユュルゥォ")
_E_ROW = set("エケゲセゼテデネヘベペメレェ")


def fold_kana(text: str) -> str:
    """Spelling-insensitive form, one character per character (offsets stay valid): hiragana → katakana,
    and a long-vowel bar written as the vowel (ゴロー = ごろう, センセー = せんせい)."""
    from ..japanese.romaji import to_katakana

    k = to_katakana(text)
    out = []
    for i, c in enumerate(k):
        if c == "ー" and i and k[i - 1] in _O_U_ROW:
            c = "ウ"
        elif c == "ー" and i and k[i - 1] in _E_ROW:
            c = "イ"
        out.append(c)
    return "".join(out)


def _kana_boundary(line: str, pos: int, end: int) -> bool:
    """A name written in hiragana inside a hiragana run (ぜんぶろこちゃんが) is cut apart by the analyser
    (ろ|こち|ゃん…); written in katakana (ぜんぶロコちゃんが) the same line splits at the name. Only for a
    name followed by an honorific that comes out as one token not glued to a prefix, so a word that merely
    contains the sound (おさかなちゃん → かな) is not one."""
    from ..japanese import morph
    from ..japanese.romaji import HONORIFICS, to_katakana

    piece = line[pos:end]
    if not piece or not all("\u3041" <= c <= "\u309f" for c in piece):
        return False
    if not any(line.startswith(h, end) for h in HONORIFICS):
        return False
    try:
        tokens = morph.tokenize(line[:pos] + to_katakana(piece) + line[end:])
    except morph.MorphUnavailable:
        return False
    for i, t in enumerate(tokens):
        if t.offset == pos and t.offset + len(t.surface) == end:
            return not (i and tokens[i - 1].pos1 == "接頭辞")  # お|さ|カナ: glued to a prefix, a word (さかな)
    return False


_EN_HONORIFIC = r"(?:-(?:san|kun|chan|sama|senpai|sensei|dono|tan))"


def enforce_names(english: str, terms: list[tuple[str, str]], drop_honorifics: bool = False) -> str:
    """Put a glossary name back where the translator wrote its romanised reading instead (たいしょう with
    Boss given → "Taisho-kun" → "Boss"). A name localised into English (the entry is not the reading: ロコ →
    Laura) also loses an attached Japanese honorific, as in localised releases ("Laura-chan" → "Laura").
    A name kept as its reading (ネコタロウ → Nekotaro) keeps honorifics unless ``drop_honorifics`` (the series
    option ``honorifics: drop``). Heuristic: a romanised word is replaced only when it spells the reading
    closely (similarity ≥ 0.8)."""
    from ..japanese import names as N
    from ..japanese.romaji import to_katakana

    for source, target in terms:
        if not target or not english:
            continue
        reading = to_katakana(source) if N.is_kana_name(source) else _reading(source)
        romaji = N.romanize_name(fold_kana(reading)) if reading else ""
        localised = not romaji or N.similarity(romaji, target) < 0.67
        if romaji and localised and not re.search(rf"\b{re.escape(target)}\b", english, re.I):
            m = N.best_mention(romaji, english, threshold=0.8)
            if m and m.lower() != target.lower():
                english = re.sub(rf"\b{re.escape(m)}\b", target, english)
        if localised or drop_honorifics:
            english = re.sub(rf"\b({re.escape(target)}){_EN_HONORIFIC}\b", r"\1", english, flags=re.I)
    return english


def _variant_ok(line: str, end: int, spelling: str) -> bool:
    """A name written differently from the entry (かな for カナ) counts only when it is long enough to be
    unlikely as an ordinary word, or an honorific follows: the particle かな is not the name カナ."""
    from ..japanese.romaji import HONORIFICS

    return len(spelling) >= 4 or any(line.startswith(h, end) for h in HONORIFICS)


def _spellings(e: Entry) -> set[str]:
    """How a name may be written in recognised text. The reading counts only for names someone confirmed
    (yours or looked up): an automatic kanji reading is a guess and could match an unrelated word."""
    found = {fold_kana(e.source)}
    if e.origin in ("user", "online"):
        found.add(fold_kana(e.reading or _reading(e.source)))  # entries saved before readings were kept
    return {x for x in found if x}


@functools.lru_cache(maxsize=512)
def _reading(source: str) -> str:
    """Katakana reading of a name you typed (ネコ太郎 → ネコタロウ); empty when the analyser is missing."""
    from ..japanese import morph

    try:
        tokens = morph.tokenize(source)
    except morph.MorphUnavailable:
        return ""
    if not tokens or any(not t.kana for t in tokens):
        return ""
    return "".join(t.kana for t in tokens)


@dataclass(frozen=True)
class MemoryEntry:
    text: str
    project: Path
    segment: str
    approved: bool
    styled: str | None = None


def memory_key(text: str) -> str:
    """Exact Japanese match ignoring spacing, width and punctuation."""
    return "".join(c for c in unicodedata.normalize("NFKC", text)
                   if not c.isspace() and not unicodedata.category(c).startswith("P"))


def translation_memory(series: str, current: Path, target: str) -> dict[str, MemoryEntry]:
    """Prefer approved over manual. Ties go to the current project, then project order."""
    from ..formats.ass import visible_text

    memory: dict[str, MemoryEntry] = {}
    for path in series_projects(series, [current]):
        with Project.open(path) as project:
            for seg in project.segments():
                tr = seg.translations.get(target)
                if not isinstance(tr, dict) or tr.get("state") not in ("approved", "manual"):
                    continue
                if tr.get("stale") or tr.get("source_text", seg.text_ja) != seg.text_ja:
                    continue
                text = tr.get("text") or ""
                styled = text if seg.formatting.get("ass_kind") else None
                if styled:
                    text = visible_text(text)
                key = memory_key(seg.text_ja)
                approved = tr["state"] == "approved"
                if not key or not text.strip() or (key in memory and (memory[key].approved or not approved)):
                    continue
                memory[key] = MemoryEntry(text, path, seg.id, approved, styled)
    return memory


@dataclass
class Suggestion:
    source: str  # as recognition wrote it (an automatic entry)
    target: str  # the cast name's English
    cast: str  # the cast entry it sounds like
    score: float  # kana similarity, 0–1 (heuristic)
    count: int


def _kana_similarity(a: str, b: str) -> float:
    import difflib
    a, b = fold_kana(a).replace("ー", ""), fold_kana(b).replace("ー", "")
    if not a or not b:
        return 0.0
    m = difflib.SequenceMatcher(None, a, b, autojunk=False)
    edits = max(len(a), len(b)) - sum(k.size for k in m.get_matching_blocks())
    return 1.0 - edits / max(len(a), len(b))


def suggest_cast_names(series: str, threshold: float = 2 / 3, margin: float = 0.2) -> list[Suggestion]:
    """Automatic entries that sound like a looked-up cast name (クロカネくん → Kurogane): recognition misheard the
    name. Suggestions only, for you to accept: on eight anime episodes a close variant of this rule was right 88%
    of the time against the English references and found 46% of the mentions (heuristic). On the audit's name
    lists this one made 22 suggestions, all pointing at the right character (judged). Needs the cast lookup."""
    g = load(series)
    cast = [e for e in g.entries if e.origin in ("online", "user") and e.kind == "person" and e.target and e.enabled]
    if not cast:
        return []
    readings = {e.source: e.reading or (e.source if _is_kana(e.source) else _reading(e.source)) for e in cast}
    known = {e.source for e in cast}
    out = []
    for e in g.entries:
        if e.origin != "auto" or e.kind != "person" or e.source in known:
            continue
        heard = e.reading or (e.source if _is_kana(e.source) else _reading(e.source))
        if len(fold_kana(heard).replace("ー", "")) < 2:
            continue
        scored = sorted(((_kana_similarity(heard, readings[c.source]), c) for c in cast if readings[c.source]),
                        key=lambda x: -x[0])
        if not scored or scored[0][0] < threshold:
            continue
        best, top = scored[0]
        rival = next((s for s, c in scored[1:] if c.target != top.target), 0.0)
        if best - rival < margin or e.target == top.target:
            continue
        out.append(Suggestion(e.source, top.target, top.source, round(best, 2), e.count))
    return sorted(out, key=lambda s: (-s.count, -s.score))


def _is_kana(text: str) -> bool:
    from ..japanese.romaji import is_kana
    return is_kana(text)
