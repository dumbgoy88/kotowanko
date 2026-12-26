"""Export service shared by the GUI and the CLI."""

from __future__ import annotations

import base64
import os
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from ..formats.ass import parse_ass, replace_event_text, styled_translation, visible_text
from ..formats.srt import neutralize, parse_srt, write_srt
from ..formats.txt import write_txt
from ..project.store import Project, ProjectError, Segment
from ..timebase import to_milliseconds

FORMATS = ("srt", "txt", "ass", "vtt", "lrc")
TIMED = ("srt", "ass", "vtt", "lrc")
ASS_LAYOUTS = ("top", "stacked")  # second language at the top of the picture, or stacked above the first


@dataclass
class ExportResult:
    path: Path
    format: str
    language: str
    events: int
    verified: bool
    detail: str = ""

    def to_json(self) -> dict:
        d = dict(self.__dict__)
        d["path"] = str(self.path)
        return d


def _text_for(seg: Segment, language: str, project: Project | None = None) -> str:
    if language == "ja":
        return seg.text_ja
    if language in ("romaji", "hiragana", "katakana", "furigana"):
        from . import romanize as rz
        if language == "furigana":
            return rz.furigana_text(seg.text_ja, seg.reading_overrides)
        if language == "romaji":
            return rz.segment_romaji(seg, rz.options_from(project))
        return rz.kana_text(seg.text_ja, language, seg.reading_overrides)
    tr = seg.translations.get(language) or {}
    text = tr.get("text", "") if isinstance(tr, dict) else str(tr)
    if seg.formatting.get("lang") == language and (not text or (isinstance(tr, dict) and tr.get("state") == "kept")):
        return seg.text_ja  # already sung or said in this language: the line as it stands now
    if not text and seg.formatting.get("theme_song"):
        return "♪"  # opening/ending: the lyrics were not translated (see theme_songs)
    return visible_text(text) if seg.formatting.get("ass_kind") else text

@dataclass
class DisplayTiming:
    """Viewer-facing timing applied at export (stored times are never changed)."""
    min_duration: float = 1.0
    # stay a moment after the voice: from 0.3 to 0.8 s the on-screen score rose on both test sets (32.8 -> 33.4 and
    # 36.6 -> 37.1) and dialogue with nothing shown fell (5.4 -> 3.4% on the second)
    lead_out: float = 0.8
    gap: float = 0.04  # minimum gap kept before the next subtitle
    # show slightly before speech starts, never overlapping the previous line
    # (measured on ReazonSpeech output: starts within 0.5 s 72% -> 80% on ep01, 77% -> 78% on ep02)
    lead_in: float = 0.2

    @classmethod
    def off(cls) -> "DisplayTiming":
        return cls(0.0, 0.0, 0.0, 0.0)


def display_rows(segs: list[Segment], language: str, project: Project | None = None,
                 timing: DisplayTiming | None = None) -> list[tuple[Fraction, Fraction, str]]:
    """Rows as shown to viewers: continuation pieces merged, min duration and lead-out applied."""
    if timing is None:  # machine-timed lines get viewer timing; imported subtitles keep theirs exactly
        timing = DisplayTiming() if any(s.run_id for s in segs) else DisplayTiming.off()
    rows: list[list] = []  # [start, end, text, segment id]
    for s in segs:
        tr = s.translations.get(language) if language not in ("ja", "romaji", "hiragana", "katakana", "furigana") else None
        if isinstance(tr, dict) and tr.get("cont"):
            unit = tr.get("unit")
            if not unit:  # saved before units were recorded: the owner is the row before
                if rows:
                    rows[-1][1] = max(rows[-1][1], s.end)
                continue
            # continuation: extend the subtitle of the piece holding its sentence, which need not be the row
            # just before (a line recovered later can sit in between: it would have shown its own English
            # over the rest of this sentence)
            owner = next((r for r in reversed(rows) if r[3] in unit), None)
            if owner is not None:
                owner[1] = max(owner[1], s.end)
            else:  # the owner piece is gone (deleted or re-split): show the sentence here
                rows.append([s.start, s.end, tr.get("unit_text") or "", s.id])
            continue
        rows.append([s.start, s.end, _text_for(s, language, project), s.id])
    rows = [r for r in rows if (r[2] or "").strip()]
    lo, mind, gap = (Fraction(timing.lead_out).limit_denominator(1000),
                     Fraction(timing.min_duration).limit_denominator(1000),
                     Fraction(timing.gap).limit_denominator(1000))
    li = Fraction(timing.lead_in).limit_denominator(1000)
    if li:
        for i, r in enumerate(rows):
            floor = rows[i - 1][1] + gap if i > 0 else Fraction(0)
            r[0] = max(min(r[0], max(floor, r[0] - li)), Fraction(0))
    for i, r in enumerate(rows):
        limit = rows[i + 1][0] - gap if i + 1 < len(rows) else None
        want = max(r[1] + lo, r[0] + mind)
        if limit is not None:
            want = min(want, max(limit, r[1]))  # never shorten below the spoken end
        r[1] = max(r[1], want)
    return [(a, b, t) for a, b, t, _id in rows]


def default_name(project: Project, source_id: str | None, language: str, fmt: str) -> str:
    stem = project.get_meta("title") or project.path.stem
    if source_id:
        src = Path(project.source(source_id)["path"])
        if not src.name.startswith("pasted-"):  # pasted text: keep the project title
            stem = src.stem
    for suffix in (".ja", ".jpn", ".jp"):  # Episode01.ja.srt -> Episode01.en.srt
        stem = stem.removesuffix(suffix)
    return f"{stem}.{language.replace('+', '-')}.{fmt}"


def atomic_write(path: Path, text: str | bytes, overwrite: bool = False) -> None:
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists (pass overwrite to replace it)")
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        f.write(text.encode("utf-8") if isinstance(text, str) else text)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def _ass_text(project: Project, segs: list[Segment], languages: list[str], timing, layout: str) -> tuple[str, list]:
    """One ASS file: the first language is the main (bottom) track, the second goes on top
    (or stacked above), a third (e.g. romaji) is shown small. Returns (text, expected rows)."""
    from ..formats.ass import bilingual_styles, write_ass
    styles = bilingual_styles("stacked" if layout == "stacked" else "top")
    roles = [styles["main"], styles["upper"], styles["small"]]
    if "karaoke" in languages:  # white until it is sung, then yellow, as in the lyrics video
        from dataclasses import replace
        roles = [replace(style, primary="&H0060D8FF", secondary="&H00FFFFFF") if lang in ("karaoke", "romaji") else style
                 for lang, style in zip(languages, roles)]
    events, expected = [], []
    for lang, style in zip(languages, roles):
        if lang == "karaoke":  # Japanese with per-character \k timing from the recogniser
            from .lyrics import karaoke_text
            for s in segs:
                text = karaoke_text(project, s)
                if text:
                    events.append((s.start, s.end, text, style.name))
                    expected.append((s.start, s.end, text, style.name))
            continue
        if lang == "romaji" and "karaoke" in languages:  # it fills along with the Japanese
            from .lyrics import romaji_body, sung_times
            for s in segs:
                text = _text_for(s, lang, project).strip()
                if text and s.text_ja.strip():
                    text = romaji_body(text, s.text_ja.strip(), sung_times(project, s), float(s.start), float(s.end))
                    events.append((s.start, s.end, text, style.name))
                    expected.append((s.start, s.end, text, style.name))
            continue
        for r in display_rows(segs, lang, project, timing):
            if (r[2] or "").strip():
                events.append((r[0], r[1], r[2], style.name))
                expected.append((r[0], r[1], r[2], style.name))
    events.sort(key=lambda e: (e[0], e[3]))
    expected.sort(key=lambda e: (e[0], e[3]))
    title = project.get_meta("title") or project.path.stem
    return write_ass(events, roles[:len(languages)], title=title), expected


def _preserve_ass(snapshot: dict, segs: list[Segment], languages: list[str], dest: Path,
                  overwrite: bool, notes: list[str]) -> ExportResult:
    raw = base64.b64decode(snapshot["bytes"])
    encoding = snapshot["encoding"]
    original = parse_ass(raw.decode(encoding, errors="replace")).events
    by_line = {s.formatting.get("line_no"): s for s in segs}
    changes = {}
    for ev in original:
        seg = by_line.get(ev.line_no)
        if not ev.is_dialogue or not seg:
            continue
        tracks = []
        for lang in languages:
            if lang == "ja":
                tracks.append(ev.text)
                continue
            text = (seg.translations.get(lang) or {}).get("text", "")
            if not text.strip():
                continue
            styled = styled_translation(ev.text, text)
            if styled is None:
                notes.append(f"line {ev.line_no + 1} kept original due to formatting mismatch")
                continue
            tracks.append(styled)
        if tracks and tracks != [ev.text]:
            changes[ev.line_no] = r"\N{\r}".join(tracks)
    try:
        output = replace_event_text(raw, encoding, original, changes)
    except UnicodeEncodeError as exc:
        raise ProjectError(f"translation cannot be represented in source encoding {encoding}") from exc
    atomic_write(dest, output, overwrite)
    data = Path(dest).read_bytes()
    actual = parse_ass(data.decode(encoding, errors="replace")).events
    verified = data == output and len(actual) == len(original)
    for src, got in zip(original, actual):
        fields = dict(src.fields)
        if src.line_no in changes:
            fields["Text"] = changes[src.line_no]
        elif src.raw != got.raw:
            verified = False
        if (src.line_no, src.kind, fields) != (got.line_no, got.kind, got.fields):
            verified = False
    detail = f"{len(actual)} events read back, {len(changes)} text replacements"
    if not verified:
        detail += ", source comparison failed"
    return ExportResult(Path(dest), "ass", "+".join(languages), len(actual), verified,
                        "; ".join([detail, *notes]))


def export(project: Project, fmt: str, dest: Path, language: str = "ja", source_id: str | None = None,
           overwrite: bool = False, timestamps: bool = False,
           segment_ids: list[str] | None = None, timing: DisplayTiming | None = None,
           layout: str = "top") -> ExportResult:
    """``language`` may combine tracks for ASS: ``en+ja`` (English bottom, Japanese top),
    ``en+ja+romaji`` (plus small romaji)."""
    fmt = fmt.lower()
    if fmt not in FORMATS:
        raise ProjectError(f"format {fmt} not supported yet (available: {', '.join(FORMATS)})")
    languages = [l for l in language.split("+") if l]
    if len(languages) > 1 and fmt != "ass":
        raise ProjectError("several languages in one file need the ASS format")
    if len(languages) > 3:
        raise ProjectError("ASS export takes at most three languages")
    sources = project.sources()
    if any(Path(row["path"]).resolve() == Path(dest).resolve() for row in sources):
        raise ProjectError("cannot overwrite a source file")
    if source_id is None and len(sources) == 1:
        source_id = sources[0]["id"]
    snapshot = (project.get_meta(f"ass:{source_id}") if fmt == "ass" and source_id
                and not set(languages).intersection(("romaji", "hiragana", "katakana")) else None)
    segs = project.segments(source_id)
    if segment_ids is not None:
        wanted = set(segment_ids)
        segs = [s for s in segs if s.id in wanted]
    if "karaoke" in languages and fmt != "ass":
        raise ProjectError("karaoke timing needs the ASS format")
    for lang in languages:
        if lang == "karaoke":
            continue
        if not snapshot and lang not in ("ja", "romaji", "hiragana", "katakana", "furigana") and not any(_text_for(s, lang) for s in segs):
            raise ProjectError(f"no {lang} text in this project yet")
    language = languages[0]
    rows = [(s.start, s.end, _text_for(s, language, project)) for s in segs]
    untimed = any(s.formatting.get("untimed") for s in segs)
    notes = []
    if language not in ("ja", "romaji", "hiragana", "katakana", "furigana", "karaoke"):
        stale = sum(1 for s in segs if (s.translations.get(language) or {}).get("stale"))
        failed = sum(1 for s in segs if (s.translations.get(language) or {}).get("problems"))
        # a "cont" piece has no English of its own: its sentence's English is on the line before
        missing = sum(1 for s in segs if s.formatting.get("ass_kind") != "karaoke"
                      and not (s.translations.get(language) or {}).get("cont")
                      and s.text_ja.strip() and not _text_for(s, language, project).strip())
        for n, what in ((stale, "stale"), (failed, "flagged"), (missing, "untranslated")):
            if n:
                notes.append(f"{n} {what} line(s)")
    if snapshot:
        return _preserve_ass(snapshot, segs, languages, dest, overwrite, notes)
    if fmt in TIMED and untimed:
        raise ProjectError("this project has no timing (imported text); export TXT instead")
    if fmt == "ass":
        text, rows = _ass_text(project, segs, languages, timing, layout)
    elif fmt == "vtt":
        from ..formats.vtt import write_vtt
        rows = display_rows(segs, language, project, timing)
        text = write_vtt(rows)
    elif fmt == "lrc":
        from ..formats.lrc import write_lrc
        rows = display_rows(segs, language, project, timing)
        text = write_lrc(rows, project.get_meta("title") or None)
    elif fmt == "srt":
        rows = display_rows(segs, language, project, timing)
        fixed = []
        for r in rows:
            t, changed = neutralize(r[2] or "")
            if changed:
                notes.append(f"line at {float(r[0]):.3f}s contained a timing arrow; broken with U+200B")
            fixed.append((r[0], r[1], t))
        rows = fixed
        text = write_srt(rows)
    elif untimed:
        out = []
        for s, (_a, _b, t) in zip(segs, rows):
            if not (t or "").strip():
                continue
            if s.formatting.get("para_break_before") and out:
                out.append("")
            out.append(t.strip())
        text = "\n".join(out) + ("\n" if out else "")
    else:
        text = write_txt(rows, timestamps=timestamps)
    atomic_write(dest, text, overwrite)
    verified, detail = verify(dest, fmt, rows)
    if notes:
        detail += "; " + "; ".join(notes)
    events = sum(1 for r in rows if (r[2] or "").strip())
    return ExportResult(Path(dest), fmt, "+".join(languages), events, verified, detail)


def verify(path: Path, fmt: str, rows: list) -> tuple[bool, str]:
    """Read the written file back and compare against the project."""
    data = Path(path).read_text(encoding="utf-8")
    expected = [r for r in rows if (r[2] or "").strip()]
    if fmt == "srt":
        events = parse_srt(data)
        if len(events) != len(expected):
            return False, f"read back {len(events)} events, expected {len(expected)}"
        worst = 0
        for ev, (s, e, text) in zip(events, expected):
            want_s, want_e = to_milliseconds(s), max(to_milliseconds(e), to_milliseconds(s) + 1)
            worst = max(worst, abs(ev.start_ms - want_s), abs(ev.end_ms - want_e))
            norm = "\n".join(l for l in text.strip().split("\n") if l.strip())
            if ev.text != norm:
                return False, f"text mismatch in event {ev.index}"
        if worst:
            return False, f"timestamps differ by up to {worst} ms"
        return True, f"{len(events)} events read back; times identical after ms rounding"
    if fmt == "ass":
        from ..formats.ass import escape_text, parse_ass
        from ..timebase import to_centiseconds
        evs = parse_ass(data).events
        if len(evs) != len(expected):
            return False, f"read back {len(evs)} events, expected {len(expected)}"
        for ev, (s, e, text, style) in zip(evs, expected):
            want_s, want_e = to_centiseconds(s), max(to_centiseconds(e), to_centiseconds(s) + 1)
            if (ev.start_cs, ev.end_cs, ev.style) != (want_s, want_e, style):
                return False, f"event at {ev.start_cs / 100:.2f}s differs in time or style"
            from ..formats.ass import AssRaw
            if ev.text != (str(text) if isinstance(text, AssRaw) else escape_text(text)):
                return False, f"text mismatch at {ev.start_cs / 100:.2f}s"
        styles = sorted({r[3] for r in expected})
        return True, f"{len(evs)} events read back ({', '.join(styles)}); times identical after cs rounding"
    if fmt == "vtt":
        from ..formats.vtt import parse_vtt
        cues = parse_vtt(data)
        if len(cues) != len(expected):
            return False, f"read back {len(cues)} cues, expected {len(expected)}"
        for cue, (s, e, text) in zip(cues, expected):
            want_s, want_e = to_milliseconds(s), max(to_milliseconds(e), to_milliseconds(s) + 1)
            norm = "\n".join(l.strip() for l in text.strip().split("\n") if l.strip())
            if (cue.start_ms, cue.end_ms) != (want_s, want_e) or cue.text != norm:
                return False, f"cue at {cue.start_ms} ms differs"
        return True, f"{len(cues)} cues read back; times identical after ms rounding"
    if fmt == "lrc":
        from ..formats.lrc import parse_lrc
        from ..timebase import to_centiseconds
        got = [(cs, t) for cs, t in parse_lrc(data) if t.strip()]
        want = [(to_centiseconds(s), " ".join(l.strip() for l in (t or "").splitlines() if l.strip()))
                for s, _e, t in expected]
        if [g[0] for g in got] != [w[0] for w in want]:
            return False, f"read back {len(got)} timed lines, expected {len(want)}"
        for (cs, text), (_w, wtext) in zip(got, want):
            if text != wtext:
                return False, f"lyric text differs at {cs / 100:.2f}s"
        return True, f"{len(got)} lyric lines read back"
    lines = [l for l in data.split("\n") if l.strip()]
    if len(lines) != len(expected):
        return False, f"read back {len(lines)} lines, expected {len(expected)}"
    return True, f"{len(lines)} lines read back"
