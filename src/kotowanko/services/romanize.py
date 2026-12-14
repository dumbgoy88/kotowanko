"""Readings and romaji service shared by the GUI and the CLI."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from ..japanese import morph
from ..japanese.romaji import Options, furigana, kana_line, romanize_tokens
from ..project.store import Project, Segment

DEFAULT = Options()


def options_from(project: Project | None = None, **overrides) -> Options:
    data = asdict(DEFAULT)
    if project is not None:
        data.update(project.get_meta("romaji_options", {}) or {})
    data.update({k: v for k, v in overrides.items() if v is not None})
    return Options(**data)


def _lines_with_overrides(text: str, overrides: dict | None):
    """Split into lines; translate segment-level "offset:surface" keys to line-relative ones."""
    overrides = overrides or {}
    pos = 0
    for raw in text.split("\n"):
        line = raw[:-1] if raw.endswith("\r") else raw
        local = {}
        for key, kana in overrides.items():
            off, _, surf = key.partition(":")
            try:
                o = int(off)
            except ValueError:
                continue
            if pos <= o and o + len(surf) <= pos + len(line):
                local[f"{o - pos}:{surf}"] = kana
        yield line, local
        pos += len(raw) + 1


def romanize_text(text: str, opt: Options | None = None, overrides: dict | None = None) -> str:
    return "\n".join(romanize_tokens(morph.tokenize(line, ov), opt) if line.strip() else ""
                     for line, ov in _lines_with_overrides(text, overrides))


def kana_text(text: str, script: str = "hiragana", overrides: dict | None = None) -> str:
    return "\n".join(kana_line(morph.tokenize(line, ov), script) if line.strip() else ""
                     for line, ov in _lines_with_overrides(text, overrides))


def segment_romaji(seg: Segment, opt: Options) -> str:
    """Stored romaji when current or locked; otherwise freshly computed (not stored)."""
    if seg.romaji is not None and ("romaji" in seg.locks or not seg.romaji_stale):
        return seg.romaji
    return romanize_text(seg.text_ja, opt, seg.reading_overrides)


def romanize_project(path: Path, opt: Options | None = None, force: bool = False,
                     segment_ids: list[str] | None = None) -> dict:
    """Fill romaji for lines that lack it or are stale; locked romaji is never touched."""
    with Project.open(path) as proj:
        if opt is None:
            opt = options_from(proj)
        else:
            proj.set_meta("romaji_options", asdict(opt))
        done = kept = 0
        wanted = set(segment_ids) if segment_ids is not None else None
        with proj.edit("Romanize") as g:
            for seg in proj.segments():
                if wanted is not None and seg.id not in wanted:
                    continue
                if "romaji" in seg.locks:
                    kept += 1
                    continue
                if seg.romaji is not None and not seg.romaji_stale and not force:
                    continue
                new = romanize_text(seg.text_ja, opt, seg.reading_overrides)
                before = seg.snapshot()
                seg.romaji, seg.romaji_stale = new, False
                g.update(seg, before)
                done += 1
        return {"romanized": done, "locked_kept": kept, "options": asdict(opt),
                "dictionary": morph.dictionary_version()}


def set_reading_override(proj: Project, seg_id: str, offset: int, surface: str, kana: str | None) -> Segment:
    """Override (or clear with None) the reading of one word; romaji becomes stale."""
    with proj.edit("Reading override") as g:
        seg = proj.get_segment(seg_id)
        if offset < 0 or not surface:
            raise ValueError("offset must be >= 0 and the word must not be empty")
        if seg.text_ja[offset:offset + len(surface)] != surface:
            raise ValueError("the word is not at that position in the line")
        before = seg.snapshot()
        key = f"{offset}:{surface}"
        if kana:
            seg.reading_overrides[key] = kana
        else:
            seg.reading_overrides.pop(key, None)
        if "romaji" not in seg.locks:
            seg.romaji_stale = True
        g.update(seg, before)
        return seg


def furigana_text(text: str, overrides: dict | None = None) -> str:
    """Kanji with their reading in parentheses, kana endings outside: 計算(けいさん)高(だか)い, 待(ま)って.
    Readings come from UniDic (and your reading overrides); unusual readings can still be wrong."""
    from ..japanese.romaji import to_hiragana
    out = []
    for line, ov in _lines_with_overrides(text or "", overrides):  # overrides are line-relative
        parts = []
        for surface, reading in furigana(morph.tokenize(line, ov)):
            if not reading:
                parts.append(surface)
                continue
            head, tail = surface, ""
            # okurigana: kana the surface and the reading share at the end (高い/たかい → 高 + い)
            while head and reading and to_hiragana(head[-1]) == reading[-1] and not ("一" <= head[-1] <= "鿿"):
                tail, head, reading = head[-1] + tail, head[:-1], reading[:-1]
            lead = ""
            while head and reading and to_hiragana(head[0]) == reading[0] and not ("一" <= head[0] <= "鿿"):
                lead, head, reading = lead + head[0], head[1:], reading[1:]
            parts.append(f"{lead}{head}({reading}){tail}" if head and reading else surface)
        out.append("".join(parts))
    return "\n".join(out)
