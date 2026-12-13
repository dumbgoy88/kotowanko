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


def romanize_text(text: str, opt: Options | None = None, overrides: dict | None = None) -> str:
    lines = text.replace("\r\n", "\n").split("\n")
    return "\n".join(romanize_tokens(morph.tokenize(line, overrides), opt) if line.strip() else ""
                     for line in lines)


def kana_text(text: str, script: str = "hiragana", overrides: dict | None = None) -> str:
    lines = text.replace("\r\n", "\n").split("\n")
    return "\n".join(kana_line(morph.tokenize(line, overrides), script) if line.strip() else "" for line in lines)


def furigana_text(text: str, overrides: dict | None = None) -> list[tuple[str, str | None]]:
    return furigana(morph.tokenize(text, overrides))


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
