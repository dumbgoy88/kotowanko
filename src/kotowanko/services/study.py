"""Anki text import with HTML examples and one note per dictionary form."""

from __future__ import annotations

import csv
import os
from html import escape
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..japanese import dictionary, morph
from ..japanese.romaji import Token, to_hiragana
from ..project.store import Project
from ..timebase import fmt_clock

_CONTENT = {"名詞", "動詞", "形容詞", "形状詞", "副詞"}


def _definition(token: Token, word: str):
    reading = to_hiragana(token.reading)
    if token.pos2 == "固有名詞":
        matches = [n for n in dictionary.names(word) if word in n.kanji or word in n.readings]
        if matches:
            name = next((n for n in matches if reading in n.readings), matches[0])
            return reading or to_hiragana(name.readings[0]), ", ".join(name.translations), ", ".join(name.types)
        return reading, "", token.pos2
    hits = dictionary.lookup_token(token)
    if not hits:
        return reading, "", token.pos1
    entry = hits[0]
    allowed = [to_hiragana(r) for r in entry.readings
               if word not in entry.kanji or word in entry.restrictions.get(r, [word])]
    if allowed and reading not in allowed:
        reading = allowed[0]
    senses = [s for s in entry.senses if (not s.stagk or word in s.stagk)
              and (not s.stagr or reading in map(to_hiragana, s.stagr))]
    meaning = "; ".join(", ".join(s.glosses[:2]) for s in senses[:3])
    pos = ", ".join(senses[0].pos) if senses else ""
    return reading, meaning, pos or token.pos1


def _html(value):
    return escape(value, quote=False).replace("\t", " ").replace("\r", "").replace("\n", "<br>")


def export_anki(project_path, dest, source_id=None, min_len=1, *, include_names=False, overwrite=False) -> int:
    """Export seven tab-separated HTML fields. Return the number of notes written."""
    dest = Path(dest)
    if dest.exists() and not overwrite:
        raise FileExistsError(dest)
    for check in (dictionary.available, morph.available):
        ok, message = check()
        if not ok:
            raise FileNotFoundError(message)
    seen = set()
    with Project.open(project_path) as project:
        sources = {s["id"]: Path(s["path"]) for s in project.sources()}
        if source_id is not None:
            project.source(source_id)  # validate before creating output
        if dest.resolve() in {p.resolve() for p in [Path(project_path), *sources.values()]}:
            raise ValueError("Cannot overwrite a source or the project")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = NamedTemporaryFile("w", dir=dest.parent, encoding="utf-8", newline="", delete=False)
        try:
            with tmp:
                writer = csv.writer(tmp, delimiter="\t", lineterminator="\n")
                for seg in project.segments(source_id):
                    line = seg.text_ja
                    en = seg.translations.get("en", {})
                    translation = en.get("text", "") if isinstance(en, dict) and not en.get("stale") else ""
                    source = f"{sources[seg.source_id].stem} {fmt_clock(seg.start)}"
                    for token in morph.tokenize(line, seg.reading_overrides):
                        if token.pos1 not in _CONTENT or token.pos2 == "数詞":
                            continue
                        if token.pos2 == "固有名詞" and not include_names:
                            continue
                        word = token.surface if token.pos2 == "固有名詞" else dictionary.dictionary_form(token)
                        if word in seen or len(word) < min_len or token.offset < 0:
                            continue
                        seen.add(word)
                        before = line[:token.offset]
                        after = line[token.offset + len(token.surface):]
                        example = f"{_html(before)}<b>{_html(token.surface)}</b>{_html(after)}"
                        fields = [word, *_definition(token, word)]
                        writer.writerow([*map(_html, fields), example, _html(translation), _html(source)])
            if overwrite:
                os.replace(tmp.name, dest)
            else:
                os.link(tmp.name, dest)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    return len(seen)
