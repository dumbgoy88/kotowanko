"""Advanced SubStation Alpha (ASS/SSA) parser that preserves untouched fields.

Every line of the source file is kept; events remember their raw line and
field list so a later writer can change only what was edited.  Visible text
is separated from override tags; sign/typesetting lines (positioned, moved,
clipped, drawings) are distinguished from dialogue.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_TAG_BLOCK = re.compile(r"\{[^{}]*\}")
_SIGN_TAGS = re.compile(r"\\(?:pos|move|org|clip|iclip|p[1-9])\b|\\fr[xyz]?-?\d|\\fa[xy]")
_KARAOKE = re.compile(r"\\[kK][fo]?\d+")
_TIME = re.compile(r"^(\d+):(\d{2}):(\d{2})[.:](\d{1,3})$")


@dataclass
class AssEvent:
    kind: str  # Dialogue / Comment
    fields: dict[str, str]
    raw: str
    line_no: int
    start_cs: int
    end_cs: int

    @property
    def text(self) -> str:
        return self.fields.get("Text", "")

    @property
    def style(self) -> str:
        return self.fields.get("Style", "")

    @property
    def name(self) -> str:
        return self.fields.get("Name", self.fields.get("Actor", ""))

    @property
    def is_sign(self) -> bool:
        return bool(_SIGN_TAGS.search(self.text))

    @property
    def has_karaoke(self) -> bool:
        return bool(_KARAOKE.search(self.text))

    @property
    def visible_text(self) -> str:
        """Text without override blocks; \\N, \\n become newlines, \\h a space."""
        t = _TAG_BLOCK.sub("", self.text)
        return t.replace("\\N", "\n").replace("\\n", "\n").replace("\\h", "\u00a0").strip()

    @property
    def is_dialogue(self) -> bool:
        return self.kind == "Dialogue" and not self.is_sign and bool(self.visible_text.strip())


@dataclass
class AssFile:
    lines: list[str]
    script_info: dict[str, str] = field(default_factory=dict)
    styles: dict[str, dict[str, str]] = field(default_factory=dict)
    events: list[AssEvent] = field(default_factory=list)
    event_format: list[str] = field(default_factory=list)

    def dialogue(self) -> list[AssEvent]:
        return [e for e in self.events if e.is_dialogue]


def parse_time_cs(text: str) -> int:
    m = _TIME.match(text.strip())
    if not m:
        raise ValueError(f"bad ASS time {text!r}")
    h, mi, s, frac = m.groups()
    cs = int(frac.ljust(2, "0")[:2]) if len(frac) <= 2 else round(int(frac) / 10 ** (len(frac) - 2))
    return ((int(h) * 60 + int(mi)) * 60 + int(s)) * 100 + cs


def cs_to_ass(cs: int) -> str:
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, c = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{c:02d}"


def parse_ass(text: str) -> AssFile:
    text = text.lstrip("\ufeff")
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    out = AssFile(lines=lines)
    section = ""
    style_fmt: list[str] = []
    default_fmt = ["Layer", "Start", "End", "Style", "Name", "MarginL", "MarginR", "MarginV", "Effect", "Text"]
    for no, line in enumerate(lines):
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            section = s[1:-1].lower()
            continue
        if not s or s.startswith(";"):
            continue
        key, sep, value = line.partition(":")
        if not sep:
            continue
        key = key.strip()
        value = value.lstrip()
        if section == "script info":
            out.script_info[key] = value
        elif section in ("v4+ styles", "v4 styles", "v4 styles+"):
            if key == "Format":
                style_fmt = [f.strip() for f in value.split(",")]
            elif key == "Style" and style_fmt:
                parts = value.split(",", len(style_fmt) - 1)
                st = dict(zip(style_fmt, (p.strip() for p in parts)))
                out.styles[st.get("Name", "")] = st
        elif section == "events":
            if key == "Format":
                out.event_format = [f.strip() for f in value.split(",")]
            elif key in ("Dialogue", "Comment"):
                fmt = out.event_format or default_fmt
                parts = value.split(",", len(fmt) - 1)
                if len(parts) < len(fmt):
                    continue
                fields = dict(zip(fmt, parts))
                for k in fmt[:-1]:
                    fields[k] = fields[k].strip()
                try:
                    start, end = parse_time_cs(fields["Start"]), parse_time_cs(fields["End"])
                except (KeyError, ValueError):
                    continue
                out.events.append(AssEvent(key, fields, line, no, start, end))
    return out
