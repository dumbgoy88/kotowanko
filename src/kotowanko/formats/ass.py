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
        return visible_text(self.text)

    @property
    def is_dialogue(self) -> bool:
        return self.kind == "Dialogue" and not self.is_sign and bool(self.visible_text.strip())


def visible_text(text: str) -> str:
    t = _TAG_BLOCK.sub("", text)
    return t.replace("\\N", "\n").replace("\\n", "\n").replace("\\h", "\u00a0").strip()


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


# --- writing ------------------------------------------------------------------------------------

def escape_text(text: str) -> str:
    """Plain text → ASS event text. Untrusted text can never become override tags or drawings:
    braces become fullwidth, a backslash becomes ＼, newlines become \\N."""
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    text = text.replace("\\", "＼").replace("{", "｛").replace("}", "｝")
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    return "\\N".join(lines)


@dataclass
class AssStyle:
    name: str
    fontname: str = "Noto Sans"
    fontsize: int = 64
    primary: str = "&H00FFFFFF"
    secondary: str = "&H000000FF"
    outline_colour: str = "&H00000000"
    back: str = "&H80000000"
    bold: int = 0
    italic: int = 0
    outline: float = 3.0
    shadow: float = 1.0
    alignment: int = 2  # numpad: 2 bottom centre, 8 top centre
    margin_l: int = 60
    margin_r: int = 60
    margin_v: int = 50

    def line(self) -> str:
        return (f"Style: {self.name},{self.fontname},{self.fontsize},{self.primary},{self.secondary},"
                f"{self.outline_colour},{self.back},{-1 if self.bold else 0},{-1 if self.italic else 0},0,0,"
                f"100,100,0,0,1,{self.outline:g},{self.shadow:g},{self.alignment},{self.margin_l},"
                f"{self.margin_r},{self.margin_v},1")


STYLE_FORMAT = ("Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
                "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
                "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding")
EVENT_FORMAT = "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"


def write_ass(events, styles: list[AssStyle], title: str = "Kotowanko", play_res: tuple[int, int] = (1920, 1080)) -> str:
    """``events``: (start_s, end_s, text, style_name[, layer]) with exact Fractions; text is plain
    (escaped here) unless it is an ``AssRaw`` (already ASS, e.g. karaoke tags we generated)."""
    from ..timebase import to_centiseconds
    out = ["[Script Info]", f"Title: {escape_text(title).replace(chr(92) + 'N', ' ')}", "ScriptType: v4.00+",
           "WrapStyle: 0", "ScaledBorderAndShadow: yes", f"PlayResX: {play_res[0]}", f"PlayResY: {play_res[1]}",
           "YCbCr Matrix: TV.709", "", "[V4+ Styles]", STYLE_FORMAT, *[s.line() for s in styles], "",
           "[Events]", EVENT_FORMAT]
    for ev in events:
        start, end, text, style = ev[:4]
        layer = ev[4] if len(ev) > 4 else 0
        body = str(text) if isinstance(text, AssRaw) else escape_text(text)
        if not body:
            continue
        s, e = to_centiseconds(start), to_centiseconds(end)
        if e <= s:
            e = s + 1
        out.append(f"Dialogue: {layer},{cs_to_ass(s)},{cs_to_ass(e)},{style},,0,0,0,,{body}")
    return "\n".join(out) + "\n"


class AssRaw(str):
    """Event text that is already valid ASS (generated by us, never from untrusted input)."""


def bilingual_styles(layout: str = "bilingual", res: tuple[int, int] = (1920, 1080)) -> dict[str, AssStyle]:
    """Styles per role: main (bottom), upper (Japanese above), small (romaji/readings)."""
    scale = res[1] / 1080
    main = AssStyle("Main", "Noto Sans", round(64 * scale), margin_v=round(50 * scale),
                    outline=3 * scale, shadow=1 * scale)
    if layout == "stacked":  # second language directly above the main one, both at the bottom
        upper = AssStyle("Upper", "Noto Sans CJK JP", round(52 * scale), primary="&H00E6F5FF",
                         margin_v=round(150 * scale), outline=2.5 * scale, shadow=1 * scale)
    else:  # second language at the top of the picture
        upper = AssStyle("Upper", "Noto Sans CJK JP", round(54 * scale), primary="&H00E6F5FF", alignment=8,
                         margin_v=round(40 * scale), outline=2.5 * scale, shadow=1 * scale)
    small = AssStyle("Small", "Noto Sans", round(40 * scale), primary="&H00C8E6FF", alignment=8,
                     margin_v=round(110 * scale), outline=2 * scale, shadow=1 * scale)
    return {"main": main, "upper": upper, "small": small}


def styled_translation(source: str, translated: str) -> str | None:
    """Accept only the original sequence of formatting tokens. Escape all other controls."""
    from ..translate.protect import TOKEN, protect, tokens_of

    if not tokens_of(translated):
        # A plain manual edit can still inherit whole-line styling.
        style = protect(source)
        translated = style.prefix + translated + style.suffix
    if tokens_of(translated) != tokens_of(source):
        return None
    parts = []
    pos = 0
    for match in TOKEN.finditer(translated):
        parts.extend((_escape_fragment(translated[pos:match.start()]), match.group()))
        pos = match.end()
    parts.append(_escape_fragment(translated[pos:]))
    return "".join(parts)


def _escape_fragment(text: str) -> str:
    return text.translate(str.maketrans({"\\": "＼", "{": "｛", "}": "｝", "\r": " ", "\n": " ", "\0": ""}))


def replace_event_text(raw: bytes, encoding: str, events: list[AssEvent], changes: dict[int, str]) -> bytes:
    """Splice only Text bytes. Re-encoding even unchanged CP932 characters can change bytes."""
    import codecs

    codec = codecs.lookup(encoding).name
    if codec == "utf-8-sig":
        codec = "utf-8"
    if codec == "utf-16":
        codec = "utf-16-be" if raw.startswith(codecs.BOM_UTF16_BE) else "utf-16-le"
    if codec.startswith("utf-16"):
        # Split on code unit boundaries, keeping the original BOM and line terminators.
        lines = [s.encode(codec) for s in re.split(r"(\r\n|\r|\n)", raw.decode(codec))]
    else:
        lines = re.split(rb"(\r\n|\r|\n)", raw)
    for ev in events:
        if ev.line_no not in changes:
            continue
        line = lines[2 * ev.line_no]
        prefix = ev.raw.removesuffix(ev.text)
        if not ev.is_dialogue or not prefix.endswith(","):
            raise ValueError("expected a dialogue event with Text as its last field")
        offset = len(prefix.encode(codec, errors="replace"))
        if line[:offset].decode(codec, errors="replace") != prefix:
            # A legacy character may have multiple encodings, or invalid bytes.
            decoder = codecs.getincrementaldecoder(codec)(errors="replace")
            chars = 0
            for offset in range(1, len(line) + 1):
                chars += len(decoder.decode(line[offset - 1:offset]))
                if chars == len(prefix):
                    break
            else:
                raise ValueError("cannot locate the ASS Text field")
        lines[2 * ev.line_no] = line[:offset] + changes[ev.line_no].encode(codec)
    return b"".join(lines)
