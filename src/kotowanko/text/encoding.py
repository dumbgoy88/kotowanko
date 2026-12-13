"""Japanese-aware text decoding with detection, preview and manual override.

Covers UTF-8 (with/without BOM), UTF-16 (BOM), Shift-JIS/CP932, EUC-JP and
ISO-2022-JP.  Detection is a scored heuristic; callers can always override.
"""

from __future__ import annotations

import codecs
import unicodedata
from dataclasses import dataclass
from pathlib import Path

CANDIDATES = ("utf-8", "cp932", "euc_jp", "iso2022_jp", "utf-16")
LABELS = {
    "utf-8": "UTF-8", "utf-8-sig": "UTF-8 (BOM)", "utf-16": "UTF-16", "utf-16-le": "UTF-16 LE",
    "utf-16-be": "UTF-16 BE", "cp932": "Shift-JIS / CP932", "shift_jis": "Shift-JIS",
    "euc_jp": "EUC-JP", "iso2022_jp": "ISO-2022-JP",
}


@dataclass
class Decoded:
    text: str
    encoding: str
    confidence: str  # "bom", "strict", "heuristic", "override"
    alternatives: list[str]

    @property
    def label(self) -> str:
        return LABELS.get(self.encoding, self.encoding)


def _score(text: str) -> float:
    """Higher = more plausible Japanese/ASCII text."""
    if not text:
        return 0.0
    good = bad = 0
    for ch in text:
        o = ord(ch)
        if ch in "\r\n\t" or 0x20 <= o < 0x7F:
            good += 1
        elif 0x3040 <= o <= 0x30FF or 0x4E00 <= o <= 0x9FFF or 0xFF00 <= o <= 0xFFEF or 0x3000 <= o <= 0x303F:
            good += 2
        elif ch == "�" or unicodedata.category(ch) in ("Cc", "Co", "Cn"):
            bad += 5
        elif 0x80 <= o <= 0x24F:  # Latin-1/extended: typical of mis-decoding Japanese bytes
            bad += 1
        else:
            good += 0.5
    return (good - bad) / len(text)


def decode_bytes(data: bytes, override: str | None = None) -> Decoded:
    if override:
        codecs.lookup(override)
        return Decoded(data.decode(override, errors="replace"), override, "override", [])
    if data.startswith(codecs.BOM_UTF8):
        return Decoded(data[3:].decode("utf-8", errors="replace"), "utf-8-sig", "bom", [])
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return Decoded(data.decode("utf-16", errors="replace"), "utf-16", "bom", [])
    if b"\x1b$B" in data or b"\x1b$@" in data or b"\x1b(J" in data:
        try:
            return Decoded(data.decode("iso2022_jp"), "iso2022_jp", "strict", [])
        except UnicodeDecodeError:
            pass
    try:
        return Decoded(data.decode("utf-8"), "utf-8", "strict", [])
    except UnicodeDecodeError:
        pass
    scored = []
    for enc in ("cp932", "euc_jp"):
        try:
            txt = data.decode(enc)
            scored.append((_score(txt), enc, txt))
        except UnicodeDecodeError:
            continue
    if not scored:
        txt = data.decode("cp932", errors="replace")
        return Decoded(txt, "cp932", "heuristic", ["euc_jp", "utf-8"])
    scored.sort(reverse=True)
    best = scored[0]
    return Decoded(best[2], best[1], "heuristic" if len(scored) > 1 else "strict",
                   [s[1] for s in scored[1:]])


def read_text(path: str | Path, override: str | None = None) -> Decoded:
    return decode_bytes(Path(path).read_bytes(), override)


def preview(data: bytes, encodings=CANDIDATES, chars: int = 120) -> dict[str, str]:
    """First characters under each candidate encoding, for a manual-override picker."""
    out = {}
    for enc in encodings:
        try:
            out[enc] = data.decode(enc)[:chars]
        except UnicodeDecodeError as exc:
            out[enc] = f"(invalid at byte {exc.start})"
    return out
