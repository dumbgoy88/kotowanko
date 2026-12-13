"""Protected formatting tokens (ASS overrides, line breaks, HTML-ish tags).

Strategy: tokens at the very start/end of a line are *peeled off* before
translation and re-attached afterwards (they style the whole line).  Inline
tokens are replaced by numbered placeholders ⟦0⟧ ⟦1⟧…; the model output must
contain each placeholder exactly once or the line is flagged.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

TOKEN = re.compile(r"\{[^{}]*\}|\\[Nnh]|</?(?:i|b|u|s|font)(?:\s[^<>]*)?>", re.IGNORECASE)
PLACEHOLDER = re.compile(r"⟦(\d+)⟧")


@dataclass
class Protected:
    prefix: str
    body: str  # text with inline tokens replaced by placeholders
    suffix: str
    tokens: list[str] = field(default_factory=list)

    @property
    def has_inline(self) -> bool:
        return bool(self.tokens)


def protect(text: str) -> Protected:
    prefix = suffix = ""
    while True:
        m = TOKEN.match(text)
        if not m:
            break
        prefix += m.group(0)
        text = text[m.end():]
    while True:
        m = None
        for m2 in TOKEN.finditer(text):
            m = m2
        if not m or m.end() != len(text):
            break
        suffix = m.group(0) + suffix
        text = text[:m.start()]
    tokens: list[str] = []

    def repl(m: re.Match) -> str:
        tok = m.group(0)
        if tok in ("\\N", "\\n"):  # line breaks inside dialogue: let the model see a space
            tokens.append(tok)
            return f" ⟦{len(tokens) - 1}⟧ "
        tokens.append(tok)
        return f"⟦{len(tokens) - 1}⟧"

    body = TOKEN.sub(repl, text)
    return Protected(prefix, body.strip(), suffix, tokens)


def restore(p: Protected, translated: str) -> tuple[str, list[str]]:
    """Re-insert tokens; returns (text, problems)."""
    problems: list[str] = []
    found = [int(x) for x in PLACEHOLDER.findall(translated)]
    want = list(range(len(p.tokens)))
    if sorted(found) != want:
        missing = sorted(set(want) - set(found))
        extra = [f for f in found if f not in want or found.count(f) > 1]
        if missing:
            problems.append(f"lost formatting tokens: {' '.join(p.tokens[i] for i in missing)}")
        if extra:
            problems.append("duplicated or invented formatting placeholders")

    def back(m: re.Match) -> str:
        i = int(m.group(1))
        return p.tokens[i] if 0 <= i < len(p.tokens) else ""

    out = PLACEHOLDER.sub(back, translated)
    out = re.sub(r"\s*(\\[Nn])\s*", r"\1", out)
    return p.prefix + out.strip() + p.suffix, problems


def tokens_of(text: str) -> list[str]:
    return TOKEN.findall(text)
