"""Validation of model translations.  Problems are reported, never auto-fixed."""

from __future__ import annotations

import re

_JA = re.compile(r"[぀-ヿ一-鿿]")
_LOOP = re.compile(r"(.{2,20}?)\1{4,}")


def check_line(source: str, output: str, target: str = "en") -> list[str]:
    problems: list[str] = []
    out = (output or "").strip()
    src = (source or "").strip()
    if not out:
        return ["blank translation"]
    if out == src and _JA.search(src):
        problems.append("output is identical to the Japanese source (untranslated)")
    if target != "ja":
        ja = len(_JA.findall(out))
        letters = sum(1 for c in out if c.isalpha())
        if letters and ja / letters > 0.3:
            problems.append("output is mostly Japanese script")
    if _LOOP.search(out):
        problems.append("repetition loop in output")
    if len(src) >= 2 and len(out) > 12 * len(src) + 40:
        problems.append("output is suspiciously long for the source")
    for marker in ("<|plamo", "<|im_", "</s>", "```"):
        if marker in out:
            problems.append(f"model control text leaked ({marker})")
            break
    return problems


def check_batch(requested: list[str], returned: list[tuple[str, str]]) -> dict:
    """Validate an ID-keyed batch.  Returns ok ids and per-category problems."""
    req = list(requested)
    seen: dict[str, int] = {}
    order = []
    for rid, _ in returned:
        seen[rid] = seen.get(rid, 0) + 1
        order.append(rid)
    missing = [r for r in req if r not in seen]
    duplicate = [r for r, n in seen.items() if n > 1]
    invented = [r for r in seen if r not in req]
    in_req = [r for r in order if r in req]
    reordered = in_req != [r for r in req if r in seen] and not duplicate
    blank = [rid for rid, txt in returned if rid in req and not (txt or "").strip()]
    bad = set(missing) | set(duplicate) | set(blank)
    ok = [r for r in req if r not in bad]
    return {"ok": ok, "missing": missing, "duplicate": duplicate, "invented": invented,
            "reordered": reordered, "blank": blank}
