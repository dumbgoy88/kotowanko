"""UniDic morphology via fugashi (MeCab).  Dictionary lives in XDG data, not the venv."""

from __future__ import annotations

import os
import threading
from pathlib import Path

from .. import paths
from .romaji import Token

_local = threading.local()


class MorphUnavailable(RuntimeError):
    pass


def unidic_dir(cfg: dict | None = None) -> Path:
    env = os.environ.get("KOTOWANKO_UNIDIC_DIR")
    if env:
        return Path(env)
    cfg = cfg or paths.load_config()
    configured = cfg.get("unidic_dir")
    if configured:
        return paths.expand(configured)
    return paths.data_dir() / "dicts" / "unidic-3.1.0"


def available() -> tuple[bool, str]:
    try:
        import fugashi  # noqa: F401
    except ImportError:
        return False, "fugashi is not installed in this environment"
    d = unidic_dir()
    if not (d / "sys.dic").is_file():
        return False, f"UniDic not found at {d}"
    return True, str(d)


def _tagger():
    tagger = getattr(_local, "tagger", None)
    if tagger is None:
        ok, where = available()
        if not ok:
            raise MorphUnavailable(where)
        import fugashi
        rc = Path(where) / "mecabrc"
        if not rc.exists():
            rc.write_text("# dummy\n")
        tagger = fugashi.Tagger(f'-d "{where}" -r "{rc}"')
        _local.tagger = tagger
    return tagger


def _feat(f, name: str) -> str:
    v = getattr(f, name, None)
    return "" if v in (None, "*") else str(v)


def tokenize(text: str, overrides: dict | None = None) -> list[Token]:
    """Tokenize one line.  ``overrides`` maps "offset:surface" -> kana reading."""
    overrides = overrides or {}
    out: list[Token] = []
    offset = 0
    for w in _tagger()(text):
        surf = w.surface
        pos = text.find(surf, offset)
        if pos >= 0:
            offset = pos + len(surf)
        f = w.feature
        tok = Token(surface=surf, kana=_feat(f, "kana"), pron=_feat(f, "pron"), pos1=_feat(f, "pos1"),
                    pos2=_feat(f, "pos2"), lemma=_feat(f, "lemma"))
        key = f"{pos}:{surf}"
        if key in overrides:
            tok.override = overrides[key]
        out.append(tok)
    return _fixups(out)


def _fixups(tokens: list[Token]) -> list[Token]:
    """Known UniDic short-unit splits that lose a sound change (rendaku)."""
    out: list[Token] = []
    for t in tokens:
        if out and t.surface == "日" and out[-1].surface.endswith("曜") and t.kana == "ヒ":
            p = out[-1]
            out[-1] = Token(p.surface + "日", p.kana + "ビ", (p.pron or p.kana) + "ビ", p.pos1, p.pos2,
                            p.lemma + "日", p.override)
            continue
        out.append(t)
    return out


def dictionary_version() -> str:
    try:
        return (unidic_dir() / "version").read_text().strip()
    except OSError:
        return "unknown"


os.environ.setdefault("MECABRC", "/dev/null")  # never read a system mecabrc
