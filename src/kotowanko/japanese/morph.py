"""UniDic morphology via fugashi (MeCab).  Dictionary lives in XDG data, not the venv."""

from __future__ import annotations

import os
import re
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
    # MeCab skips ASCII spaces and may then join words across them (ホラ 蓋 → 法螺貝 "horagai"); a space in
    # Japanese text marks a phrase break, so each chunk between spaces is tokenized on its own
    for chunk in re.findall(r"[^ \t\r\n]+", text):
        for w in _tagger()(chunk):  # nodes are read before the next parse reuses MeCab's buffers
            surf = w.surface
            pos = text.find(surf, offset)
            if pos >= 0:
                offset = pos + len(surf)
            f = w.feature
            tok = Token(surface=surf, kana=_feat(f, "kana"), pron=_feat(f, "pron"), pos1=_feat(f, "pos1"),
                        pos2=_feat(f, "pos2"), lemma=_feat(f, "lemma"), offset=pos, cform=_feat(f, "cForm"),
                        pos3=_feat(f, "pos3"), pos4=_feat(f, "pos4"), unk=bool(getattr(w, "is_unk", False)))
            tok.override = overrides.get(f"{pos}:{surf}")
            out.append(tok)
    return _fixups(out, overrides)


_HIKI = set("24579二四五七九２４５７９")  # にひき, よんひき, ごひき, ななひき, きゅうひき


# UniDic cuts お母さん into お + 母 + さん and reads 母 on its own: "Ohaha-san"
_FAMILY = {"母": ("カア", "カー"), "父": ("トウ", "トー"), "兄": ("ニイ", "ニー"), "姉": ("ネエ", "ネー")}
_CALLED = {"さん", "ちゃん", "様", "さま", "サン", "チャン", "くん", "君"}
# Readings UniDic prefers in print, against what people say. On 35 songs with hand-made romaji 私 was sung watashi 15
# times and watakushi never, 明日 ashita six times and asu once
_SPOKEN = {("私", "ワタクシ"): "ワタシ", ("明日", "アス"): "アシタ", ("木の下", "コノシタ"): "キノシタ"}
# 下 after の is もと under a name or a law, した under a thing
_THINGS = {"木", "空", "星", "月", "太陽", "青空", "夜空", "星空", "机", "雨", "傘", "屋根", "橋", "桜", "光", "ベッド", "階段", "床", "山",
           "石", "雪", "岩", "崖", "テーブル", "明かり", "灯り", "布団", "枕", "地面", "土", "水", "海", "服", "椅子", "目", "鼻", "足", "腕", "顔",
           "花", "雲", "虹", "葉", "窓", "樹", "車", "街灯"}


def _spoken(tokens: list[Token]) -> None:
    """Words read the way they are said, in place. Readings you set yourself come first either way."""
    for i, t in enumerate(tokens):
        after = tokens[i + 1].surface if i + 1 < len(tokens) else ""
        if t.surface in _FAMILY and after in _CALLED:
            t.kana, t.pron = _FAMILY[t.surface]
        elif t.surface == "姉" and t.kana in ("ネー", "ネエ", "ネ"):
            t.kana = t.pron = "アネ"
        elif (t.surface, t.kana) in _SPOKEN:
            t.kana = t.pron = _SPOKEN[t.surface, t.kana]
        elif t.surface == "下" and t.kana == "モト" and i > 1 and tokens[i - 1].surface == "の" \
                and tokens[i - 2].surface in _THINGS:
            t.kana = t.pron = "シタ"
        elif t.surface == "一日" and t.kana == "ツイタチ" and not (i and tokens[i - 1].surface.endswith("月")):
            t.kana = t.pron = "イチニチ"


def _fixups(tokens: list[Token], overrides: dict | None = None) -> list[Token]:
    """Known UniDic short-unit readings that lose or gain a sound change."""
    _spoken(tokens)
    overrides = overrides or {}
    out: list[Token] = []
    for t in tokens:
        if out and t.surface == "日" and out[-1].surface.endswith("曜") and t.kana == "ヒ":
            p = out[-1]
            merged = Token(p.surface + "日", p.kana + "ビ", (p.pron or p.kana) + "ビ", p.pos1, p.pos2,
                           p.lemma + "日", None, p.offset)
            whole = overrides.get(f"{p.offset}:{merged.surface}")
            if whole:
                merged.override = whole
            elif p.override or t.override:  # keep explicit component readings
                merged.override = (p.override or p.kana) + (t.override or "ビ")
            out[-1] = merged
            continue
        if out and t.surface == "匹" and t.kana in ("ピキ", "ビキ") and out[-1].surface[-1:] in _HIKI \
                and not t.override:
            t.kana = t.pron = "ヒキ"
        out.append(t)
    return out


def dictionary_version() -> str:
    try:
        return (unidic_dir() / "version").read_text().strip()
    except OSError:
        return "unknown"


UNIDIC_URL = "https://cotonoha-dic.s3-ap-northeast-1.amazonaws.com/unidic-3.1.0.zip"
UNIDIC_INFO = {"url": UNIDIC_URL, "version": "3.1.0+2021-08-31", "download_bytes": 525943040,
               "disk_mib": 775, "license": "BSD-3-Clause / LGPL-2.1 / GPL-2.0 (choose one; Kotowanko uses BSD)",
               "source": "UniDic (NINJAL) via the unidic-py project's mirror"}


def install_unidic(dest: Path | None = None, progress=None) -> Path:
    """Download and unpack UniDic 3.1 into the XDG data dir (resumable via .part)."""
    import shutil
    import urllib.request
    import zipfile
    dest = dest or (paths.data_dir() / "dicts" / "unidic-3.1.0")
    if (dest / "sys.dic").is_file():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.parent / "unidic-3.1.0.zip.part"
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(UNIDIC_URL, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab" if have else "wb") as f:
        if have and r.status != 206:  # server ignored the range: restart
            f.truncate(0)
            have = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            have += len(chunk)
            if progress:
                progress(have / UNIDIC_INFO["download_bytes"], "downloading UniDic")
    if part.stat().st_size != UNIDIC_INFO["download_bytes"]:
        raise RuntimeError(f"download size {part.stat().st_size} != expected {UNIDIC_INFO['download_bytes']}")
    tmp = dest.parent / "unidic-extract"
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(part) as z:
        for name in z.namelist():  # zip-slip guard
            if name.startswith("/") or ".." in Path(name).parts:
                raise RuntimeError(f"unsafe path in archive: {name}")
        z.extractall(tmp)
    inner = next(p for p in tmp.iterdir() if p.is_dir())
    for big in ("matrix.def", "lex.csv"):
        (inner / big).unlink(missing_ok=True)  # not used at runtime
    (inner / "version").write_text("unidic-" + UNIDIC_INFO["version"])
    (inner / "mecabrc").write_text("# dummy\n")
    inner.rename(dest)
    shutil.rmtree(tmp, ignore_errors=True)
    part.unlink()
    return dest


os.environ.setdefault("MECABRC", "/dev/null")  # never read a system mecabrc
