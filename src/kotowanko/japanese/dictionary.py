"""Offline EDRDG dictionaries. Only an explicit install contacts EDRDG."""

from __future__ import annotations

import fcntl
import gzip
import hashlib
import json
import os
import sqlite3
import urllib.request
import xml.etree.ElementTree as ET
import zlib
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

from .. import paths
from .romaji import Token, to_katakana

SCHEMA = 1
BASE = "http://ftp.edrdg.org/pub/Nihongo/"
# Approximate download sizes for display and sanity checks. Updated daily upstream.
SOURCES = {"JMdict": ("JMdict_e.gz", 10642947), "KANJIDIC2": ("kanjidic2.xml.gz", 1488571),
           "JMnedict": ("JMnedict.xml.gz", 12449019)}
LICENSE = ("JMdict, KANJIDIC2 and JMnedict © Electronic Dictionary Research and Development "
           "Group (EDRDG). Adapted into a local SQLite index under CC BY-SA 4.0 "
           "(https://creativecommons.org/licenses/by-sa/4.0/).")


@dataclass
class Sense:
    pos: list[str]
    glosses: list[str]
    misc: list[str]
    field: list[str]
    dialect: list[str]
    stagk: list[str]
    stagr: list[str]


@dataclass
class Entry:
    id: int
    kanji: list[str]
    readings: list[str]
    senses: list[Sense]
    priority: list[str]
    common: bool
    restrictions: dict[str, list[str]]  # reading -> allowed spellings, [] for kana only


@dataclass
class NameEntry:
    id: int
    kanji: list[str]
    readings: list[str]
    types: list[str]
    translations: list[str]


@dataclass
class KanjiInfo:
    literal: str
    meanings: list[str]
    on: list[str]
    kun: list[str]
    nanori: list[str]
    grade: int | None
    jlpt: int | None
    frequency: int | None
    strokes: int | None


def dict_dir() -> Path:
    return Path(os.environ.get("KOTOWANKO_DICT_DIR") or paths.data_dir() / "dicts" / "jmdict")


def _index():
    return dict_dir() / "jmdict.sqlite"


def _open():
    path = _index()
    if not path.is_file():
        raise FileNotFoundError(f"No dictionary at {path}. Run kotowanko dict install")
    return closing(sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True))


def info() -> dict:
    with _open() as db:
        meta = {k: json.loads(v) for k, v in db.execute("SELECT key,value FROM meta")}
    if meta.get("schema") != SCHEMA:
        raise FileNotFoundError("Dictionary needs rebuilding. Run kotowanko dict install")
    return dict(meta, path=str(_index()), index_bytes=_index().stat().st_size)


def available() -> tuple[bool, str]:
    try:
        return True, info()["path"]
    except (OSError, sqlite3.Error, ValueError) as exc:
        return False, str(exc)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def _check(cancel):
    if cancel and cancel.is_set():
        raise InterruptedError("Dictionary installation cancelled")


def _fetch(key, local, report, cancel):
    filename, estimate = SOURCES[key]
    part = dict_dir() / (filename + ".part")
    stamp = part.with_suffix(".version")
    if local:
        stat = local.stat()
        size = stat.st_size
        date = datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()
        version = f"{stat.st_ino}:{stat.st_mtime_ns}"
    else:
        opener = urllib.request.build_opener(_NoRedirect)
        url = BASE + filename
        with opener.open(urllib.request.Request(url, method="HEAD"), timeout=60) as res:
            size = int(res.headers.get("Content-Length", 0))
            date = res.headers.get("Last-Modified")
            version = res.headers.get("ETag") or date
            if not version or not estimate // 2 <= size <= 2 * estimate:
                raise RuntimeError(f"Unexpected metadata for {filename} ({size} bytes)")
    metadata = dict(bytes=size, date=date, source=local.name if local else url)
    have = part.stat().st_size if part.exists() else 0
    if have > size or not stamp.exists() or stamp.read_text() != version:
        part.unlink(missing_ok=True)
        stamp.write_text(version)
        have = 0
    if not size:
        raise ValueError(f"Empty source: {filename}")
    if have < size:
        if local:
            stream = local.open("rb")
            stream.seek(have)
        else:
            headers = {"Range": f"bytes={have}-", "If-Range": version} if have else {}
            stream = opener.open(urllib.request.Request(url, headers=headers), timeout=60)
        with stream:
            if not local:
                if stream.status == 200:
                    have = 0
                elif stream.status != 206 or stream.headers.get("Content-Range") != f"bytes {have}-{size-1}/{size}":
                    raise RuntimeError(f"Invalid download range for {filename}")
                if (stream.headers.get("ETag") or stream.headers.get("Last-Modified")) != version:
                    raise RuntimeError(f"{filename} changed during download. Retry installation")
            with part.open("ab" if have else "wb") as out:
                while chunk := stream.read(256 * 1024):
                    _check(cancel)
                    have += len(chunk)
                    if have > size:
                        raise RuntimeError(f"Oversized download for {filename}")
                    out.write(chunk)
                    report(have / size, f"Copying {filename}" if local else f"Downloading {filename}")
    if have != size:
        raise RuntimeError(f"Incomplete {filename}: {have}/{size} bytes")
    return part, metadata


def _texts(element, path):
    return [e.text for e in element.findall(path) if e.text]


def _character(db, e):
    literal = e.findtext("literal")
    group = "reading_meaning/rmgroup/"

    def number(key):
        value = e.findtext("misc/" + key)
        return int(value) if value else None

    data = [literal, [m.text for m in e.findall(group + "meaning") if not m.get("m_lang")],
            _texts(e, group + "reading[@r_type='ja_on']"), _texts(e, group + "reading[@r_type='ja_kun']"),
            _texts(e, "reading_meaning/nanori"), number("grade"), number("jlpt"), number("freq"),
            number("stroke_count")]
    db.execute("INSERT INTO kanji VALUES (?,?)", (literal, json.dumps(data, ensure_ascii=False)))


def _entry(db, e, names):
    seq = int(e.findtext("ent_seq"))
    forms = _texts(e, "k_ele/keb")
    readings = _texts(e, "r_ele/reb")
    if names:
        rank = 0
        data = [seq, forms, readings, _texts(e, "trans/name_type"), _texts(e, "trans/trans_det")]
    else:
        priority = sorted(set(_texts(e, "k_ele/ke_pri") + _texts(e, "r_ele/re_pri")))
        common = bool(set(priority) & {"news1", "ichi1", "spec1", "spec2", "gai1"})
        restrictions = {r.findtext("reb"): _texts(r, "re_restr") for r in e.findall("r_ele")
                        if r.find("re_restr") is not None or r.find("re_nokanji") is not None}
        senses, pos = [], []
        for s in e.findall("sense"):
            pos = _texts(s, "pos") or pos
            senses.append([pos] + [_texts(s, k) for k in ("gloss", "misc", "field", "dial", "stagk", "stagr")])
        data = [seq, forms, readings, senses, priority, common, restrictions]
        rank = int(common) * 2 + bool(priority)
    db.execute("INSERT INTO entries VALUES (?,?,?,?)", (names, seq, rank, json.dumps(data, ensure_ascii=False)))
    db.executemany("INSERT INTO forms VALUES (?,?,?,?)",
                   ((names, to_katakana(text), kind, seq) for kind, values in enumerate((forms, readings))
                    for text in values))


def _parse(db, key, path, report, cancel, local):
    tag = "character" if key == "KANJIDIC2" else "entry"
    count = 0
    size = path.stat().st_size
    with path.open("rb") as raw:
        compressed = raw.peek(2)[:2] == b"\x1f\x8b"
        if not compressed and not local:
            raise ValueError(f"Expected gzip for {key}")
        with gzip.GzipFile(fileobj=raw) if compressed else raw as stream:
            # ElementTree expands the internal DTD entities into their English descriptions.
            events = ET.iterparse(stream, events=("start", "end"))
            _, root = next(events)
            for event, e in events:
                if event != "end" or e.tag != tag:
                    continue
                if count % 1000 == 0:
                    _check(cancel)
                    report(raw.tell() / size, f"Indexing {key}")
                if tag == "character":
                    _character(db, e)
                else:
                    _entry(db, e, key == "JMnedict")
                count += 1
                root.clear()
    if not count:
        raise ValueError(f"No {key} records")
    return count


def _digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def install(progress=None, cancel=None, sources=None) -> Path:
    """Build once. For offline fixtures pass {JMdict, KANJIDIC2, JMnedict} -> XML or gzip paths."""
    folder = dict_dir()
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _check(cancel)
        fingerprints = {k: _digest(sources[k]) for k in SOURCES} if sources is not None else None
        if available()[0] and (sources is None or info().get("local_sha256") == fingerprints):
            return _index()
        tmp = folder / "building.sqlite"
        tmp.unlink(missing_ok=True)
        meta = dict(schema=SCHEMA, license=LICENSE, counts={}, sources={})
        if fingerprints:
            meta["local_sha256"] = fingerprints

        def report(fraction, stage):
            if progress:
                progress((step + fraction) / (2 * len(SOURCES) + 1), stage)

        try:
            with closing(sqlite3.connect(tmp)) as db:
                db.executescript("""
                    PRAGMA journal_mode=OFF;
                    PRAGMA synchronous=OFF;
                    CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
                    CREATE TABLE kanji(literal TEXT PRIMARY KEY, data TEXT);
                    CREATE TABLE entries(names INTEGER, seq INTEGER, rank INTEGER, data TEXT,
                                         PRIMARY KEY(names,seq)) WITHOUT ROWID;
                    CREATE TABLE forms(names INTEGER, text TEXT, kind INTEGER, seq INTEGER);
                """)
                for i, key in enumerate(SOURCES):
                    local = Path(sources[key]) if sources is not None else None
                    _check(cancel)
                    step = i * 2
                    path, meta["sources"][key] = _fetch(key, local, report, cancel)
                    step = i * 2 + 1
                    try:
                        meta["counts"][key] = _parse(db, key, path, report, cancel, local)
                    except (ET.ParseError, EOFError, gzip.BadGzipFile, zlib.error, ValueError) as exc:
                        path.unlink(missing_ok=True)
                        raise ValueError(f"Invalid {key}: {exc}") from exc
                _check(cancel)
                step = 2 * len(SOURCES)
                report(0, "Building search index")
                db.execute("CREATE INDEX search ON forms(names,text,kind,seq)")
                meta["built"] = datetime.now(timezone.utc).isoformat()
                db.executemany("INSERT INTO meta VALUES (?,?)", ((k, json.dumps(v)) for k, v in meta.items()))
                db.commit()
            _check(cancel)
            (folder / "LICENSE.txt").write_text(LICENSE + "\n" + "\n".join(
                s["source"] for s in meta["sources"].values()) + "\n", encoding="utf-8")
            tmp.replace(_index())
            for filename, _ in SOURCES.values():
                for suffix in (".part", ".version"):
                    (folder / (filename + suffix)).unlink(missing_ok=True)
            if progress:
                progress(1, "Dictionary ready")
            return _index()
        finally:
            tmp.unlink(missing_ok=True)


def _search(text, reading, limit, names):
    key = to_katakana(text)
    hint = to_katakana(reading or "")
    with _open() as db:
        rows = db.execute("""
            SELECT e.data FROM forms f JOIN entries e USING(names,seq)
            WHERE f.names=? AND f.text IN (?,?)
            GROUP BY f.seq
            ORDER BY min(CASE WHEN f.text=? THEN f.kind ELSE 2 END),
                     max(f.kind=1 AND f.text=?) DESC, e.rank DESC, f.seq LIMIT ?
        """, (names, key, hint, key, hint, limit))
        return [json.loads(row[0]) for row in rows]


def lookup(text: str, reading: str | None = None, limit: int = 20) -> list[Entry]:
    result = []
    for data in _search(text, reading, limit, False):
        data[3] = [Sense(*s) for s in data[3]]
        result.append(Entry(*data))
    return result


def dictionary_form(token: Token) -> str:
    return token.lemma.partition("-")[0] or token.surface


# UniDic part of speech → words that appear in the matching JMdict part-of-speech descriptions
_POS_KEYS = {"動詞": ("verb",), "形容詞": ("adjective (keiyoushi)",), "形状詞": ("adjectival noun",),
             "名詞": ("noun",), "代名詞": ("pronoun",), "副詞": ("adverb",), "助詞": ("particle",),
             "助動詞": ("auxiliary",), "連体詞": ("pre-noun",), "感動詞": ("interjection",),
             "接尾辞": ("suffix", "counter"), "接頭辞": ("prefix",), "接続詞": ("conjunction",)}
_FUNCTION_WORDS = ("助詞", "助動詞")


def _pos_matches(entry: Entry, keys: tuple[str, ...]) -> bool:
    return any(k in p.lower() for s in entry.senses for p in s.pos for k in keys)


def lookup_token(token: Token) -> list[Entry]:
    """Entries for a word as it appears in a line: dictionary form first, then the part of speech
    UniDic assigned decides between homographs (the auxiliary た is not 多 "multi-")."""
    lemma = dictionary_form(token)
    # Inflected readings (アッ for 会っ) can match unrelated interjections.
    if lemma == token.surface:
        hits = lookup(lemma, token.reading)
    else:
        hits = lookup(lemma)
        if hits and token.reading:
            hits.sort(key=lambda entry: token.reading not in map(to_katakana, entry.readings))
        hits = hits or lookup(token.surface, token.reading)
    keys = _POS_KEYS.get(token.pos1)
    if keys and hits:
        same = [e for e in hits if _pos_matches(e, keys)]
        if same:
            return same
        if token.pos1 in _FUNCTION_WORDS:
            return []  # better nothing than an unrelated content word for a particle or auxiliary
    return hits


def lookup_text(text: str, limit: int = 20) -> list[Entry]:
    """Exact lookup, else the dictionary form of the first content word (食べた → 食べる)."""
    hits = lookup(text, limit=limit)
    if hits:
        return hits
    from . import morph
    for t in morph.tokenize(text):
        if t.pos1 not in ("助詞", "助動詞", "補助記号", "記号", "空白"):
            return lookup_token(t)[:limit]
    return []


def kanji(char: str) -> KanjiInfo | None:
    with _open() as db:
        row = db.execute("SELECT data FROM kanji WHERE literal=?", (char,)).fetchone()
        return KanjiInfo(*json.loads(row[0])) if row else None


def names(text: str, reading: str | None = None) -> list[NameEntry]:
    return [NameEntry(*row) for row in _search(text, reading, -1, True)]


def name_reading(surface: str) -> str | None:
    """Heuristic: unanimous or at least 3/4 of exact spelling records agree."""
    votes = Counter(to_katakana(r) for n in names(surface) if surface in n.kanji for r in n.readings)
    if votes:
        reading, count = votes.most_common(1)[0]
        if 4 * count >= 3 * votes.total():
            return reading
    return None


def jisho_url(word: str) -> str:
    return "https://jisho.org/search/" + quote(word, safe="")
