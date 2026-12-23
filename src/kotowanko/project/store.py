"""Project storage: one SQLite file per project (``*.koto``).

Design rules enforced here:
* Raw recognition rows are immutable (SQLite triggers reject UPDATE/DELETE).
* Every editable segment has a stable UUID; splits/merges keep ``parent_ids``.
* Times are integer ticks with an explicit time base per row.
* Each user edit is one transaction plus a history row, so autosave is
  implicit, a crash loses at most the edit in flight, and undo/redo survive
  restarts.
* Changing Japanese text marks derived fields (romaji, translations) stale
  instead of rewriting them; manual or approved values are never replaced.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterator

from ..timebase import TimeBase

SCHEMA_VERSION = 1
APP_ID = 0x4B4F544F  # "KOTO"

REVIEW_STATES = ("new", "flagged", "edited", "approved", "deferred")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def new_id() -> str:
    return str(uuid.uuid4())


class ProjectError(RuntimeError):
    pass


class ProjectNotFound(ProjectError, FileNotFoundError):
    pass


@dataclass
class Segment:
    id: str
    source_id: str
    stream_index: int
    start_ticks: int
    end_ticks: int
    tb_num: int
    tb_den: int
    text_ja: str = ""
    speaker: str | None = None
    run_id: str | None = None
    raw_segment_id: str | None = None
    parent_ids: list[str] = field(default_factory=list)
    reading_overrides: dict = field(default_factory=dict)
    romaji: str | None = None
    romaji_stale: bool = False
    translations: dict = field(default_factory=dict)  # lang -> {text, state, stale, model, ...}
    formatting: dict = field(default_factory=dict)
    review_state: str = "new"
    flags: list[dict] = field(default_factory=list)  # {code, detail, heuristic: bool}
    locks: list[str] = field(default_factory=list)  # field names locked from automation
    deleted: bool = False
    seq: int = 0
    created_at: str = ""
    updated_at: str = ""
    version: int = 1

    @property
    def tb(self) -> TimeBase:
        return TimeBase(self.tb_num, self.tb_den)

    @property
    def start(self) -> Fraction:
        return self.tb.to_seconds(self.start_ticks)

    @property
    def end(self) -> Fraction:
        return self.tb.to_seconds(self.end_ticks)

    @property
    def duration(self) -> Fraction:
        return self.end - self.start

    def to_row(self) -> dict:
        row = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name in JSON_FIELDS:
                v = json.dumps(v, ensure_ascii=False)
            elif isinstance(v, bool):
                v = int(v)
            row[f.name] = v
        return row

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "Segment":
        kw = {}
        for f in fields(cls):
            v = row[f.name]
            if f.name in JSON_FIELDS:
                v = json.loads(v) if v else ({} if f.name in DICT_FIELDS else [])
            elif f.name in BOOL_FIELDS:
                v = bool(v)
            kw[f.name] = v
        return cls(**kw)

    def snapshot(self) -> dict:
        return self.to_row()


JSON_FIELDS = {"parent_ids", "reading_overrides", "translations", "formatting", "flags", "locks"}
DICT_FIELDS = {"reading_overrides", "translations", "formatting"}
BOOL_FIELDS = {"romaji_stale", "deleted"}
SEGMENT_COLUMNS = [f.name for f in fields(Segment)]

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS sources(
  id TEXT PRIMARY KEY,
  path TEXT NOT NULL,
  fingerprint TEXT NOT NULL,
  size INTEGER NOT NULL,
  mtime_ns INTEGER NOT NULL,
  probe_json TEXT NOT NULL,
  added_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs(
  id TEXT PRIMARY KEY,
  source_id TEXT NOT NULL REFERENCES sources(id),
  stream_index INTEGER NOT NULL,
  range_start_ticks INTEGER NOT NULL,
  range_end_ticks INTEGER,
  tb_num INTEGER NOT NULL,
  tb_den INTEGER NOT NULL,
  engine TEXT NOT NULL,
  model TEXT NOT NULL,
  model_version TEXT,
  preset TEXT,
  settings_json TEXT NOT NULL,
  audio_json TEXT,
  backend_json TEXT,
  status TEXT NOT NULL,
  error TEXT,
  started_at TEXT NOT NULL,
  finished_at TEXT
);

CREATE TABLE IF NOT EXISTS raw_segments(
  id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL REFERENCES runs(id),
  seq INTEGER NOT NULL,
  start_ticks INTEGER NOT NULL,
  end_ticks INTEGER NOT NULL,
  tb_num INTEGER NOT NULL,
  tb_den INTEGER NOT NULL,
  text TEXT NOT NULL,
  words_json TEXT,
  metrics_json TEXT
);
CREATE INDEX IF NOT EXISTS raw_by_run ON raw_segments(run_id, seq);

CREATE TRIGGER IF NOT EXISTS raw_immutable_u BEFORE UPDATE ON raw_segments
BEGIN SELECT RAISE(ABORT, 'raw recognition is immutable'); END;
CREATE TRIGGER IF NOT EXISTS raw_immutable_d BEFORE DELETE ON raw_segments
BEGIN SELECT RAISE(ABORT, 'raw recognition is immutable'); END;

CREATE TABLE IF NOT EXISTS segments(
  id TEXT PRIMARY KEY,
  source_id TEXT NOT NULL,
  stream_index INTEGER NOT NULL,
  start_ticks INTEGER NOT NULL,
  end_ticks INTEGER NOT NULL,
  tb_num INTEGER NOT NULL,
  tb_den INTEGER NOT NULL,
  text_ja TEXT NOT NULL DEFAULT '',
  speaker TEXT,
  run_id TEXT,
  raw_segment_id TEXT,
  parent_ids TEXT NOT NULL DEFAULT '[]',
  reading_overrides TEXT NOT NULL DEFAULT '{}',
  romaji TEXT,
  romaji_stale INTEGER NOT NULL DEFAULT 0,
  translations TEXT NOT NULL DEFAULT '{}',
  formatting TEXT NOT NULL DEFAULT '{}',
  review_state TEXT NOT NULL DEFAULT 'new',
  flags TEXT NOT NULL DEFAULT '[]',
  locks TEXT NOT NULL DEFAULT '[]',
  deleted INTEGER NOT NULL DEFAULT 0,
  seq INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  version INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS seg_by_source ON segments(source_id, deleted);

CREATE TABLE IF NOT EXISTS history(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  group_id INTEGER NOT NULL,
  label TEXT NOT NULL,
  segment_id TEXT NOT NULL,
  before_json TEXT,
  after_json TEXT,
  at TEXT NOT NULL,
  undone INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS hist_group ON history(group_id);
"""


class Project:
    """An open project.  Not thread-safe; use one instance per thread."""

    def __init__(self, path: str | Path, create: bool = False):
        self.path = Path(path)
        if create:
            if self.path.exists():
                raise ProjectError(f"refusing to overwrite existing project {self.path}")
            self.path.parent.mkdir(parents=True, exist_ok=True)
        elif not self.path.is_file():
            raise ProjectNotFound(f"project not found: {self.path}")
        self.db = sqlite3.connect(str(self.path), isolation_level=None, timeout=10)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        if create:
            self._create()
        self._check_and_migrate()

    # -- lifecycle -----------------------------------------------------------
    @classmethod
    def create(cls, path: str | Path, title: str | None = None) -> "Project":
        p = cls(path, create=True)
        p.set_meta("title", title or Path(path).stem)
        return p

    @classmethod
    def open(cls, path: str | Path) -> "Project":
        return cls(path)

    def close(self) -> None:
        try:
            self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        finally:
            self.db.close()

    def __enter__(self) -> "Project":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _create(self) -> None:
        with self.tx():
            for stmt in _split_sql(SCHEMA):
                self.db.execute(stmt)
            self.db.execute(f"PRAGMA application_id={APP_ID}")
            self.db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            self.set_meta("created_at", now())
            self.set_meta("app", "kotowanko")

    def _check_and_migrate(self) -> None:
        app_id = self.db.execute("PRAGMA application_id").fetchone()[0]
        if app_id != APP_ID:
            raise ProjectError(f"{self.path.name} is not a Kotowanko project")
        version = self.db.execute("PRAGMA user_version").fetchone()[0]
        if version > SCHEMA_VERSION:
            raise ProjectError(
                f"project schema v{version} is newer than this Kotowanko (v{SCHEMA_VERSION})")
        for target in range(version + 1, SCHEMA_VERSION + 1):
            MIGRATIONS[target](self)
            self.db.execute(f"PRAGMA user_version={target}")

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        if self.db.in_transaction:
            yield self.db
            return
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield self.db
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        else:
            self.db.execute("COMMIT")

    def checkpoint(self) -> None:
        """Fold the WAL into the main file (a durable on-disk checkpoint)."""
        self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def save_copy(self, dest: str | Path) -> Path:
        """Portable single-file copy (also used for 'duplicate project')."""
        dest = Path(dest)
        if dest.exists():
            raise ProjectError(f"refusing to overwrite {dest}")
        target = sqlite3.connect(str(dest))
        with target:
            self.db.backup(target)
        target.close()
        return dest

    # -- meta ------------------------------------------------------------------
    def set_meta(self, key: str, value: Any) -> None:
        self.db.execute("INSERT INTO meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                        (key, json.dumps(value, ensure_ascii=False)))

    def get_meta(self, key: str, default: Any = None) -> Any:
        row = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    # -- sources ---------------------------------------------------------------
    def add_source(self, path: Path, fingerprint: str, probe_json: dict) -> str:
        st = path.stat()
        row = self.db.execute("SELECT id FROM sources WHERE fingerprint=?", (fingerprint,)).fetchone()
        if row:
            self.db.execute("UPDATE sources SET path=?, size=?, mtime_ns=? WHERE id=?",
                            (str(path), st.st_size, st.st_mtime_ns, row[0]))
            return row[0]
        sid = new_id()
        self.db.execute(
            "INSERT INTO sources(id,path,fingerprint,size,mtime_ns,probe_json,added_at) VALUES(?,?,?,?,?,?,?)",
            (sid, str(path), fingerprint, st.st_size, st.st_mtime_ns,
             json.dumps(probe_json, ensure_ascii=False), now()))
        return sid

    def sources(self) -> list[sqlite3.Row]:
        return self.db.execute("SELECT * FROM sources ORDER BY added_at").fetchall()

    def source(self, source_id: str) -> sqlite3.Row:
        row = self.db.execute("SELECT * FROM sources WHERE id=?", (source_id,)).fetchone()
        if not row:
            raise ProjectError(f"unknown source {source_id}")
        return row

    def relink_source(self, source_id: str, new_path: Path, fingerprint: str) -> None:
        row = self.source(source_id)
        if row["fingerprint"] != fingerprint:
            raise ProjectError("the selected file does not match the original media fingerprint")
        st = new_path.stat()
        self.db.execute("UPDATE sources SET path=?, size=?, mtime_ns=? WHERE id=?",
                        (str(new_path), st.st_size, st.st_mtime_ns, source_id))

    # -- recognition runs ---------------------------------------------------------
    def start_run(self, *, source_id: str, stream_index: int, range_start_ticks: int,
                  range_end_ticks: int | None, tb: TimeBase, engine: str, model: str,
                  preset: str, settings: dict, audio: dict) -> str:
        rid = new_id()
        self.db.execute(
            """INSERT INTO runs(id,source_id,stream_index,range_start_ticks,range_end_ticks,tb_num,tb_den,
               engine,model,preset,settings_json,audio_json,status,started_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (rid, source_id, stream_index, range_start_ticks, range_end_ticks, tb.num, tb.den,
             engine, model, preset, json.dumps(settings, ensure_ascii=False),
             json.dumps(audio, ensure_ascii=False), "running", now()))
        return rid

    def finish_run(self, run_id: str, status: str, backend: dict | None = None,
                   model_version: str | None = None, error: str | None = None) -> None:
        self.db.execute("UPDATE runs SET status=?, backend_json=?, model_version=COALESCE(?,model_version), "
                        "error=?, finished_at=? WHERE id=?",
                        (status, json.dumps(backend or {}, ensure_ascii=False), model_version,
                         error, now(), run_id))

    def runs(self) -> list[sqlite3.Row]:
        return self.db.execute("SELECT * FROM runs ORDER BY started_at").fetchall()

    def add_raw_segment(self, run_id: str, seq: int, start_ticks: int, end_ticks: int,
                        tb: TimeBase, text: str, words: list | None, metrics: dict) -> str:
        rid = new_id()
        self.db.execute(
            "INSERT INTO raw_segments(id,run_id,seq,start_ticks,end_ticks,tb_num,tb_den,text,words_json,metrics_json)"
            " VALUES(?,?,?,?,?,?,?,?,?,?)",
            (rid, run_id, seq, start_ticks, end_ticks, tb.num, tb.den, text,
             json.dumps(words or [], ensure_ascii=False), json.dumps(metrics, ensure_ascii=False)))
        return rid

    def raw_segment(self, raw_id: str) -> sqlite3.Row | None:
        return self.db.execute("SELECT * FROM raw_segments WHERE id=?", (raw_id,)).fetchone()

    def raw_segments(self, run_id: str, every_pass: bool = False) -> list[sqlite3.Row]:
        """What a run heard, in order. Haas hears everything several times (``pass`` in the metrics); only the first
        time unless ``every_pass``, so that joining the texts gives the audio once."""
        rows = self.db.execute("SELECT * FROM raw_segments WHERE run_id=? ORDER BY seq", (run_id,)).fetchall()
        return rows if every_pass else [r for r in rows if not json.loads(r["metrics_json"] or "{}").get("pass")]

    # -- segments ----------------------------------------------------------------
    def insert_segment(self, seg: Segment) -> Segment:
        seg.created_at = seg.created_at or now()
        seg.updated_at = now()
        row = seg.to_row()
        cols = ",".join(SEGMENT_COLUMNS)
        qs = ",".join("?" for _ in SEGMENT_COLUMNS)
        self.db.execute(f"INSERT INTO segments({cols}) VALUES({qs})", [row[c] for c in SEGMENT_COLUMNS])
        return seg

    def _write_segment(self, seg: Segment) -> None:
        row = seg.to_row()
        sets = ",".join(f"{c}=?" for c in SEGMENT_COLUMNS if c != "id")
        self.db.execute(f"UPDATE segments SET {sets} WHERE id=?",
                        [row[c] for c in SEGMENT_COLUMNS if c != "id"] + [seg.id])

    def get_segment(self, seg_id: str) -> Segment:
        row = self.db.execute("SELECT * FROM segments WHERE id=?", (seg_id,)).fetchone()
        if not row:
            raise ProjectError(f"unknown segment {seg_id}")
        return Segment.from_row(row)

    def segments(self, source_id: str | None = None, include_deleted: bool = False,
                 *, include_hidden: bool = False) -> list[Segment]:
        q = "SELECT * FROM segments"
        cond, args = [], []
        if source_id:
            cond.append("source_id=?")
            args.append(source_id)
        if not include_deleted:
            cond.append("deleted=0")
        if cond:
            q += " WHERE " + " AND ".join(cond)
        segs = [Segment.from_row(r) for r in self.db.execute(q, args)]
        if not include_hidden:
            segs = [s for s in segs if not s.formatting.get('hidden')]
        segs.sort(key=lambda s: (s.start, s.end, s.seq))
        return segs

    # -- edits with history ------------------------------------------------------
    def _next_group(self) -> int:
        row = self.db.execute("SELECT COALESCE(MAX(group_id),0)+1 FROM history").fetchone()
        return row[0]

    def _record(self, group: int, label: str, seg_id: str, before: dict | None, after: dict | None) -> None:
        self.db.execute(
            "INSERT INTO history(group_id,label,segment_id,before_json,after_json,at) VALUES(?,?,?,?,?,?)",
            (group, label, seg_id,
             json.dumps(before, ensure_ascii=False) if before is not None else None,
             json.dumps(after, ensure_ascii=False) if after is not None else None, now()))

    @contextmanager
    def edit(self, label: str) -> Iterator["EditGroup"]:
        """Group several segment changes into one undoable, atomic edit."""
        with self.tx():
            # a new edit discards the redo branch
            self.db.execute("DELETE FROM history WHERE undone=1")
            group = EditGroup(self, self._next_group(), label)
            yield group

    def set_text(self, seg_id: str, text: str, label: str = "Edit Japanese") -> Segment:
        with self.edit(label) as g:
            seg = self.get_segment(seg_id)
            if seg.text_ja == text:
                return seg
            if "text_ja" in seg.locks:
                raise ProjectError("Japanese text is locked")
            before = seg.snapshot()
            seg.text_ja = text
            if seg.review_state in ("new", "flagged"):
                seg.review_state = "edited"
            _mark_derived_stale(seg)
            g.update(seg, before)
            return seg

    def set_review_state(self, seg_id: str, state: str) -> Segment:
        if state not in REVIEW_STATES:
            raise ProjectError(f"bad review state {state}")
        with self.edit(f"Mark {state}") as g:
            seg = self.get_segment(seg_id)
            before = seg.snapshot()
            seg.review_state = state
            g.update(seg, before)
            return seg

    def set_times(self, seg_id: str, start_ticks: int, end_ticks: int) -> Segment:
        if end_ticks <= start_ticks:
            raise ProjectError("segment end must be after start")
        with self.edit("Adjust timing") as g:
            seg = self.get_segment(seg_id)
            if "timing" in seg.locks:
                raise ProjectError("timing is locked")
            before = seg.snapshot()
            seg.start_ticks, seg.end_ticks = start_ticks, end_ticks
            if seg.review_state in ("new", "flagged"):
                seg.review_state = "edited"  # retimed by hand: re-recognition must keep it
            g.update(seg, before)
            return seg

    def set_locks(self, seg_id: str, locks: list[str]) -> Segment:
        """Protect fields (e.g. "timing", "text_ja", "romaji") from automation; undoable."""
        with self.edit("Change locks") as g:
            seg = self.get_segment(seg_id)
            if sorted(seg.locks) == sorted(set(locks)):
                return seg
            before = seg.snapshot()
            seg.locks = sorted(set(locks))
            g.update(seg, before)
            return seg

    def split(self, seg_id: str, at_ticks: int, text_cut: int) -> tuple[Segment, Segment]:
        """Split at a time (ticks in the segment's base) and a text index."""
        with self.edit("Split segment") as g:
            seg = self.get_segment(seg_id)
            if not seg.start_ticks < at_ticks < seg.end_ticks:
                raise ProjectError("split point must fall inside the segment")
            before = seg.snapshot()
            seg.deleted = True
            g.update(seg, before)
            parts = []
            for (s, e, txt) in ((seg.start_ticks, at_ticks, seg.text_ja[:text_cut]),
                                (at_ticks, seg.end_ticks, seg.text_ja[text_cut:])):
                child = Segment(id=new_id(), source_id=seg.source_id, stream_index=seg.stream_index,
                                start_ticks=s, end_ticks=e, tb_num=seg.tb_num, tb_den=seg.tb_den,
                                text_ja=txt.strip(), speaker=seg.speaker, run_id=seg.run_id,
                                raw_segment_id=seg.raw_segment_id, parent_ids=[seg.id],
                                review_state="edited", formatting=dict(seg.formatting),
                                translations={})
                _mark_derived_stale(child)
                g.insert(child)
                parts.append(child)
            return parts[0], parts[1]

    def merge(self, seg_ids: list[str], joiner: str = "") -> Segment:
        with self.edit("Merge segments") as g:
            segs = sorted((self.get_segment(i) for i in seg_ids), key=lambda s: s.start)
            if len(segs) < 2:
                raise ProjectError("select at least two segments to merge")
            tb = segs[0].tb
            if any(s.tb != tb for s in segs):
                raise ProjectError("cannot merge segments with different time bases")
            for s in segs:
                before = s.snapshot()
                s.deleted = True
                g.update(s, before)
            merged = Segment(id=new_id(), source_id=segs[0].source_id, stream_index=segs[0].stream_index,
                             start_ticks=min(s.start_ticks for s in segs),
                             end_ticks=max(s.end_ticks for s in segs), tb_num=tb.num, tb_den=tb.den,
                             text_ja=joiner.join(s.text_ja for s in segs), speaker=segs[0].speaker,
                             run_id=segs[0].run_id, parent_ids=[s.id for s in segs], review_state="edited")
            _mark_derived_stale(merged)
            g.insert(merged)
            return merged

    def can_undo(self) -> bool:
        return self.db.execute("SELECT 1 FROM history WHERE undone=0 LIMIT 1").fetchone() is not None

    def can_redo(self) -> bool:
        return self.db.execute("SELECT 1 FROM history WHERE undone=1 LIMIT 1").fetchone() is not None

    def undo(self) -> str | None:
        with self.tx():
            row = self.db.execute("SELECT MAX(group_id), label FROM history WHERE undone=0").fetchone()
            if row[0] is None:
                return None
            group = row[0]
            label = self.db.execute("SELECT label FROM history WHERE group_id=? LIMIT 1", (group,)).fetchone()[0]
            for h in self.db.execute("SELECT * FROM history WHERE group_id=? ORDER BY id DESC", (group,)).fetchall():
                self._apply_snapshot(h["segment_id"], h["before_json"])
            self.db.execute("UPDATE history SET undone=1 WHERE group_id=?", (group,))
            return label

    def redo(self) -> str | None:
        with self.tx():
            row = self.db.execute("SELECT MIN(group_id) FROM history WHERE undone=1").fetchone()
            if row[0] is None:
                return None
            group = row[0]
            label = self.db.execute("SELECT label FROM history WHERE group_id=? LIMIT 1", (group,)).fetchone()[0]
            for h in self.db.execute("SELECT * FROM history WHERE group_id=? ORDER BY id", (group,)).fetchall():
                self._apply_snapshot(h["segment_id"], h["after_json"])
            self.db.execute("UPDATE history SET undone=0 WHERE group_id=?", (group,))
            return label

    def _apply_snapshot(self, seg_id: str, snap_json: str | None) -> None:
        if snap_json is None:  # segment did not exist on this side
            self.db.execute("DELETE FROM segments WHERE id=?", (seg_id,))
            return
        snap = json.loads(snap_json)
        exists = self.db.execute("SELECT 1 FROM segments WHERE id=?", (seg_id,)).fetchone()
        cols = SEGMENT_COLUMNS
        if exists:
            sets = ",".join(f"{c}=?" for c in cols if c != "id")
            self.db.execute(f"UPDATE segments SET {sets} WHERE id=?", [snap[c] for c in cols if c != "id"] + [seg_id])
        else:
            self.db.execute(f"INSERT INTO segments({','.join(cols)}) VALUES({','.join('?' for _ in cols)})",
                            [snap[c] for c in cols])

    def history(self, limit: int = 50) -> list[sqlite3.Row]:
        return self.db.execute("SELECT group_id, label, MIN(at) at, undone, COUNT(*) n FROM history "
                               "GROUP BY group_id ORDER BY group_id DESC LIMIT ?", (limit,)).fetchall()


class EditGroup:
    def __init__(self, project: Project, group: int, label: str):
        self.p, self.group, self.label = project, group, label

    def update(self, seg: Segment, before: dict) -> None:
        seg.version += 1
        seg.updated_at = now()
        self.p._write_segment(seg)
        self.p._record(self.group, self.label, seg.id, before, seg.snapshot())

    def insert(self, seg: Segment) -> None:
        self.p.insert_segment(seg)
        self.p._record(self.group, self.label, seg.id, None, seg.snapshot())


def _mark_derived_stale(seg: Segment) -> None:
    if seg.romaji is not None and "romaji" not in seg.locks:
        seg.romaji_stale = True
    for lang, tr in seg.translations.items():
        if isinstance(tr, dict):
            tr["stale"] = True  # approved/manual text is kept; only flagged for review


def _split_sql(script: str) -> list[str]:
    """Split the schema on ';' while keeping trigger bodies intact."""
    out, buf, depth = [], [], 0
    for line in script.splitlines():
        stripped = line.strip().upper()
        buf.append(line)
        if stripped.startswith("CREATE TRIGGER"):
            depth = 1
        if depth and stripped.endswith("END;"):
            depth = 0
            out.append("\n".join(buf))
            buf = []
            continue
        if not depth and line.rstrip().endswith(";"):
            out.append("\n".join(buf))
            buf = []
    rest = "\n".join(buf).strip()
    if rest:
        out.append(rest)
    return [s for s in (x.strip() for x in out) if s]


def _migrate_to_1(p: Project) -> None:  # schema created fresh at v1
    for stmt in _split_sql(SCHEMA):
        p.db.execute(stmt)


MIGRATIONS = {1: _migrate_to_1}
