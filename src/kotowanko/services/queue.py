"""Persistent subtitle queue. Connections are short-lived so a GUI can poll during a run."""

from __future__ import annotations

import fcntl
import json
import errno
import os
import sqlite3
import threading
from contextlib import closing, contextmanager, suppress
from pathlib import Path

from .. import paths
from ..media.extract import Cancelled
from ..media.probe import fingerprint
from ..project.store import Project, new_id, now
from ..translate.server import get_model
from . import export, glossary, pipeline
from .translate import TranslationSession

APP_ID = 0x4B4F5451  # KOTQ
SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE items(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_id TEXT NOT NULL, batch_name TEXT NOT NULL,
    media TEXT NOT NULL, fingerprint TEXT NOT NULL, options TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'queued' CHECK(state IN
        ('queued','recognising','recognised','translating','done','failed','cancelled')),
    attempts INTEGER NOT NULL DEFAULT 0, error TEXT,
    recognised INTEGER NOT NULL DEFAULT 0,
    staging TEXT NOT NULL, result TEXT,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
)
"""


def _options(options):
    opts = dict(options)
    formats = list(dict.fromkeys(opts.pop("formats", ("srt",))))
    if not formats or not set(formats) <= set(export.FORMATS):
        raise ValueError(f"Expected subtitle formats from {export.FORMATS}")
    model = opts.pop("model", None)
    job = pipeline.SubtitleJob(media=Path(), **opts)
    if not job.languages or isinstance(job.languages, str) or any(not lang or "/" in lang for lang in job.languages):
        raise ValueError("Invalid subtitle languages")
    data = vars(job)
    del data["media"]
    data["languages"] = list(dict.fromkeys(job.languages))
    for key in ("output_dir", "project"):
        if data[key]:
            data[key] = str(Path(data[key]).resolve())
    return json.dumps(dict(data, formats=formats, model=model), sort_keys=True)


def _job(item):
    opts = item["options"].copy()
    opts.pop("formats")
    opts.pop("model")
    opts["languages"] = tuple(opts["languages"])
    for key in ("output_dir", "project"):
        if opts[key]:
            opts[key] = Path(opts[key])
    return pipeline.SubtitleJob(media=Path(item["media"]), **opts)


def _decode(row):
    item = dict(row)
    item["options"] = json.loads(item["options"])
    item["result"] = json.loads(item["result"]) if item["result"] else None
    item["files"] = item["result"]["files"] if item["result"] else []
    return item


def _destinations(item, job):
    return [pipeline.subtitle_path(job.media, lang, job.output_dir, fmt)
            for fmt in item["options"]["formats"] for lang in job.languages]


def _files_gone(item):
    """A finished item whose subtitle files were deleted or moved since: adding it again makes them again."""
    return not all(d.exists() for d in _destinations(item, _job(item)))


def _stage(item, job):
    return (job.output_dir or job.media.parent) / item["staging"]


def _cleanup(item):
    job = _job(item)
    stage = _stage(item, job)
    if stage.is_dir() and not stage.is_symlink():
        # Only remove our own outputs, including interrupted atomic writes.
        names = {p.name for p in _destinations(item, job)}
        names.update(pipeline.subtitle_path(job.media, lang).name for lang in job.languages)
        for path in stage.iterdir():
            if (path.name in names or path.name.removesuffix(".publish") in names
                    or (path.name.endswith(".tmp") and path.name.rsplit(".", 2)[0][1:] in names)):
                path.unlink()
        stage.rmdir()


def _check_input(item, job):
    if fingerprint(job.media) != item["fingerprint"]:
        raise RuntimeError("Media changed since it was queued. Remove and add it again.")
    if item["result"]:
        return
    for dest in _destinations(item, job):
        if dest.resolve() == job.media:
            raise FileExistsError("refusing to overwrite the source media")
        if not job.overwrite and (dest.exists() or dest.is_symlink()):
            raise FileExistsError(f"subtitle file already exists (choose overwrite): {dest}")
    # Default project names use only the stem. Don't borrow another season's
    # recognition if two folders both contain e.g. 01.mkv.
    project = pipeline._project_path(job)
    if project.exists():
        with Project.open(project) as p:
            sources = p.sources()
            if sources and not any(s["fingerprint"] == item["fingerprint"] for s in sources):
                raise RuntimeError(f"Project belongs to different media: {project}")


def _render(item, job, progress, session):
    """The one-step pipeline produces SRT. Other formats use the same saved project."""
    job.recognise = "if-needed"
    result = pipeline.make_subtitles(job, progress, None, session).to_json()
    formats = item["options"]["formats"]
    if formats != ["srt"]:
        files = []
        with Project.open(Path(result["project"])) as project:
            sid = next((s["id"] for s in project.sources() if s["fingerprint"] == item["fingerprint"]), None)
            if sid is None:
                raise RuntimeError("Media missing from the recognised project")
            for fmt in formats:
                if fmt == "srt":
                    files.extend(result["files"])
                    continue
                for lang in job.languages:
                    dest = pipeline.subtitle_path(job.media, lang, job.output_dir, fmt)
                    files.append(export.export(project, fmt, dest, lang, sid).to_json())
        result["files"] = files
    return result



_NO_LINKS = {errno.EPERM, errno.EOPNOTSUPP, errno.ENOTSUP, errno.EXDEV, errno.EMLINK, errno.ENOSYS}


def _publish(source: Path, dest: Path, stage: Path, overwrite: bool) -> None:
    """Put a staged file in place: never clobber unless ``overwrite``, never leave a half file.

    Hard links make this atomic and keep the staged copy for crash recovery. Filesystems without
    them (exFAT, some network shares) fall back to an exclusive create or a copy plus atomic rename.
    """
    try:
        if overwrite:
            tmp = stage / (dest.name + ".publish")  # retain the staged inode even across a crash
            tmp.unlink(missing_ok=True)
            os.link(source, tmp)
            tmp.replace(dest)
        else:
            os.link(source, dest)
        return
    except OSError as exc:
        if exc.errno not in _NO_LINKS:
            raise
    data = source.read_bytes()
    if overwrite:
        tmp = dest.with_name(f".{dest.name}.kotowanko-publish")
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(dest)
    else:
        with open(dest, "xb") as f:  # exclusive: an existing file is never replaced
            f.write(data)
            f.flush()
            os.fsync(f.fileno())

class _Sessions:
    """Keep one model warm across episodes. A GUI may lend its existing session."""

    def __init__(self, supplied):
        self.supplied = supplied
        self.owned = None
        self.model = None

    def for_item(self, item, job):
        if item["result"] or all(lang in ("ja", "romaji", "hiragana", "katakana", "furigana") for lang in job.languages):
            return None
        model = item["options"]["model"]
        if self.supplied is not None and (not model or self.supplied.model.id == model):
            return self.supplied
        if self.owned is None or model != self.model:
            self.close()
            self.owned = TranslationSession(get_model(model))
            self.model = model
        return self.owned

    def close(self):
        if self.owned is not None:
            self.owned.close()
            self.owned = None


class Queue:
    def __init__(self, path=None):
        self.path = Path(path) if path else paths.data_dir() / "queue.sqlite"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            app = db.execute("PRAGMA application_id").fetchone()[0]
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if not app and not version and not db.execute("SELECT 1 FROM sqlite_master").fetchone():
                db.execute(_SCHEMA)
                db.execute("CREATE INDEX media_lookup ON items(media, fingerprint)")
                db.execute(f"PRAGMA application_id={APP_ID}")
                db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            elif (app, version) != (APP_ID, SCHEMA_VERSION):
                raise RuntimeError(f"Not a supported Kotowanko queue (version {version}): {self.path}")
            db.commit()
            db.execute("PRAGMA journal_mode=WAL")

    def _connect(self):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        return db

    @contextmanager
    def _locked(self):
        with self.path.with_suffix(".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("Another runner is already processing this queue") from None
            yield

    def add(self, files, options, batch_name=None):
        """Return added and skipped item IDs in input order within each group."""
        opts = _options(options)
        media = [Path(f).resolve() for f in files]
        inputs = [(str(f), fingerprint(f)) for f in media]
        batch = new_id()
        name = batch_name or (glossary.series_from_filename(media[0]) if media else "")
        added, skipped = [], []
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            for path, digest in inputs:
                row = db.execute("""SELECT * FROM items WHERE media=? AND fingerprint=?
                                    AND options=? ORDER BY id DESC LIMIT 1""", (path, digest, opts)).fetchone()
                if row and not (row["state"] == "done" and (options.get("overwrite") or _files_gone(_decode(row)))):
                    skipped.append(row["id"])
                    continue
                stamp = now()
                cur = db.execute("""INSERT INTO items(batch_id,batch_name,media,fingerprint,options,
                                    staging,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?)""",
                                 (batch, name, path, digest, opts, ".kotowanko-" + new_id(), stamp, stamp))
                added.append(cur.lastrowid)
        return {"batch_id": batch, "added": added, "skipped": skipped}

    def list(self):
        with closing(self._connect()) as db:
            return [_decode(r) for r in db.execute("SELECT * FROM items ORDER BY id")]

    def get(self, item_id):
        with closing(self._connect()) as db:
            row = db.execute("SELECT * FROM items WHERE id=?", (item_id,)).fetchone()
            if row is None:
                raise KeyError(f"No queue item {item_id}")
            return _decode(row)

    def _execute(self, sql, params=()):
        with closing(self._connect()) as db, db:
            return db.execute(sql, params).rowcount

    def remove(self, item_id):
        with self._locked():
            _cleanup(self.get(item_id))
            return self._execute("DELETE FROM items WHERE id=?", (item_id,))

    def clear_done(self):
        with self._locked():
            return self._execute("DELETE FROM items WHERE state='done'")

    def retry_failed(self, item_id=None):
        """Queue the failed items again, or only the one given."""
        with self._locked():
            return self._execute("""UPDATE items SET state=CASE WHEN recognised THEN 'recognised'
                                    ELSE 'queued' END,error=NULL,updated_at=? WHERE state='failed'
                                    AND (? IS NULL OR id=?)""", (now(), item_id, item_id))

    def _state(self, item, state, error=None):
        self._execute("""UPDATE items SET state=?,error=?,updated_at=?,recognised=?,attempts=?,result=?
                         WHERE id=?""", (state, error, now(), item["recognised"], item["attempts"],
                                         json.dumps(item["result"]) if item["result"] else None, item["id"]))
        item["state"], item["error"] = state, error

    def _export(self, item, job, progress, session):
        # Keep verified files until all destinations are published. A hard link
        # gives atomic no-clobber and lets a restart identify our own output.
        stage = _stage(item, job)
        dests = _destinations(item, job)
        if not item["result"]:
            _cleanup(item)
            stage.mkdir(parents=True)
            job.output_dir = stage
            result = _render(item, job, progress, session)
            for out, dest in zip(result["files"], dests, strict=True):
                if Path(out["path"]) != stage / dest.name:
                    raise RuntimeError(f"Unexpected subtitle path: {out['path']}")
                out["path"] = str(dest)
            item["result"] = result
            self._state(item, "translating")
        for dest in dests:
            source = stage / dest.name
            if dest.exists() and not dest.is_symlink() and source.samefile(dest):
                continue
            _publish(source, dest, stage, job.overwrite)
        self._state(item, "done")
        # A cleanup error must never roll a published item back into retry.
        with suppress(OSError):
            _cleanup(item)

    def run(self, progress=None, cancel=None, session=None, *, ids=None, on_item=None):
        """Run a snapshot. progress(fraction, message) is per step, on_item(item) reports transitions.

        Cancellation takes effect between steps. The caller owns any supplied session.
        """
        cancel = cancel or threading.Event()
        progress = progress or (lambda f, message: None)
        with self._locked(), closing(_Sessions(session)) as sessions:
            self._execute("""UPDATE items SET state=CASE WHEN recognised THEN 'recognised' ELSE 'queued' END,
                             updated_at=? WHERE state IN ('recognising','translating','cancelled')""", (now(),))
            items = [i for i in self.list() if (ids is None or i["id"] in ids)
                     and i["state"] in ("queued", "recognised")]
            started = set()
            for ready, phase in (("queued", "recognising"), ("recognised", "translating")):
                for item in items:
                    if item["state"] != ready:
                        continue
                    if cancel.is_set():
                        return self._report(items, True)
                    if item["id"] not in started:
                        item["attempts"] += 1
                        started.add(item["id"])
                    self._state(item, phase)
                    if on_item:
                        on_item(self.get(item["id"]))
                    try:
                        job = _job(item)
                        _check_input(item, job)
                        if phase == "recognising":
                            pipeline.preflight(job, item["options"]["model"])
                            pipeline.recognise(job, progress, None)
                            item["recognised"] = True
                            self._state(item, "recognised")
                        else:
                            self._export(item, job, progress, sessions.for_item(item, job))
                    except Cancelled:
                        self._state(item, "cancelled")
                        if on_item:
                            on_item(self.get(item["id"]))
                        return self._report(items, True)
                    except (RuntimeError, OSError, ValueError, KeyError, sqlite3.Error) as exc:
                        self._state(item, "failed", str(exc))
                    if on_item:
                        on_item(self.get(item["id"]))
            return self._report(items, cancel.is_set())

    @staticmethod
    def _report(items, cancelled):
        return {"done": [i["result"] for i in items if i["state"] == "done"],
                "failed": [{"media": i["media"], "error": i["error"]} for i in items if i["state"] == "failed"],
                "cancelled": cancelled}
