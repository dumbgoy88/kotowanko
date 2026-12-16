"""Background jobs the pages run on a QThread (inference never runs on the GUI thread)."""

from __future__ import annotations

import threading
from pathlib import Path

from PySide6.QtCore import QObject, Signal, Slot

from ..media.extract import Cancelled
from ..services import transcribe as tsvc
from ..services import translate as trsvc
from ..translate.server import get_model


MEDIA_FILTER = ("Media (*.mkv *.mp4 *.avi *.mov *.webm *.mpg *.mpeg *.ts *.m2ts *.vob *.wmv *.flv *.ogm "
                "*.wav *.flac *.mp3 *.aac *.m4a *.ogg *.opus *.wma *.ape);;All files (*)")


class TranscribeJob(QObject):
    progress = Signal(float, str)
    finished = Signal(object)
    failed = Signal(str, bool)  # message, cancelled

    def __init__(self, req: tsvc.TranscribeRequest):
        super().__init__()
        self.req = req
        self.cancel = threading.Event()

    @Slot()
    def run(self) -> None:
        try:
            res = tsvc.transcribe(self.req, lambda f, s: self.progress.emit(f, s), self.cancel)
        except Cancelled:
            self.failed.emit("cancelled", True)
        except Exception as exc:  # surfaced to the user, never swallowed
            self.failed.emit(f"{type(exc).__name__}: {exc}", False)
        else:
            self.finished.emit(res)


class TranslateJob(QObject):
    progress = Signal(float, str)
    finished = Signal(object)
    failed = Signal(str, bool)

    def __init__(self, req: trsvc.TranslateRequest, session: trsvc.TranslationSession):
        super().__init__()
        self.req, self.session = req, session
        self.cancel = threading.Event()

    @Slot()
    def run(self) -> None:
        try:
            res = trsvc.translate_project(self.req, lambda f, s: self.progress.emit(f, s), self.cancel,
                                          self.session)
        except Cancelled:
            self.failed.emit("cancelled", True)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}", False)
        else:
            self.finished.emit(res)


class SubtitleBatchJob(QObject):
    """Runs the one-step pipeline over several files through the persistent queue: every episode is
    recognised first (so the series names cover all of them), then translated and exported. An
    interrupted batch resumes where it stopped (here or with `kotowanko queue run`)."""
    progress = Signal(int, float, str)
    file_done = Signal(object)
    file_failed = Signal(str, str)
    finished = Signal(bool)  # cancelled?

    def __init__(self, files: list[Path], languages: tuple[str, ...], overwrite: bool,
                 review: str = "", review_model: str | None = None):
        super().__init__()
        self.files, self.languages, self.overwrite = files, languages, overwrite
        self.review, self.review_model = review, review_model
        self.cancel = threading.Event()

    @staticmethod
    def _result(item):
        from types import SimpleNamespace
        r = item.get("result") or {}
        return SimpleNamespace(media=Path(item["media"]), project=Path(r.get("project") or ""),
                               files=item.get("files") or r.get("files") or [],
                               flagged_translation=r.get("flagged_translation", 0))

    @Slot()
    def run(self) -> None:
        from ..services.queue import Queue
        session = None
        try:
            if any(l not in ("ja", "romaji", "hiragana", "katakana", "furigana") for l in self.languages):
                try:
                    session = trsvc.TranslationSession(get_model(None))
                except KeyError as exc:
                    for f in self.files:
                        self.file_failed.emit(str(f), str(exc))
                    self.finished.emit(False)
                    return
            q = Queue()
            try:
                opts = {"languages": tuple(self.languages), "overwrite": self.overwrite}
                if self.review:
                    opts.update(review=self.review, review_model=self.review_model)
                added = q.add(self.files, opts)
            except Exception as exc:
                for f in self.files:
                    self.file_failed.emit(str(f), f"{type(exc).__name__}: {exc}")
                self.finished.emit(False)
                return
            ids = list(added["added"])
            for item_id in added["skipped"]:
                item = q.get(item_id)
                if item["state"] == "done":
                    self.file_done.emit(self._result(item))  # finished earlier: nothing to redo
                else:
                    ids.append(item_id)
            index = {str(Path(f).resolve()): k for k, f in enumerate(self.files)}
            current = [0]

            def on_item(item):
                current[0] = index.get(item["media"], current[0])
                if item["state"] == "done":
                    self.file_done.emit(self._result(item))
                elif item["state"] == "failed":
                    self.file_failed.emit(item["media"], item.get("error") or "failed")
            try:
                q.run(lambda f, st: self.progress.emit(current[0], f, st), self.cancel, session,
                      ids=set(ids), on_item=on_item)
            except Cancelled:
                pass
            except Exception as exc:  # e.g. another runner holds the queue
                self.file_failed.emit("queue", f"{type(exc).__name__}: {exc}")
        finally:
            if session:
                session.close()
        self.finished.emit(self.cancel.is_set())


class FunctionJob(QObject):
    """Run ``fn(progress, cancel)`` in a worker thread; ``describe(result)`` makes the status line."""
    progress = Signal(float, str)
    finished = Signal(object)
    failed = Signal(str, bool)

    def __init__(self, fn, describe):
        super().__init__()
        self.fn, self.describe = fn, describe
        self.cancel = threading.Event()

    @Slot()
    def run(self) -> None:
        try:
            res = self.fn(lambda f, s: self.progress.emit(f, s), self.cancel)
        except Cancelled:
            self.failed.emit("cancelled", True)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}", False)
        else:
            self.finished.emit(res)
