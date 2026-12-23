"""Look up a show's characters on AniList: asked once per series before it is first recognised, or from Names…."""

from __future__ import annotations

from PySide6.QtCore import QCoreApplication, QObject, Qt, QThread, Slot
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QLineEdit, QListWidget, QPushButton,
                               QVBoxLayout)

from ..services import cast_lookup as CL
from .jobs import FunctionJob


class _Request(QObject):
    """One question to AniList on its own thread. Belongs to the app: it may outlive a dialog closed meanwhile."""

    def __init__(self, fn, done, failed):
        app = QCoreApplication.instance()
        super().__init__(app)
        self.thread_, self.job = QThread(self), FunctionJob(lambda progress, cancel: fn(), None)
        self.job.moveToThread(self.thread_)
        self.thread_.started.connect(self.job.run)
        self.job.finished.connect(done)  # methods of the dialog: Qt drops them when it is gone
        self.job.failed.connect(failed)
        for sig in (self.job.finished, self.job.failed):
            sig.connect(self.thread_.quit)
        self.thread_.finished.connect(self._over)
        app.aboutToQuit.connect(self._wait)
        self.thread_.start()

    @Slot()
    def _wait(self) -> None:
        self.thread_.quit()
        self.thread_.wait()  # a request gives up after cast_lookup.TIMEOUT seconds

    @Slot()
    def _over(self) -> None:
        self._wait()
        self.deleteLater()


class CastDialog(QDialog):
    """Title → matches → import. Nothing is sent before Search is pressed, nothing saved before a show is chosen."""

    def __init__(self, series: str, parent=None, first_time: bool = False):
        super().__init__(parent)
        self.series, self.first_time = series, first_time
        self.shows: list[CL.Show] = []
        self.added = ""  # what was imported, for the caller's message
        self.failed = False  # the last request got no answer: that is not a "no" from you
        self.setWindowTitle("Look up the characters")
        self.setMinimumWidth(520)
        lay = QVBoxLayout(self)
        intro = QLabel((f"Look up the characters of “{series}” before listening?\n\n" if first_time else "")
                       + "Knowing the names helps Kotowanko hear and spell them right. Only the title below is sent, "
                       f"to AniList ({CL.HOST}). It covers anime, not live-action shows."
                       + ("\n\nAsked once per series. Names… in the Translate menu can do it later." if first_time else ""))
        intro.setTextFormat(Qt.PlainText)
        intro.setWordWrap(True)
        lay.addWidget(intro)
        row = QHBoxLayout()
        self.title = QLineEdit(CL.search_title(series))
        self.title.setPlaceholderText("Title in English, romaji or Japanese")
        self.title.textChanged.connect(self._update)
        self.search_btn = QPushButton("Search")
        self.search_btn.clicked.connect(self.search)
        row.addWidget(self.title, 1)
        row.addWidget(self.search_btn)
        lay.addLayout(row)
        self.list = QListWidget()
        self.list.setMinimumHeight(150)
        self.list.currentRowChanged.connect(self._update)
        self.list.itemActivated.connect(lambda _item: self.use())
        self.list.hide()
        lay.addWidget(self.list)
        self.status = QLabel()
        self.status.setTextFormat(Qt.PlainText)
        self.status.setWordWrap(True)
        self.status.setObjectName("muted")
        self.status.hide()
        lay.addWidget(self.status)
        box = QDialogButtonBox()
        self.use_btn = box.addButton("Use this show", QDialogButtonBox.AcceptRole)
        self.use_btn.clicked.connect(self.use)
        self.no_btn = box.addButton("No, just listen" if first_time else "Cancel", QDialogButtonBox.RejectRole)
        box.rejected.connect(self.reject)
        lay.addWidget(box)
        self.busy = False
        self._update()

    def _update(self, *_args) -> None:
        self.title.setEnabled(not self.busy)
        self.search_btn.setEnabled(not self.busy and bool(self.title.text().strip()))
        self.use_btn.setEnabled(not self.busy and 0 <= self.list.currentRow() < len(self.shows))
        # Enter does the next step
        (self.use_btn if self.use_btn.isEnabled() and not self.title.hasFocus() else self.search_btn).setDefault(True)

    def _say(self, text: str) -> None:
        self.status.setText(text)
        self.status.setVisible(bool(text))

    def _work(self, text: str, fn, done) -> None:
        self.busy, self.failed = True, False
        self._say(text)
        self._update()
        _Request(fn, done, self._failed)

    def _failed(self, message: str, _cancelled: bool) -> None:
        self.busy, self.failed = False, True
        self._say(message.split(": ", 1)[-1])
        self._update()

    def search(self) -> None:
        title = self.title.text().strip()
        if title and not self.busy:
            self._work("Asking AniList…", lambda: CL.search(title), self._found)

    def _found(self, shows: list) -> None:
        self.busy, self.shows = False, shows
        self.list.clear()
        self.list.addItems([s.label() for s in shows])
        self.list.setVisible(bool(shows))
        self._say("Which show is it?" if shows else "No match. Another spelling or the Japanese title may work.")
        if shows:
            self.list.setCurrentRow(0)
            self.list.setFocus()
        self._update()

    def use(self) -> None:
        row = self.list.currentRow()
        if not self.busy and 0 <= row < len(self.shows):
            show_id = self.shows[row].id
            self._work("Fetching the characters…", lambda: CL.fetch_cast(show_id), self._fetched)

    def _fetched(self, result: tuple) -> None:
        if not self.isVisible():
            return  # closed while waiting: you did not want it
        show, entries, listed = result
        CL.store_cast(self.series, show, entries, listed)
        self.busy = False
        self.added = f"Added {len(entries)} names from {show.label()}."
        self.accept()

    def reject(self) -> None:
        if self.first_time and not self.failed:
            CL.decline(self.series)
        super().reject()


def ask_cast(parent, series: list[str]) -> None:
    """Ask about each series that was never asked about. Whatever the answer, the caller goes on."""
    for name in series:
        if CL.should_ask(name):
            CastDialog(name, parent, first_time=True).exec()
