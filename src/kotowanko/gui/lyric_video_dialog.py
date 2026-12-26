"""Lyrics video: a song and a picture in, a karaoke video out (a Japanese song with romaji and English, or an
English song with the next line to read ahead)."""

from __future__ import annotations

import threading
from pathlib import Path

from PySide6.QtCore import QObject, QSettings, QThread, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
                               QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QVBoxLayout, QWidget)

from ..media.extract import Cancelled
from . import file_picker

AUDIO_FILTER = "Songs (*.flac *.mp3 *.m4a *.aac *.ogg *.opus *.wav *.wma *.mka *.mkv *.mp4 *.webm);;All files (*)"
IMAGE_FILTER = "Pictures (*.jpg *.jpeg *.png *.webp *.bmp *.gif *.avif *.jxl *.tif *.tiff);;All files (*)"


class LyricVideoJob(QObject):
    progress = Signal(float, str)
    finished = Signal(object)
    failed = Signal(str, bool)

    def __init__(self, req):
        super().__init__()
        self.req = req
        self.cancel = threading.Event()

    @Slot()
    def run(self) -> None:
        from ..services.lyric_video import make_lyric_video
        try:
            res = make_lyric_video(self.req, lambda f, s: self.progress.emit(f, s), self.cancel)
        except Cancelled:
            self.failed.emit("cancelled", True)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}", False)
        else:
            self.finished.emit(res)


class LyricVideoDialog(QDialog):
    def __init__(self, parent=None, open_in_editor=None, settings: QSettings | None = None):
        super().__init__(parent)
        self.setWindowTitle("Lyrics video")
        self.setMinimumWidth(640)
        self.open_in_editor = open_in_editor
        self.settings = settings or QSettings("kotowanko", "kotowanko")
        self.thread: QThread | None = None
        self.job: LyricVideoJob | None = None
        self.result = None
        lay = QVBoxLayout(self)
        self.intro = QLabel()
        self.intro.setWordWrap(True)
        lay.addWidget(self.intro)
        form = QFormLayout()
        self.language = QComboBox()
        self.language.addItem("Japanese", "ja")
        self.language.addItem("English", "en")
        self.language.setToolTip("What is sung")
        self.language.setCurrentIndex(max(0, self.language.findData(self.settings.value("lyricvideo_language", "ja"))))
        self.language.activated.connect(lambda _i: self._language_chosen())
        self._asked = False  # the language was picked here: pasted lyrics no longer change it
        form.addRow("Sung in", self.language)
        self.song = self._file_row(form, "Song", AUDIO_FILTER, self._song_chosen)
        self.picture = self._file_row(form, "Picture", IMAGE_FILTER)
        self.dest = self._file_row(form, "Save as", "Video (*.mp4 *.mkv)", save=True)
        lay.addLayout(form)
        self.lyrics_label = QLabel()
        self.lyrics_label.setWordWrap(True)
        lay.addWidget(self.lyrics_label)
        self.lyrics = QPlainTextEdit()
        self.lyrics.setMaximumHeight(150)
        self.lyrics.textChanged.connect(self._lyrics_changed)
        lay.addWidget(self.lyrics)
        self.tip = QLabel()
        self.tip.setWordWrap(True)
        self.tip.setStyleSheet("color: palette(placeholder-text);")
        lay.addWidget(self.tip)
        shows = QHBoxLayout()
        shows.addWidget(QLabel("Show"))
        self.show_boxes = {}
        for code, label in (("karaoke", "Japanese (karaoke)"), ("romaji", "Romaji"), ("en", "English"),
                            ("next", "The next line, to read ahead")):
            cb = QCheckBox(label)
            cb.setChecked(self.settings.value(f"lyricvideo_{code}", True, type=bool))
            cb.toggled.connect(lambda on, c=code: self.settings.setValue(f"lyricvideo_{c}", on))
            self.show_boxes[code] = cb
            shows.addWidget(cb)
        shows.addStretch(1)
        lay.addLayout(shows)
        self.again = QCheckBox("Listen to the song again (replaces the lyrics already found, and your corrections)")
        lay.addWidget(self.again)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.hide()
        lay.addWidget(self.progress)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        row = QHBoxLayout()
        self.fix_btn = QPushButton("Fix lyrics in the editor")
        self.fix_btn.setToolTip("Open the song in the editor: listen line by line and correct what was misheard")
        self.fix_btn.clicked.connect(self._fix)
        self.play_btn = QPushButton("Play video")
        self.play_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.result.dest))))
        self.folder_btn = QPushButton("Open folder")
        self.folder_btn.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.result.dest.parent))))
        self.go = QPushButton("Make video")
        self.go.setObjectName("primary")
        self.go.clicked.connect(self._start)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self._cancel)
        self.cancel_btn.hide()
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        for b in (self.fix_btn, self.play_btn, self.folder_btn):
            row.addWidget(b)
            b.setEnabled(False)
        row.addStretch(1)
        for b in (self.cancel_btn, self.go, close):
            row.addWidget(b)
        lay.addLayout(row)
        self._show_language()

    def _language_chosen(self) -> None:
        self._asked = True
        self.settings.setValue("lyricvideo_language", self.language.currentData())
        self._show_language()

    def _lyrics_changed(self) -> None:
        """Pasted lyrics say what is sung, unless a language was picked in this window."""
        from ..english.song_text import language_of
        found = language_of(self.lyrics.toPlainText())
        if found and not self._asked and found != self.language.currentData():
            self.language.setCurrentIndex(self.language.findData(found))
            self._show_language()

    def _show_language(self) -> None:
        """The words and choices that fit the language of the song."""
        from ..services import karaoke_timing
        code = self.language.currentData()
        english = code == "en"
        shows = ("a video of the picture with the lyrics lighting up syllable by syllable as they are sung, and the "
                 "next line already in view" if english else
                 "a video of the picture with the lyrics: Japanese that lights up as it is sung, romaji, and an "
                 "English translation made on this computer")
        self.intro.setText(
            f"Pick {'an English' if english else 'a Japanese'} song and a picture. Kotowanko listens to the song "
            f"(vocals separated from the music), and makes {shows}.\n\nSung lyrics are hard to hear: check them first "
            "with Fix lyrics in the editor, then make the video again. Your corrections are used.")
        self.lyrics_label.setText(
            "Lyrics (optional, recommended): paste the real lyrics and they are used as they are; only their timing "
            "comes from the song." + ("" if english else " Sheets with romaji and translation lines are fine: the "
                                      "translation becomes the English."))
        self.lyrics.setPlaceholderText(
            ("Walking down the empty street\nSinging to the rain…" if english else "夢を見ていた\n空へ飛んでいく…")
            + "\n\n(one sung line per line, repeats written out)")
        pack = karaoke_timing.MODELS[code]
        self.tip.setVisible(not karaoke_timing.installed(code))
        self.tip.setText(f"For syllable-accurate timing, install “{pack.title}” (Models page → Data packs; "
                         "non-commercial license).")
        for line, cb in self.show_boxes.items():
            cb.setVisible((line == "next") if english else (line != "next"))
        QTimer.singleShot(0, self, self.adjustSize)

    def _file_row(self, form: QFormLayout, label: str, filt: str, chosen=None, save: bool = False) -> QLineEdit:
        edit = QLineEdit()
        btn = QPushButton("Choose…")
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(edit, 1)
        h.addWidget(btn)

        def pick():
            start = edit.text() or self.settings.value("lyricvideo_dir", str(Path.home()))
            if save:
                path = file_picker.save_file(self, label, start, filt)
            else:
                path = file_picker.open_file(self, label, start, filt)
            if path:
                edit.setText(path)
                self.settings.setValue("lyricvideo_dir", str(Path(path).parent))
                if chosen:
                    chosen(Path(path))
        btn.clicked.connect(pick)
        form.addRow(label, w)
        return edit

    def _song_chosen(self, path: Path) -> None:
        if not self.dest.text():
            self.dest.setText(str(path.with_name(f"{path.stem} (lyrics).mp4")))
        self.fix_btn.setEnabled(True)

    def _project(self) -> Path:
        from ..services import transcribe as tsvc
        return tsvc.default_project_path(Path(self.song.text()).resolve())

    def _fix(self) -> None:
        song = Path(self.song.text())
        if not song.is_file() or not self.open_in_editor:
            return
        project = self._project()
        if not project.exists():
            QMessageBox.information(self, "Kotowanko", "Make the video once first (or recognise the song with the "
                                                       "Lyrics preset in the editor): then there are lyrics to fix.")
            return
        self.open_in_editor(song, project)
        self.accept()

    def _start(self) -> None:
        from ..services.lyric_video import LyricVideoRequest
        song, pic, dest = (Path(e.text().strip()) for e in (self.song, self.picture, self.dest))
        english = self.language.currentData() == "en"
        lines = tuple(c for c, cb in self.show_boxes.items()
                      if (cb.isChecked() and (c == "next") == english) or (english and c == "karaoke"))
        if not song.is_file() or not pic.is_file():
            QMessageBox.warning(self, "Kotowanko", "Choose a song and a picture.")
            return
        if not lines:
            QMessageBox.warning(self, "Kotowanko", "Choose at least one kind of line to show.")
            return
        if dest.suffix.lower() not in (".mp4", ".mkv"):
            dest = dest.with_suffix(".mp4")
            self.dest.setText(str(dest))
        overwrite = False
        if dest.exists():
            if QMessageBox.question(self, "Kotowanko", f"{dest.name} exists. Replace it?") != QMessageBox.Yes:
                return
            overwrite = True
        req = LyricVideoRequest(song, pic, dest, language=self.language.currentData(), lines=lines, overwrite=overwrite,
                                recognise="always" if self.again.isChecked() else "if-needed",
                                lyrics_text=self.lyrics.toPlainText().strip() or None)
        self.job = LyricVideoJob(req)
        self.thread = QThread(self)
        self.job.moveToThread(self.thread)
        self.thread.started.connect(self.job.run)
        self.job.progress.connect(self._progress)
        self.job.finished.connect(self._done)
        self.job.failed.connect(self._failed)
        for sig in (self.job.finished, self.job.failed):
            sig.connect(self.thread.quit)
        self.thread.finished.connect(self._cleanup)
        self.progress.setValue(0)
        self.progress.show()
        self.go.setEnabled(False)
        self.cancel_btn.show()
        self.status.setText("starting…")
        self.thread.start()

    def _progress(self, f: float, stage: str) -> None:
        self.progress.setValue(int(f * 1000))
        self.status.setText(f"{stage} {f * 100:.0f}%")

    def _done(self, res) -> None:
        self.result = res
        if res.aligned:
            unsure = (f" Your lyrics: {res.aligned['matched']:.0%} of their sounds were found in the song"
                      + (f"; {res.aligned['estimated_lines']} line(s) are timed by estimate (flagged in the editor)."
                         if res.aligned["estimated_lines"] else ".")
                      + (f" {res.aligned['fine_timed']} line(s) timed syllable by syllable (karaoke aligner)."
                         if res.aligned.get("fine_timed") else "")
                      + (f" The karaoke aligner failed ({res.aligned['fine_timing_error']}); the lyric alignment's "
                         "timing is used." if res.aligned.get("fine_timing_error") else "")
                      + "".join(f" Sung at {int(m['start']) // 60}:{int(m['start']) % 60:02d}–"
                                f"{int(m['end']) // 60}:{int(m['end']) % 60:02d} but not in your lyrics (heard: "
                                f"{m['heard']}): add the missing lines and run again."
                                for m in res.aligned.get("unlisted") or []))
        else:
            why = "fit the singing poorly (likely misheard)" if res.language == "en" else \
                "were heard differently by the two recognisers"
            unsure = f" {res.uncertain} of {res.lines} lines {why}: worth a listen in the editor." \
                if res.uncertain else ""
        self.status.setText(f"Saved {res.dest.name} ({res.lines} lyric lines, {res.elapsed_s} s). "
                            f"Checked: {res.detail}.{unsure}")
        for b in (self.fix_btn, self.play_btn, self.folder_btn):
            b.setEnabled(True)

    def _failed(self, msg: str, cancelled: bool) -> None:
        self.status.setText("Cancelled; nothing was written." if cancelled else f"Failed: {msg}")

    def _cancel(self) -> None:
        if self.job:
            self.job.cancel.set()
            self.status.setText("cancelling…")

    def _cleanup(self) -> None:
        self.progress.hide()
        self.cancel_btn.hide()
        self.go.setEnabled(True)
        if self.song.text():
            self.fix_btn.setEnabled(True)
        self.job = None
        if self.thread:
            self.thread.deleteLater()
        self.thread = None

    def reject(self) -> None:
        if self.job:  # leave the job running? no: a closed dialog must not keep rendering unseen
            self.job.cancel.set()
            if self.thread:
                self.thread.quit()
                self.thread.wait(10000)
        super().reject()
