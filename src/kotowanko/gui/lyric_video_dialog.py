"""Lyrics video: a song and a picture or a video in, a karaoke video out (a Japanese song with romaji and English, or an
English song with the next line to read ahead). Both can be files or YouTube links. Opened from Home for any song, or from the editor's Export for the
lines being edited there."""

from __future__ import annotations

import threading
from pathlib import Path

from PySide6.QtCore import QObject, QSettings, QThread, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
                               QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QVBoxLayout, QWidget)

from ..media.extract import Cancelled
from ..services import youtube
from . import file_picker
from .subtitles_dialog import add_translators

AUDIO_FILTER = "Songs (*.flac *.mp3 *.m4a *.aac *.ogg *.opus *.wav *.wma *.mka *.mkv *.mp4 *.webm);;All files (*)"
_PICTURES = "*.jpg *.jpeg *.png *.webp *.bmp *.gif *.avif *.jxl *.tif *.tiff"
_VIDEOS = "*.mkv *.mp4 *.webm *.mov *.m4v *.avi *.ts *.m2ts *.wmv *.mpg *.mpeg"
BACKGROUND_FILTER = (f"Pictures and videos ({_PICTURES} {_VIDEOS});;Videos ({_VIDEOS});;Pictures ({_PICTURES});;"
                     "All files (*)")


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
    def __init__(self, parent=None, open_in_editor=None, settings: QSettings | None = None,
                 edited: tuple[Path, Path, str] | None = None):
        """``edited``: (song, project, language) when the lines come from the editor: they are used as they are, so
        there is no song to pick, no lyrics to paste and nothing to listen to again."""
        super().__init__(parent)
        self.edited = edited
        self.setWindowTitle("Karaoke video" if edited else "Lyrics video")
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
        self.form = form = QFormLayout()
        self.language = QComboBox()
        self.language.addItem("Japanese", "ja")
        self.language.addItem("English", "en")
        self.language.setToolTip("What is sung")
        self.language.setCurrentIndex(max(0, self.language.findData(self.settings.value("lyricvideo_language", "ja"))))
        self.language.activated.connect(lambda _i: self._language_chosen())
        self._named = ""  # the name given to the video here
        self._asked = False  # the language was picked here: pasted lyrics no longer change it
        form.addRow("Sung in", self.language)
        self.song = self._file_row(form, "Song", AUDIO_FILTER)
        self.song.setPlaceholderText("a file, or a YouTube link")
        self.song.textChanged.connect(lambda _text: self._song_changed())
        self.background = self._file_row(form, "Background", BACKGROUND_FILTER)
        self.background.setPlaceholderText("a file, or a YouTube link (empty: the song's own picture)")
        self.background.setToolTip("A picture or a video. Empty: the song's own video or cover. A video's own sound is not "
                                   "used. If the song can be heard in it, like in a music video, they run together. A "
                                   "video that is too short repeats.")
        self.dest = self._file_row(form, "Save as", "Video (*.mp4 *.mkv)", save=True)
        lay.addLayout(form)
        self.lyrics_label = QLabel()
        self.lyrics_label.setWordWrap(True)
        lay.addWidget(self.lyrics_label)
        self.lyrics = QPlainTextEdit()
        self.lyrics.setMaximumHeight(150)
        self.lyrics.textChanged.connect(self._lyrics_changed)
        lay.addWidget(self.lyrics)
        self.subtitles = QCheckBox("Use the uploader's subtitles as the lyrics, when they are what is sung")
        self.subtitles.setToolTip("Many music videos on YouTube have them. They are compared with the singing first. "
                                  "Lyrics you paste, and lines the song already has, are used instead.")
        self.subtitles.setChecked(self.settings.value("lyricvideo_subtitles", True, type=bool))
        self.subtitles.toggled.connect(lambda on: self.settings.setValue("lyricvideo_subtitles", on))
        self.subtitles.hide()
        lay.addWidget(self.subtitles)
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
        self.translator = QComboBox()
        add_translators(self.translator, self.settings.value("lyricvideo_translator", "", type=str),
                        "One translator, for the lines that have no English yet.",
                        "Lines you wrote or approved stay. Takes a few minutes.")
        self.translator.activated.connect(
            lambda _i: self.settings.setValue("lyricvideo_translator", self.translator.currentData()[0]))
        self.translator.currentIndexChanged.connect(lambda _i: self._translator_note())
        self.translator_note = QLabel()
        self.translator_note.setWordWrap(True)
        self.translator_note.setObjectName("muted")
        self.english = QWidget()
        by = QHBoxLayout(self.english)
        by.setContentsMargins(0, 0, 0, 0)
        by.addWidget(QLabel("English by"))
        by.addWidget(self.translator)
        by.addWidget(self.translator_note, 1)
        lay.addWidget(self.english)
        self.show_boxes["en"].toggled.connect(lambda _on: self._show_language())
        self.no_singer = QCheckBox("Take the singer out, to sing along to the music")
        self.no_singer.toggled.connect(lambda _on: self._name_video())
        from ..services.variants import backing_separator
        kind = backing_separator()
        self.no_singer.setEnabled(kind is not None)
        self.no_singer.setToolTip({
            None: "Needs a vocal separation pack (Models page → Data packs)",
            "spleeter": "The better separation pack (RoFormer, Models page → Data packs) leaves less of the voice"}.get(
                kind, "The voices are separated from the music and left out. Backing vocals go too."))
        lay.addWidget(self.no_singer)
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
        if edited:
            song, _project, language = edited
            self.song.setText(str(song))
            self.language.setCurrentIndex(self.language.findData(language))
            for w in (self.lyrics_label, self.lyrics, self.again, self.fix_btn):
                w.hide()
            for w in (self.language, self.song.parentWidget()):
                form.setRowVisible(w, False)
            self._name_video()
        self._translator_note()
        self._show_language()

    def _translator_note(self) -> None:
        self.translator_note.setText(self.translator.currentData()[1])
        QTimer.singleShot(0, self, self._fit)

    def _name_video(self) -> None:
        """A name beside the song, kept up to date until another one is typed or chosen: a video with and one without
        the singer do not replace each other."""
        from ..services.lyric_video import video_path
        song = self.song.text().strip()
        link = youtube.is_link(song)
        if (theirs := not self.edited and (link or Path(song).parent == youtube.folder())) == self.subtitles.isHidden():
            self.subtitles.setVisible(theirs)
            QTimer.singleShot(0, self, lambda: self._fit(grow=True))
        self.dest.setPlaceholderText(f"named after the video, in {youtube.folder()}" if link else "")
        if self.dest.text() not in ("", self._named):
            return
        # the title of a link is not known before it is fetched
        self._named = str(video_path(Path(song), not self.no_singer.isChecked())) if Path(song).name and not link else ""
        self.dest.setText(self._named)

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
        shows = ("a video with the lyrics lighting up syllable by syllable as they are sung, and the next line already "
                 "in view" if english else
                 "a video with the lyrics: Japanese and romaji that light up as they are sung, and an English "
                 "translation made on this computer")
        self.intro.setText(
            f"Makes {shows}.\n\nYour lines are used as they are in the editor, corrections and English included. Only their "
            "timing is made precise, syllable by syllable." if self.edited else
            f"Pick {'an English' if english else 'a Japanese'} song, and a picture or a video for the background. Kotowanko "
            f"listens to the song (vocals separated from the music), and makes {shows}.\n\nSung lyrics are hard to hear: check them first "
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
        self.english.setVisible(not english and self.show_boxes["en"].isChecked())
        QTimer.singleShot(0, self, self._fit)

    def _fit(self, grow: bool = False) -> None:
        """As tall as the text needs at this width (``adjustSize`` cuts wrapped lines off)."""
        need = self.layout().totalHeightForWidth(self.width())
        if not grow or need > self.height():
            self.resize(self.width(), need)

    def _file_row(self, form: QFormLayout, label: str, filt: str, save: bool = False) -> QLineEdit:
        edit = QLineEdit()
        btn = QPushButton("Choose…")
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(edit, 1)
        h.addWidget(btn)

        def pick():
            start = edit.text().strip()
            if not start or youtube.is_link(start):
                start = self.settings.value("lyricvideo_dir", str(Path.home()))
            if save:
                path = file_picker.save_file(self, label, start, filt)
            else:
                path = file_picker.open_file(self, label, start, filt)
            if path:
                edit.setText(path)
                self.settings.setValue("lyricvideo_dir", str(Path(path).parent))
        btn.clicked.connect(pick)
        form.addRow(label, w)
        return edit

    def _song_changed(self) -> None:
        self._name_video()
        self.fix_btn.setEnabled(bool(self.song.text().strip()) and self.job is None)

    def _fix(self) -> None:
        from ..services import transcribe as tsvc
        text = self.song.text().strip()
        song = youtube.downloaded(text) if youtube.is_link(text) else Path(text)
        if not self.open_in_editor or (song is not None and not song.is_file()):
            return
        project = tsvc.default_project_path(song.resolve()) if song else None
        if project is None or not project.exists():
            QMessageBox.information(self, "Kotowanko", "Make the video once first (or recognise the song with the "
                                                       "Lyrics preset in the editor): then there are lyrics to fix.")
            return
        self.open_in_editor(song, project)
        self.accept()

    def _start(self) -> None:
        from ..services.lyric_video import LyricVideoRequest
        song, behind = (text if not text or youtube.is_link(text) else Path(text)
                        for text in (e.text().strip() for e in (self.song, self.background)))
        links = [x for x in (song, behind) if youtube.is_link(x)]
        english = self.language.currentData() == "en"
        lines = tuple(c for c, cb in self.show_boxes.items()
                      if (cb.isChecked() and (c == "next") == english) or (english and c == "karaoke"))
        if not song or any(isinstance(x, Path) and not x.is_file() for x in (song, behind)):
            QMessageBox.warning(self, "Kotowanko", "Choose a song, and a picture or a video for the background (or none, "
                                                   "for the song's own video or cover).")
            return
        if any(youtube.video_id(x) is None for x in links):
            QMessageBox.warning(self, "Kotowanko", youtube.NOT_ONE[0].upper() + youtube.NOT_ONE[1:] + ".")
            return
        if not lines:
            QMessageBox.warning(self, "Kotowanko", "Choose at least one kind of line to show.")
            return
        self._name_video()
        dest = Path(self.dest.text().strip()) if self.dest.text().strip() else None  # none: after the link's title
        if dest and dest.suffix.lower() not in (".mp4", ".mkv"):
            dest = dest.with_suffix(".mp4")
            self.dest.setText(str(dest))
        overwrite = False
        if dest and dest.exists():
            if QMessageBox.question(self, "Kotowanko", f"{dest.name} exists. Replace it?") != QMessageBox.Yes:
                return
            overwrite = True
        req = LyricVideoRequest(song, behind or None, dest, project=self.edited[1] if self.edited else None,
                                singer=not self.no_singer.isChecked(),
                                translator=self.translator.currentData()[0] or None if "en" in lines else None,
                                language=self.language.currentData(), lines=lines, overwrite=overwrite,
                                recognise="always" if self.again.isChecked() else "if-needed",
                                lyrics_text=self.lyrics.toPlainText().strip() or None,
                                subtitles=self.subtitles.isChecked())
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
        self._fit(grow=True)
        self.thread.start()

    def _progress(self, f: float, stage: str) -> None:
        self.progress.setValue(int(f * 1000))
        self.status.setText(f"{stage} {f * 100:.0f}%")

    def _done(self, res) -> None:
        self.result = res
        for edit, used in ((self.song, res.song_file), (self.background, res.background_file)):
            if youtube.is_link(edit.text()):  # an ordinary file from now on
                edit.setText(str(used))
        if not self.dest.text().strip() or self.dest.text() == self._named:
            self._named = str(res.dest)
            self.dest.setText(self._named)
        theirs = bool(res.lyrics_note)
        if res.aligned:
            unsure = (f" {'The subtitles' if theirs else 'Your lyrics'}: {res.aligned['matched']:.0%} of their sounds were found in the song"
                      + (f"; {res.aligned['estimated_lines']} line(s) are timed by estimate (flagged in the editor)."
                         if res.aligned["estimated_lines"] else ".")
                      + (f" {res.aligned['fine_timed']} line(s) timed syllable by syllable (karaoke aligner)."
                         if res.aligned.get("fine_timed") else "")
                      + (f" The karaoke aligner failed ({res.aligned['fine_timing_error']}); the lyric alignment's "
                         "timing is used." if res.aligned.get("fine_timing_error") else "")
                      + "".join(f" Sung at {int(m['start']) // 60}:{int(m['start']) % 60:02d}–"
                                f"{int(m['end']) // 60}:{int(m['end']) % 60:02d} but not in {'the subtitles' if theirs else 'your lyrics'} "
                                f"(heard: {m['heard']}): add the missing lines "
                                + ("in the editor." if theirs else "and run again.")
                                for m in res.aligned.get("unlisted") or []))
        else:
            why = "fit the singing poorly (likely misheard)" if res.language == "en" else \
                "were heard differently by the two recognisers"
            unsure = f" {res.uncertain} of {res.lines} lines {why}: worth a listen in the editor." \
                if res.uncertain else ""
        self.status.setText(f"Saved {res.dest.name} ({res.lines} lyric lines, {res.elapsed_s} s). "
                            f"Checked: {res.detail}.{' ' + res.lyrics_note if theirs else ''}{unsure}"
                            + (f" {res.background}" if res.background else "")
                            + (f" The lines could not be timed more precisely ({res.timing_error})."
                               if res.timing_error else ""))
        for b in (self.fix_btn, self.play_btn, self.folder_btn):
            b.setEnabled(True)
        self._fit(grow=True)

    def _failed(self, msg: str, cancelled: bool) -> None:
        self.status.setText("Cancelled; no video was made." if cancelled else f"Failed: {msg}")
        self._fit(grow=True)

    def _cancel(self) -> None:
        if self.job:
            self.job.cancel.set()
            self.status.setText("cancelling…")

    def _cleanup(self) -> None:
        self.progress.hide()
        self.cancel_btn.hide()
        self.go.setEnabled(True)
        self.job = None
        self.fix_btn.setEnabled(bool(self.song.text().strip()))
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
