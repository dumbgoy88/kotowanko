"""Main window: the page stack and menu (pages and jobs live in their own modules: editor_page, home_page,
translate_text_page, models_page, settings_page, jobs)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSettings, QSize, Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (QApplication, QHBoxLayout, QListWidget, QMainWindow, QMessageBox, QStackedWidget,
                               QVBoxLayout, QWidget)

from .. import __version__, paths
from . import theme
from .editor_page import TranscribePage
from .home_page import HomePage
from .idle import IdleWatcher
from .models_page import ModelsPage
from .puppy import Puppy
from .settings_page import SettingsPage
from .translate_text_page import TranslateTextPage

# moved to their own modules; re-exported for older imports
from .editor_page import SegmentTable  # noqa: F401
from .jobs import MEDIA_FILTER, FunctionJob, SubtitleBatchJob, TranscribeJob, TranslateJob  # noqa: F401


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.settings = QSettings("kotowanko", "kotowanko")
        app = QApplication.instance()
        self.colors = theme.apply_theme(app, self.settings.value("theme", "light"),
                                        float(self.settings.value("font_scale", 1.0)))
        self.setWindowTitle(f"ことわんこ！ Kotowanko {__version__}")
        self.resize(1400, 860)

        central = QWidget()
        h = QHBoxLayout(central)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)
        side = QWidget()
        side.setFixedWidth(170)
        sv = QVBoxLayout(side)
        sv.setContentsMargins(0, 0, 0, 8)
        self.nav = QListWidget()
        self.nav.setObjectName("nav")
        self.nav.setIconSize(QSize(0, 0))
        sv.addWidget(self.nav, 1)
        self.puppy = Puppy(reduced_motion=self.settings.value("reduced_motion", False, type=bool))
        self.puppy.setVisible(self.settings.value("puppy", True, type=bool))
        sv.addWidget(self.puppy, 0, Qt.AlignHCenter)
        h.addWidget(side)
        self.stack = QStackedWidget()
        h.addWidget(self.stack, 1)
        self.setCentralWidget(central)

        self.transcribe = TranscribePage(self.colors, self.settings)
        self.home = HomePage(self._open_media, self._open_project, settings=self.settings)
        self.models = ModelsPage()
        self.translate_text = TranslateTextPage()
        self.translate_text.open_project.connect(self._open_text_project)
        self.settings_page = SettingsPage(self.settings)
        self.settings_page.changed.connect(self._settings_changed)
        for label, page in (("🏠  Home", self.home), ("🎧  Transcribe", self.transcribe),
                            ("🌸  Translate Text", self.translate_text),
                            ("🧩  Models", self.models), ("⚙  Settings", self.settings_page)):
            self.nav.addItem(label)
            self.stack.addWidget(page)
        self.nav.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.nav.setCurrentRow(0)
        self.transcribe.status.connect(lambda m: self.statusBar().showMessage(m, 15000))
        self.transcribe.puppy_state.connect(self.puppy.set_state)
        self.home.puppy_state.connect(self.puppy.set_state)
        self.home.lyrics_video.connect(self._lyrics_video)
        self.home.starting.connect(self._free_translator)

        self._actions()
        self.statusBar().showMessage("Ready. わんこ is napping.")
        if self.settings.value("closed_idle", False, type=bool):
            self.settings.remove("closed_idle")
            self.statusBar().showMessage("Ready. Kotowanko closed itself last time after being unused "
                                         "(Settings → Resources).", 20000)
        self.idle = IdleWatcher(QApplication.instance(), paths.idle_seconds(), self._in_use, self._idle_quit)
        geo = self.settings.value("geometry")
        if geo is not None:
            self.restoreGeometry(geo)

    def _actions(self) -> None:
        def act(text, seq, fn):
            a = QAction(text, self)
            a.setShortcut(seq)
            a.triggered.connect(fn)
            self.addAction(a)
            return a
        act("Open media", QKeySequence.Open, self._open_media)
        act("Save project", QKeySequence.Save, self.transcribe.save_project)
        act("Undo", QKeySequence.Undo, self.transcribe.undo)
        act("Redo", QKeySequence.Redo, self.transcribe.redo)

    def _lyrics_video(self) -> None:
        from .lyric_video_dialog import LyricVideoDialog

        def edit(song: Path, project: Path) -> None:
            self.nav.setCurrentRow(1)
            if self.transcribe.open_media(song, project):
                i = self.transcribe.preset_combo.findData(self.transcribe._song_preset() or "lyrics")
                if i >= 0:
                    self.transcribe.preset_combo.setCurrentIndex(i)
        self._free_translator()
        LyricVideoDialog(self, edit, self.settings).exec()

    def _free_translator(self) -> None:
        """Make subtitles and Lyrics video load their own models: the editor's idle translator must not hold the GPU
        memory meanwhile."""
        if self.transcribe.tr_session and not self.transcribe.running:
            self.transcribe.tr_session.close()

    def _open_media(self) -> None:
        self.nav.setCurrentRow(1)
        self.transcribe.choose_media()

    def _open_project(self, path: Path | None = None) -> None:
        self.nav.setCurrentRow(1)
        if path:
            self.transcribe.open_project(Path(path))
        else:
            self.transcribe.choose_project()

    def open_path(self, path: Path) -> None:
        self.nav.setCurrentRow(1)
        if path.suffix == ".koto":
            self.transcribe.open_project(path)
        else:
            self.transcribe.open_media(path)

    def _open_text_project(self, path, translate: bool) -> None:
        self.nav.setCurrentRow(1)
        if self.transcribe.open_project(Path(path)) and translate:
            self.transcribe.start_translation(only_current=False)

    def _settings_changed(self) -> None:
        self.colors.update(theme.apply_theme(QApplication.instance(), self.settings.value("theme", "light"),
                                             float(self.settings.value("font_scale", 1.0))))
        self.puppy.setVisible(self.settings.value("puppy", True, type=bool))
        self.puppy.set_reduced_motion(self.settings.value("reduced_motion", False, type=bool))
        self.transcribe.table.viewport().update()
        self.transcribe.apply_padding()
        limit = paths.idle_seconds()
        self.idle.limit = limit
        if not self.idle.timer.isActive():
            self.idle.timer.start()
        if self.transcribe.tr_session:
            self.transcribe.tr_session.idle_timeout = limit

    def _in_use(self) -> bool:
        return self.transcribe.running or self.home.busy() or self.transcribe.player.playing

    def _idle_quit(self) -> None:
        modal = QApplication.activeModalWidget()
        if modal is not None:
            # a forgotten dialog must not keep the app (and its memory) alive; dismiss, then retry
            modal.close()
            self.idle.timer.start()
            self.idle.last_activity -= self.idle.limit or 0
            QTimer.singleShot(0, self.idle.check)
            return
        self.settings.setValue("closed_idle", True)
        self.close()

    def closeEvent(self, ev) -> None:
        if self.transcribe.running or self.home.busy():
            r = QMessageBox.question(self, "Kotowanko", "Work is running. Stop it and quit? Finished files are kept.")
            if r != QMessageBox.Yes:
                ev.ignore()
                return
        self.settings.setValue("geometry", self.saveGeometry())
        if self.home.job:
            self.home.job.cancel.set()
        self.transcribe.shutdown()
        super().closeEvent(ev)
