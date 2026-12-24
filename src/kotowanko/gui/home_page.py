"""Home: open media or a project, Make subtitles for several files, Lyrics video."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSettings, Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QGroupBox, QHBoxLayout, QLabel, QListWidget,
                               QListWidgetItem, QMessageBox, QProgressBar, QPushButton, QVBoxLayout, QWidget)

from .. import paths
from . import file_picker
from .jobs import MEDIA_FILTER, SubtitleBatchJob


class HomePage(QWidget):
    lyrics_video = Signal()
    puppy_state = Signal(str)

    def __init__(self, open_media, open_project, parent=None, settings: QSettings | None = None):
        super().__init__(parent)
        self.settings = settings or QSettings("kotowanko", "kotowanko")
        self.open_project_cb = open_project
        self.thread: QThread | None = None
        self.job: SubtitleBatchJob | None = None
        self.results: list = []
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 24, 24, 24)
        title = QLabel("ことわんこ！ Kotowanko")
        title.setObjectName("title")
        sub = QLabel("聞いて、書いて、しっぽを振る。 — Listen, write, and wag your tail.")
        sub.setObjectName("muted")
        lay.addWidget(title)
        lay.addWidget(sub)
        lay.addSpacing(10)
        box = QGroupBox("Make subtitles in one step")
        bl = QVBoxLayout(box)
        hint = QLabel("Pick one or more episodes. The subtitle files are saved next to each video.")
        hint.setWordWrap(True)
        hint.setObjectName("muted")
        bl.addWidget(hint)
        langs = QHBoxLayout()
        self.lang_boxes = {}
        for code, label in (("en", "English"), ("ja", "Japanese"), ("romaji", "Romaji")):
            cb = QCheckBox(label)
            cb.setChecked(self.settings.value(f"oneclick_{code}", code == "en", type=bool))
            cb.toggled.connect(lambda on, c=code: self.settings.setValue(f"oneclick_{c}", on))
            self.lang_boxes[code] = cb
            langs.addWidget(cb)
        self.overwrite_cb = QCheckBox("Replace existing subtitle files")
        langs.addWidget(self.overwrite_cb)
        langs.addStretch(1)
        bl.addLayout(langs)
        prow = QHBoxLayout()
        prow.addWidget(QLabel("Polish English with"))
        self.polish = QComboBox()
        self.polish.setToolTip("After translating, a stronger model reads each episode and fixes mistranslations "
                               "and literal idioms (see Polish… in the editor). Claude and Codex send the lines to "
                               "Anthropic / OpenAI through your installed CLI.")
        self._fill_polish()
        self.polish.activated.connect(self._polish_chosen)
        prow.addWidget(self.polish)
        prow.addStretch(1)
        bl.addLayout(prow)
        brow = QHBoxLayout()
        self.go_btn = QPushButton("Make subtitles…")
        self.go_btn.setObjectName("primary")
        self.go_btn.clicked.connect(self.choose_and_run)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.clicked.connect(self.stop)
        self.stop_btn.hide()
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.hide()
        self.stage = QLabel("")
        self.stage.setObjectName("muted")
        self.stage.hide()
        brow.addWidget(self.go_btn)
        brow.addWidget(self.stop_btn)
        brow.addWidget(self.bar, 1)
        brow.addStretch(0)
        bl.addLayout(brow)
        bl.addWidget(self.stage)
        self.done_list = QListWidget()
        self.done_list.setMaximumHeight(140)
        self.done_list.itemActivated.connect(self._activate_result)
        self.done_list.hide()
        bl.addWidget(self.done_list)
        rrow = QHBoxLayout()
        self.play_btn = QPushButton("▶ Play with subtitles")
        self.play_btn.clicked.connect(self.play_selected)
        self.edit_btn = QPushButton("Open in editor")
        self.edit_btn.clicked.connect(self.edit_selected)
        for b in (self.play_btn, self.edit_btn):
            b.hide()
            rrow.addWidget(b)
        rrow.addStretch(1)
        bl.addLayout(rrow)
        lay.addWidget(box)
        lay.addSpacing(8)
        row = QHBoxLayout()
        row.addWidget(QLabel("Or work line by line:"))
        for text, slot, tip in (
                ("Open media…", open_media, "Recognise, correct and translate one video or audio file in the editor"),
                ("Open project…", open_project, ""),
                ("Lyrics video…", self.lyrics_video.emit,
                 "A Japanese song and a picture → a video with karaoke lyrics, romaji and English")):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, fn=slot: fn())
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        lay.addSpacing(8)
        lay.addWidget(QLabel("Recent projects"))
        self.recent = QListWidget()
        self.recent.itemActivated.connect(lambda it: open_project(Path(it.data(Qt.UserRole))))
        lay.addWidget(self.recent, 1)
        self.refresh()

    # -- one-step subtitles -------------------------------------------------------------
    def _fill_polish(self) -> None:
        from ..services import review as RV
        found = RV.available()
        self.polish.addItem("nobody (PLaMo only)", "")
        if found.get("claude"):
            self.polish.addItem("Claude Opus (sends lines to Anthropic)", "claude|opus")
        if found.get("codex"):
            self.polish.addItem("Codex (sends lines to OpenAI)", "codex|")
        try:
            from ..translate.server import list_models
            for m in list_models():
                if m.format != "plamo" and m.kind != "vote":
                    self.polish.addItem(f"local: {m.label or m.id}", f"local:{m.id}|")
        except Exception:
            pass
        i = self.polish.findData(self.settings.value("oneclick_polish", "", type=str))
        self.polish.setCurrentIndex(max(0, i))

    def _polish_chosen(self, _index: int) -> None:
        value = self.polish.currentData() or ""
        name = value.split("|")[0]
        from ..services import review as RV
        if name in RV.HOSTED:
            ok = QMessageBox.question(
                self, "Polish with a hosted model",
                f"From now on, every episode you make subtitles for here will have its Japanese lines, their "
                f"English, the series names and the show description sent to {RV.HOSTED[name]}, under your own "
                "login and quota. You can switch this back to “nobody” at any time.\n\nTurn it on?")
            if ok != QMessageBox.Yes:
                self.polish.setCurrentIndex(max(0, self.polish.findData(
                    self.settings.value("oneclick_polish", "", type=str))))
                return
        self.settings.setValue("oneclick_polish", value)

    def choose_and_run(self) -> None:
        langs = tuple(c for c, cb in self.lang_boxes.items() if cb.isChecked())
        if not langs:
            QMessageBox.information(self, "Kotowanko", "Tick at least one subtitle language.")
            return
        start = self.settings.value("last_dir", str(Path.home()))
        files = file_picker.open_files(self, "Choose episodes", start, MEDIA_FILTER)
        if files:
            self.settings.setValue("last_dir", str(Path(files[0]).parent))
            self.run([Path(f) for f in files], langs)

    def run(self, files: list[Path], langs: tuple[str, ...]) -> None:
        from ..services.pipeline import SubtitleJob, series_to_ask
        from .cast_dialog import ask_cast
        ask_cast(self, series_to_ask([SubtitleJob(media=f) for f in files]))
        self.files = files
        reviewer, _, review_model = (self.polish.currentData() or "").partition("|")
        self.job = SubtitleBatchJob(files, langs, self.overwrite_cb.isChecked(), reviewer, review_model or None)
        self.thread = QThread(self)
        self.job.moveToThread(self.thread)
        self.thread.started.connect(self.job.run)
        self.job.progress.connect(self._progress)
        self.job.file_done.connect(self._file_done)
        self.job.file_failed.connect(self._file_failed)
        self.job.finished.connect(self._finished)
        self.job.finished.connect(self.thread.quit)
        self.thread.finished.connect(self.thread.deleteLater)
        self.go_btn.setEnabled(False)
        self.stop_btn.show()
        self.bar.show()
        self.stage.show()
        self.bar.setValue(0)
        self.done_list.clear()
        self.done_list.show()
        self.results = []
        self.puppy_state.emit("listen")
        self.thread.start()

    def stop(self) -> None:
        if self.job:
            self.job.cancel.set()
            self.stage.setText("stopping… (finished work is kept)")

    def _progress(self, i: int, f: float, stage: str) -> None:
        n = len(self.files)
        self.bar.setValue(int(1000 * (i + f) / n))
        self.stage.setText(f"[{i + 1}/{n}] {self.files[i].name} — {stage} {f * 100:.0f}%")
        self.puppy_state.emit("study" if "translat" in stage else "listen")

    def _file_done(self, res) -> None:
        self.results.append(res)
        ok = all(f["verified"] for f in res.files)
        names = ", ".join(Path(f["path"]).name.rsplit(".", 2)[-2] for f in res.files)
        it = QListWidgetItem(f"{'✓' if ok else '⚑'} {res.media.name}  →  {names}"
                             f"{f'  ({res.flagged_translation} lines to check)' if res.flagged_translation else ''}")
        it.setData(Qt.UserRole, len(self.results) - 1)
        it.setToolTip("\n".join(f["path"] for f in res.files))
        self.done_list.addItem(it)
        self.done_list.setCurrentItem(it)
        self.play_btn.show()
        self.edit_btn.show()

    def _file_failed(self, path: str, msg: str) -> None:
        it = QListWidgetItem(f"✗ {Path(path).name}: {msg}")
        it.setToolTip(msg)
        self.done_list.addItem(it)

    def _finished(self, cancelled: bool) -> None:
        self.go_btn.setEnabled(True)
        self.stop_btn.hide()
        self.bar.hide()
        self.stage.setText("Stopped." if cancelled else f"Done: {len(self.results)} of {len(self.files)} file(s).")
        self.puppy_state.emit("wag" if self.results and not cancelled else "nap")
        QTimer.singleShot(4000, self, lambda: self.puppy_state.emit("nap"))
        self.job = None
        self.refresh()

    def _selected(self):
        it = self.done_list.currentItem()
        idx = it.data(Qt.UserRole) if it else None
        return self.results[idx] if idx is not None and idx < len(self.results) else None

    def _activate_result(self, _it) -> None:
        self.play_selected()

    def play_selected(self) -> None:
        import shutil
        from PySide6.QtCore import QProcess
        res = self._selected()
        if not res:
            return
        mpv_bin = shutil.which("mpv")
        if not mpv_bin:
            QMessageBox.information(self, "Kotowanko", "mpv is not installed; open the video in your player — "
                                    "the subtitle files sit next to it.")
            return
        subs = [f["path"] for f in res.files if f["path"].endswith(".srt")]
        args = [str(res.media)] + [f"--sub-file={s}" for s in subs]
        if subs:
            args.append("--sid=1")
        QProcess.startDetached(mpv_bin, args)

    def edit_selected(self) -> None:
        res = self._selected()
        if res:
            self.open_project_cb(res.project)

    def busy(self) -> bool:
        return self.job is not None

    def refresh(self) -> None:
        self.recent.clear()
        d = paths.projects_dir()
        files = sorted(d.glob("*.koto"), key=lambda p: p.stat().st_mtime, reverse=True) if d.is_dir() else []
        for f in files[:30]:
            it = QListWidgetItem(f.stem)
            it.setData(Qt.UserRole, str(f))
            it.setToolTip(str(f))
            self.recent.addItem(it)
        if not files:
            it = QListWidgetItem("No projects yet — open a Japanese video or audio file to start.")
            it.setFlags(Qt.NoItemFlags)
            self.recent.addItem(it)
