"""Main window: Home, Transcribe & Edit workspace, Models, Settings.

Only functional pages are shown (Subtitle Editor, Translate Text, Dictionary,
Vocabulary and Batch Queue appear as their milestones land).
"""

from __future__ import annotations

import threading
from fractions import Fraction
from pathlib import Path

from PySide6.QtCore import QObject, QSettings, QSize, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel,
                               QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
                               QPlainTextEdit, QProgressBar, QPushButton, QSplitter, QStackedWidget,
                               QTableView, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from .. import __version__, paths
from ..asr import engines, presets
from ..media.extract import Cancelled
from ..media.probe import MediaError, MediaInfo, fingerprint, probe
from ..project.store import Project, ProjectError, Segment
from ..services import export as export_svc
from ..services import transcribe as tsvc
from ..timebase import fmt_clock, parse_clock
from . import theme
from .player import Player
from .puppy import Puppy
from .segments_model import SegmentsModel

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


class SegmentTable(QTableView):
    """Table with single-key review shortcuts (inactive while typing/IME)."""

    key_action = Signal(str)

    KEYS = {Qt.Key_Space: "play", Qt.Key_J: "prev", Qt.Key_K: "next", Qt.Key_L: "loop",
            Qt.Key_A: "approve", Qt.Key_D: "defer", Qt.Key_Return: "edit", Qt.Key_Enter: "edit",
            Qt.Key_Comma: "frame_back", Qt.Key_Period: "frame_fwd"}

    def keyPressEvent(self, ev) -> None:
        if ev.modifiers() in (Qt.NoModifier, Qt.KeypadModifier) and ev.key() in self.KEYS:
            self.key_action.emit(self.KEYS[ev.key()])
            ev.accept()
            return
        super().keyPressEvent(ev)


class TranscribePage(QWidget):
    status = Signal(str)
    puppy_state = Signal(str)

    def __init__(self, colors: dict, settings: QSettings, parent=None):
        super().__init__(parent)
        self.colors = colors
        self.settings = settings
        self.info: MediaInfo | None = None
        self.project: Project | None = None
        self.project_path: Path | None = None
        self.source_id: str | None = None
        self.current: Segment | None = None
        self.thread: QThread | None = None
        self.job: TranscribeJob | None = None
        self.setAcceptDrops(True)

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)

        # -- source row --------------------------------------------------------
        src = QHBoxLayout()
        self.open_btn = QPushButton("Open media…")
        self.open_btn.clicked.connect(self.choose_media)
        self.openp_btn = QPushButton("Open project…")
        self.openp_btn.clicked.connect(self.choose_project)
        self.media_label = QLabel("Drop a video or audio file here, or open one.")
        self.media_label.setObjectName("muted")
        self.media_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        src.addWidget(self.open_btn)
        src.addWidget(self.openp_btn)
        src.addWidget(self.media_label, 1)
        root.addLayout(src)

        # -- run options -------------------------------------------------------
        opts = QHBoxLayout()
        self.stream_combo = QComboBox()
        self.stream_combo.setToolTip("Audio track to recognise")
        self.stream_combo.currentIndexChanged.connect(self._stream_changed)
        self.start_edit = QLineEdit("0:00")
        self.end_edit = QLineEdit()
        self.end_edit.setPlaceholderText("end")
        for e in (self.start_edit, self.end_edit):
            e.setMaximumWidth(110)
            e.setToolTip("Time like 1:30, 0:01:30.250 or 90")
        set_s = QPushButton("[")
        set_s.setToolTip("Set range start to the playback position")
        set_s.setMaximumWidth(28)
        set_s.clicked.connect(lambda: self.start_edit.setText(fmt_clock(self.player.position())))
        set_e = QPushButton("]")
        set_e.setToolTip("Set range end to the playback position")
        set_e.setMaximumWidth(28)
        set_e.clicked.connect(lambda: self.end_edit.setText(fmt_clock(self.player.position())))
        self.preset_combo = QComboBox()
        for p in presets.PRESETS.values():
            if p.available:  # unfinished presets are hidden
                self.preset_combo.addItem(p.label, p.id)
                self.preset_combo.setItemData(self.preset_combo.count() - 1, p.description, Qt.ToolTipRole)
        self.preset_combo.setCurrentIndex(self.preset_combo.findData(presets.DEFAULT_PRESET))
        self.prompt_edit = QLineEdit()
        self.prompt_edit.setPlaceholderText("Hints: names, terms (optional)")
        self.prompt_edit.setToolTip("Passed to Whisper as an initial prompt. Hints can bias recognition; "
                                    "review lines that match hints closely.")
        self.run_btn = QPushButton("Recognise")
        self.run_btn.setObjectName("primary")
        self.run_btn.clicked.connect(self.start_transcription)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.cancel_transcription)
        self.cancel_btn.hide()
        opts.addWidget(QLabel("Track"))
        opts.addWidget(self.stream_combo, 2)
        opts.addWidget(QLabel("Range"))
        opts.addWidget(self.start_edit)
        opts.addWidget(set_s)
        opts.addWidget(QLabel("–"))
        opts.addWidget(self.end_edit)
        opts.addWidget(set_e)
        opts.addWidget(QLabel("Preset"))
        opts.addWidget(self.preset_combo)
        opts.addWidget(self.prompt_edit, 2)
        opts.addWidget(self.run_btn)
        opts.addWidget(self.cancel_btn)
        root.addLayout(opts)

        prog = QHBoxLayout()
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.stage_label = QLabel("")
        self.stage_label.setObjectName("muted")
        prog.addWidget(self.progress, 1)
        prog.addWidget(self.stage_label)
        root.addLayout(prog)
        self.progress.hide()

        # -- workspace -----------------------------------------------------------
        split = QSplitter(Qt.Horizontal)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        self.player = Player(self, video=True)
        self.player.position_changed.connect(self._on_position)
        lv.addWidget(self.player, 1)
        transport = QHBoxLayout()
        self.play_btn = QPushButton("▶ / ❚❚")
        self.play_btn.setToolTip("Play/pause (Space in the list)")
        self.play_btn.clicked.connect(self.player.toggle)
        self.pos_label = QLabel("0:00:00.000")
        self.speed = QDoubleSpinBox()
        self.speed.setRange(0.25, 2.0)
        self.speed.setSingleStep(0.05)
        self.speed.setValue(1.0)
        self.speed.setSuffix("×")
        self.speed.setToolTip("Playback speed (pitch preserved)")
        self.speed.valueChanged.connect(self.player.set_speed)
        self.preroll = QDoubleSpinBox()
        self.preroll.setRange(0, 3)
        self.preroll.setSingleStep(0.1)
        self.preroll.setValue(float(settings.value("preroll", 0.2)))
        self.preroll.setPrefix("pre/post ")
        self.preroll.setSuffix(" s")
        self.preroll.valueChanged.connect(self._roll_changed)
        self._roll_changed(self.preroll.value())
        transport.addWidget(self.play_btn)
        transport.addWidget(self.pos_label)
        transport.addStretch(1)
        transport.addWidget(self.preroll)
        transport.addWidget(self.speed)
        lv.addLayout(transport)
        split.addWidget(left)

        right = QSplitter(Qt.Vertical)
        self.model = SegmentsModel(colors)
        self.table = SegmentTable()
        self.table.setModel(self.model)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setAlternatingRowColors(False)
        self.table.verticalHeader().hide()
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(3, QHeaderView.Stretch)
        self.table.setWordWrap(False)
        self.table.clicked.connect(lambda idx: self.seek_to_row(idx.row()))
        self.table.doubleClicked.connect(lambda idx: self.play_row(idx.row()))
        self.table.selectionModel().currentRowChanged.connect(lambda cur, _prev: self.select_row(cur.row()))
        self.table.key_action.connect(self.on_key_action)
        self.table.setAccessibleName("Segments")
        right.addWidget(self.table)

        editor = QWidget()
        ev = QVBoxLayout(editor)
        ev.setContentsMargins(0, 4, 0, 0)
        self.seg_label = QLabel("No segment selected")
        self.seg_label.setObjectName("muted")
        self.editor = QPlainTextEdit()
        self.editor.setPlaceholderText("Select a line to correct its Japanese. Ctrl+Enter saves and moves on.")
        self.editor.setAccessibleName("Japanese text")
        f = self.editor.font()
        f.setPointSizeF(f.pointSizeF() * 1.5)
        self.editor.setFont(f)
        self.editor.setMaximumHeight(110)
        self.editor.installEventFilter(self)
        self.raw_label = QLabel("")
        self.raw_label.setWordWrap(True)
        self.raw_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.flags_label = QLabel("")
        self.flags_label.setWordWrap(True)
        self.flags_label.setObjectName("muted")
        btns = QHBoxLayout()
        self.save_btn = QPushButton("Save line")
        self.save_btn.setToolTip("Ctrl+Enter")
        self.save_btn.clicked.connect(lambda: self.commit_edit(advance=False))
        self.replay_btn = QPushButton("Replay")
        self.replay_btn.clicked.connect(lambda: self.play_row(self.table.currentIndex().row()))
        self.loop_btn = QPushButton("Loop")
        self.loop_btn.setCheckable(True)
        self.loop_btn.toggled.connect(self._loop_toggled)
        self.approve_btn = QPushButton("Approve ✓")
        self.approve_btn.setToolTip("A in the list: approve and advance")
        self.approve_btn.clicked.connect(lambda: self.set_state("approved", advance=True))
        self.revert_btn = QPushButton("Restore raw")
        self.revert_btn.setToolTip("Put the original recognition text back in the editor")
        self.revert_btn.clicked.connect(self.restore_raw)
        self.export_srt = QPushButton("Export SRT…")
        self.export_srt.clicked.connect(lambda: self.export("srt"))
        self.export_txt = QPushButton("Export TXT…")
        self.export_txt.clicked.connect(lambda: self.export("txt"))
        for b in (self.save_btn, self.replay_btn, self.loop_btn, self.approve_btn, self.revert_btn):
            btns.addWidget(b)
        btns.addStretch(1)
        btns.addWidget(self.export_srt)
        btns.addWidget(self.export_txt)
        ev.addWidget(self.seg_label)
        ev.addWidget(self.editor)
        ev.addWidget(self.raw_label)
        ev.addWidget(self.flags_label)
        ev.addLayout(btns)
        right.addWidget(editor)
        right.setStretchFactor(0, 3)
        right.setStretchFactor(1, 1)
        split.addWidget(right)
        split.setStretchFactor(0, 2)
        split.setStretchFactor(1, 3)
        root.addWidget(split, 1)
        self._update_enabled()

    # -- drag and drop -----------------------------------------------------------
    def dragEnterEvent(self, ev) -> None:
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()

    def dropEvent(self, ev) -> None:
        urls = [u.toLocalFile() for u in ev.mimeData().urls() if u.isLocalFile()]
        if urls:
            p = Path(urls[0])
            self.open_project(p) if p.suffix == ".koto" else self.open_media(p)

    def eventFilter(self, obj, ev) -> bool:
        if obj is self.editor and ev.type() == ev.Type.KeyPress:
            if ev.key() in (Qt.Key_Return, Qt.Key_Enter) and ev.modifiers() & Qt.ControlModifier:
                self.commit_edit(advance=True)
                return True
            if ev.key() == Qt.Key_Escape:
                self._load_editor(self.current)
                self.table.setFocus()
                return True
        return super().eventFilter(obj, ev)

    # -- opening -------------------------------------------------------------------
    def choose_media(self) -> None:
        start = self.settings.value("last_dir", str(Path.home()))
        path, _ = QFileDialog.getOpenFileName(self, "Open media", start, MEDIA_FILTER)
        if path:
            self.open_media(Path(path))

    def choose_project(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open project", str(paths.projects_dir()),
                                              "Kotowanko project (*.koto)")
        if path:
            self.open_project(Path(path))

    def open_media(self, path: Path, project_path: Path | None = None) -> bool:
        try:
            info = probe(path)
            if not info.audio_streams():
                raise MediaError("this file has no audio track")
        except MediaError as exc:
            self._error(str(exc))
            return False
        self.settings.setValue("last_dir", str(path.parent))
        self.info = info
        self.stream_combo.blockSignals(True)
        self.stream_combo.clear()
        for s in info.audio_streams():
            self.stream_combo.addItem(s.label(), s.index)
        default = info.default_audio()
        self.stream_combo.setCurrentIndex(self.stream_combo.findData(default.index))
        self.stream_combo.blockSignals(False)
        self.start_edit.setText("0:00")
        self.end_edit.setText(fmt_clock(info.duration) if info.duration else "")
        dur = fmt_clock(info.duration, ms=False) if info.duration else "?"
        self.media_label.setText(f"{info.path.name}  ·  {dur}")
        self.media_label.setToolTip(str(info.path))
        self.player.load(str(info.path), default.type_index)
        proj = project_path or tsvc.default_project_path(info.path)
        self._open_project_file(proj if proj.exists() else None, proj)
        self._update_enabled()
        self.status.emit(f"Opened {info.path.name}")
        return True

    def open_project(self, path: Path) -> None:
        try:
            proj = Project.open(path)
        except ProjectError as exc:
            self._error(str(exc))
            return
        srcs = proj.sources()
        proj.close()
        if not srcs:
            self._error("this project has no media yet")
            return
        src = srcs[0]
        media = Path(src["path"])
        if not media.is_file():
            media = self._relink(path, src)
            if media is None:
                return
        self.open_media(media, path)

    def _relink(self, project_path: Path, src) -> Path | None:
        QMessageBox.information(self, "Media moved",
                                f"The original media is missing:\n{src['path']}\n\nPlease locate it.")
        new, _ = QFileDialog.getOpenFileName(self, "Locate original media", str(Path.home()), MEDIA_FILTER)
        if not new:
            return None
        try:
            with Project.open(project_path) as p:
                with p.tx():
                    p.relink_source(src["id"], Path(new), fingerprint(new))
        except ProjectError as exc:
            self._error(str(exc))
            return None
        return Path(new)

    def _open_project_file(self, existing: Path | None, target: Path) -> None:
        if self.project:
            self.project.close()
            self.project = None
        self.project_path = target
        self.source_id = None
        if existing:
            self.project = Project.open(existing)
            for s in self.project.sources():
                if self.info and Path(s["path"]) == self.info.path:
                    self.source_id = s["id"]
            if self.source_id is None and self.project.sources():
                self.source_id = self.project.sources()[0]["id"]
        self.reload_segments()

    def reload_segments(self, keep_id: str | None = None) -> None:
        segs = self.project.segments(self.source_id) if self.project else []
        self.model.set_segments(segs)
        self.current = None
        row = self.model.row_of(keep_id) if keep_id else (0 if segs else -1)
        if row >= 0:
            self.table.selectRow(row)
        else:
            self._load_editor(None)
        self._update_enabled()

    # -- recognition -----------------------------------------------------------------
    def start_transcription(self) -> None:
        if not self.info:
            return
        try:
            start = parse_clock(self.start_edit.text() or "0")
            end = parse_clock(self.end_edit.text()) if self.end_edit.text().strip() else None
        except (ValueError, ZeroDivisionError):
            self._error("Range times must look like 1:30, 0:01:30.250 or 90")
            return
        self.commit_edit(advance=False)
        req = tsvc.TranscribeRequest(
            media=self.info.path, project=self.project_path, stream_index=self.stream_combo.currentData(),
            start=start, end=end, preset=self.preset_combo.currentData(),
            initial_prompt=self.prompt_edit.text().strip() or None)
        if self.project:  # the worker opens its own connection
            self.project.close()
            self.project = None
        self.job = TranscribeJob(req)
        self.thread = QThread(self)
        self.job.moveToThread(self.thread)
        self.thread.started.connect(self.job.run)
        self.job.progress.connect(self._on_progress)
        self.job.finished.connect(self._on_done)
        self.job.failed.connect(self._on_failed)
        for sig in (self.job.finished, self.job.failed):
            sig.connect(self.thread.quit)
        self.thread.finished.connect(self._thread_cleanup)
        self.progress.setValue(0)
        self.progress.show()
        self.run_btn.hide()
        self.cancel_btn.show()
        self.puppy_state.emit("listen")
        self._update_enabled(running=True)
        self.thread.start()

    def cancel_transcription(self) -> None:
        if self.job:
            self.job.cancel.set()
            self.stage_label.setText("cancelling…")

    def _on_progress(self, f: float, stage: str) -> None:
        self.progress.setValue(int(f * 1000))
        self.stage_label.setText(f"{stage} {f * 100:.0f}%")

    def _on_done(self, res: tsvc.TranscribeResult) -> None:
        self.project = Project.open(res.project)
        self.source_id = res.source_id
        self.reload_segments()
        b = res.backend
        dev = b.get("device", "?")
        note = "" if b.get("gpu") else " (CPU)"
        self.status.emit(f"{res.segments} lines, {res.flagged} flagged · {b.get('engine')} {dev}{note} · "
                         f"RTF {b.get('rtf')} · saved to {res.project.name}")
        self.puppy_state.emit("wag")
        QTimer.singleShot(4000, lambda: self.puppy_state.emit("nap"))

    def _on_failed(self, msg: str, cancelled: bool) -> None:
        if self.project_path and self.project_path.exists():
            self.project = Project.open(self.project_path)
        self.reload_segments()
        if cancelled:
            self.status.emit("Recognition cancelled; existing lines kept.")
            self.puppy_state.emit("nap")
        else:
            self.puppy_state.emit("warn")
            self._error(msg)

    def _thread_cleanup(self) -> None:
        self.progress.hide()
        self.stage_label.setText("")
        self.cancel_btn.hide()
        self.run_btn.show()
        if self.job:
            self.job.deleteLater()
        if self.thread:
            self.thread.deleteLater()
        self.job = None
        self.thread = None
        self._update_enabled()

    @property
    def running(self) -> bool:
        return self.thread is not None

    # -- review & editing ------------------------------------------------------------
    def _seg_at(self, row: int) -> Segment | None:
        return self.model.segs[row] if 0 <= row < len(self.model.segs) else None

    def select_row(self, row: int) -> None:
        seg = self._seg_at(row)
        if self.current and seg and seg.id == self.current.id:
            return
        self.commit_edit(advance=False)
        self.current = seg
        self._load_editor(seg)
        if seg and seg.flags and seg.review_state == "flagged":
            self.puppy_state.emit("tilt")
        elif not self.running:
            self.puppy_state.emit("nap")

    def _load_editor(self, seg: Segment | None) -> None:
        self.editor.blockSignals(True)
        if seg is None:
            self.editor.setPlainText("")
            self.seg_label.setText("No segment selected")
            self.raw_label.setText("")
            self.flags_label.setText("")
        else:
            self.editor.setPlainText(seg.text_ja)
            self.seg_label.setText(f"{fmt_clock(seg.start)} → {fmt_clock(seg.end)}  "
                                   f"({float(seg.duration):.2f} s) · {seg.review_state}")
            raw = self.project.raw_segment(seg.raw_segment_id) if (self.project and seg.raw_segment_id) else None
            if raw is not None:
                run = self.project.db.execute("SELECT model, engine FROM runs WHERE id=?",
                                              (raw["run_id"],)).fetchone()
                same = raw["text"] == seg.text_ja
                self.raw_label.setText(f"Raw ({run['model']}): {raw['text']}" + ("" if not same else "  · unchanged"))
            else:
                self.raw_label.setText("")
            self.flags_label.setText("\n".join(("heuristic · " if f.get("heuristic") else "") +
                                               f.get("detail", f["code"]) for f in seg.flags))
        self.editor.blockSignals(False)
        self._update_enabled()

    def commit_edit(self, advance: bool) -> None:
        seg = self.current
        if seg is None or self.project is None:
            return
        text = self.editor.toPlainText().strip()
        if text != seg.text_ja:
            try:
                seg = self.project.set_text(seg.id, text)
            except ProjectError as exc:
                self._error(str(exc))
                return
            self.current = seg
            self.model.replace(seg)
            self.status.emit("Saved.")
        if advance:
            self.move(1)

    def set_state(self, state: str, advance: bool = False) -> None:
        self.commit_edit(advance=False)
        if not self.current or not self.project:
            return
        seg = self.project.set_review_state(self.current.id, state)
        self.current = seg
        self.model.replace(seg)
        self._load_editor(seg)
        if advance:
            self.move(1)

    def restore_raw(self) -> None:
        if self.current and self.project and self.current.raw_segment_id:
            raw = self.project.raw_segment(self.current.raw_segment_id)
            if raw is not None:
                self.editor.setPlainText(raw["text"])
                self.editor.setFocus()

    def move(self, delta: int) -> None:
        row = self.table.currentIndex().row()
        new = max(0, min(self.model.rowCount() - 1, row + delta))
        if new != row and new >= 0:
            self.table.selectRow(new)

    def seek_to_row(self, row: int) -> None:
        seg = self._seg_at(row)
        if seg:
            self.player.pause()
            self.player.seek(seg.start)

    def play_row(self, row: int) -> None:
        seg = self._seg_at(row)
        if seg:
            self.player.play_range(seg.start, seg.end, loop=self.loop_btn.isChecked())

    def _loop_toggled(self, on: bool) -> None:
        if on:
            self.play_row(self.table.currentIndex().row())
        else:
            self.player.stop_loop()

    def _roll_changed(self, v: float) -> None:
        self.player.preroll = self.player.postroll = v
        self.settings.setValue("preroll", v)

    def on_key_action(self, action: str) -> None:
        row = self.table.currentIndex().row()
        if action == "play":
            self.player.toggle()
        elif action == "prev":
            self.move(-1)
            self.play_row(self.table.currentIndex().row())
        elif action == "next":
            self.move(1)
            self.play_row(self.table.currentIndex().row())
        elif action == "loop":
            self.loop_btn.toggle()
        elif action == "approve":
            self.set_state("approved", advance=True)
        elif action == "defer":
            self.set_state("deferred", advance=True)
        elif action == "edit":
            self.editor.setFocus()
            self.editor.moveCursor(self.editor.textCursor().MoveOperation.End)
        elif action == "frame_back":
            self.player.frame_step(back=True)
        elif action == "frame_fwd":
            self.player.frame_step()
        _ = row

    def undo(self) -> None:
        if self.project:
            label = self.project.undo()
            keep = self.current.id if self.current else None
            self.current = None
            self.reload_segments(keep)
            self.status.emit(f"Undid: {label}" if label else "Nothing to undo")

    def redo(self) -> None:
        if self.project:
            label = self.project.redo()
            keep = self.current.id if self.current else None
            self.current = None
            self.reload_segments(keep)
            self.status.emit(f"Redid: {label}" if label else "Nothing to redo")

    def _on_position(self, pos: float) -> None:
        self.pos_label.setText(fmt_clock(Fraction(pos).limit_denominator(1000)))

    def _stream_changed(self) -> None:
        if self.info:
            s = self.info.stream(self.stream_combo.currentData())
            self.player.set_audio_track(s.type_index)

    # -- export --------------------------------------------------------------------
    def export(self, fmt: str) -> None:
        self.commit_edit(advance=False)
        if not self.project or not self.model.segs:
            return
        name = export_svc.default_name(self.project, self.source_id, "ja", fmt)
        start_dir = Path(self.settings.value("export_dir", str(self.info.path.parent if self.info else Path.home())))
        path, _ = QFileDialog.getSaveFileName(self, f"Export {fmt.upper()}", str(start_dir / name),
                                              f"{fmt.upper()} (*.{fmt})")
        if not path:
            return
        dest = Path(path)
        if self.info and dest.resolve() == self.info.path:
            self._error("Refusing to overwrite the source media.")
            return
        try:
            # the native dialog already confirmed overwriting
            res = export_svc.export(self.project, fmt, dest, "ja", self.source_id, overwrite=True)
        except (OSError, ProjectError) as exc:
            self._error(str(exc))
            return
        self.settings.setValue("export_dir", str(dest.parent))
        ok = "verified" if res.verified else "VERIFICATION FAILED"
        self.status.emit(f"Exported {dest.name}: {res.events} lines, {ok} — {res.detail}")
        if not res.verified:
            self._error(f"Export written but verification failed: {res.detail}")

    # -- helpers -------------------------------------------------------------------
    def _update_enabled(self, running: bool | None = None) -> None:
        running = self.running if running is None else running
        has_media = self.info is not None
        has_seg = self.current is not None and self.project is not None
        has_segs = bool(self.model.segs) and self.project is not None
        self.run_btn.setEnabled(has_media and not running)
        for w in (self.stream_combo, self.start_edit, self.end_edit, self.preset_combo, self.prompt_edit,
                  self.open_btn, self.openp_btn):
            w.setEnabled(not running)
        for w in (self.save_btn, self.approve_btn, self.revert_btn, self.editor):
            w.setEnabled(has_seg and not running)
        for w in (self.replay_btn, self.loop_btn):
            w.setEnabled(has_seg and self.player.ok)
        for w in (self.export_srt, self.export_txt):
            w.setEnabled(has_segs and not running)

    def _error(self, msg: str) -> None:
        self.status.emit("Error: " + msg.splitlines()[0][:200])
        QMessageBox.warning(self, "Kotowanko", msg)

    def shutdown(self) -> None:
        self.commit_edit(advance=False)
        if self.job:
            self.job.cancel.set()
        if self.thread:
            self.thread.quit()
            self.thread.wait(10000)
        if self.project:
            self.project.close()
            self.project = None
        self.player.shutdown()


class HomePage(QWidget):
    def __init__(self, open_media, open_project, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 24, 24, 24)
        title = QLabel("ことわんこ！ Kotowanko")
        title.setObjectName("title")
        sub = QLabel("聞いて、書いて、しっぽを振る。 — Listen, write, and wag your tail.")
        sub.setObjectName("muted")
        lay.addWidget(title)
        lay.addWidget(sub)
        row = QHBoxLayout()
        b1 = QPushButton("Open media…")
        b1.setObjectName("primary")
        b1.clicked.connect(open_media)
        b2 = QPushButton("Open project…")
        b2.clicked.connect(open_project)
        row.addWidget(b1)
        row.addWidget(b2)
        row.addStretch(1)
        lay.addLayout(row)
        lay.addSpacing(12)
        lay.addWidget(QLabel("Recent projects"))
        self.recent = QListWidget()
        self.recent.itemActivated.connect(lambda it: open_project(Path(it.data(Qt.UserRole))))
        lay.addWidget(self.recent, 1)
        self.refresh()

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


class ModelsPage(QWidget):
    _doctor_done = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._doctor_done.connect(self._show_doctor)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 16, 16, 16)
        t = QLabel("Model Manager")
        t.setObjectName("title")
        lay.addWidget(t)
        note = QLabel("Installed weights are discovered in the Hugging Face cache and configured folders. "
                      "Engines run in your existing Python environments as isolated workers. "
                      "Nothing is downloaded automatically.")
        note.setWordWrap(True)
        note.setObjectName("muted")
        lay.addWidget(note)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Model", "Engine", "Format", "Size", "License", "Location"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        lay.addWidget(self.table, 1)
        self.eng_label = QLabel("")
        self.eng_label.setWordWrap(True)
        lay.addWidget(self.eng_label)
        row = QHBoxLayout()
        self.check_btn = QPushButton("Run doctor (small real inference)")
        self.check_btn.clicked.connect(self.run_doctor)
        row.addWidget(self.check_btn)
        row.addStretch(1)
        lay.addLayout(row)
        self.out = QPlainTextEdit()
        self.out.setReadOnly(True)
        self.out.setMaximumHeight(220)
        lay.addWidget(self.out)
        self.refresh()

    def refresh(self) -> None:
        models = engines.discover_models()
        self.table.setRowCount(len(models))
        for r, m in enumerate(models):
            for c, v in enumerate([m.name, m.engine, f"{m.format} · {m.quantization}",
                                   f"{m.size_bytes / 2**30:.2f} GiB", m.license, m.path]):
                item = QTableWidgetItem(v)
                item.setToolTip(v)
                self.table.setItem(r, c, item)
        lines = []
        for e in engines.engines():
            lines.append(f"{'✓' if e.available else '✗'} {e.label} — {e.python}"
                         f"{'' if e.available else ' (' + e.reason + ')'}")
        self.eng_label.setText("\n".join(lines))

    def run_doctor(self) -> None:
        self.check_btn.setEnabled(False)
        self.out.setPlainText("Running… (loads each model once on a 3 s synthetic tone)")

        def work():
            from ..doctor import run_doctor
            try:
                rep = run_doctor(inference=True)
                lines = []
                for inf in rep["inference"]:
                    if not inf.get("ok"):
                        lines.append(f"✗ {inf['model']}: {inf.get('error')}")
                        continue
                    b = inf["backend"]
                    lines.append(f"✓ {inf['model']}: {b.get('engine')} device={b.get('device')} "
                                 f"{b.get('compute_type', '')} · GPU offload: "
                                 f"{'yes' if inf['gpu_offload'] else 'no (CPU fallback)'} · load {inf['load_s']} s "
                                 f"· RTF {inf['rtf']} · peak RSS {inf['peak_rss_mb']} MiB")
                for d in rep["gpu"]["vulkan_devices"]:
                    lines.append(f"Vulkan device: {d['name']} [{d['driver']}]")
                text = "\n".join(lines) + ("\n\nOK" if rep["ok"] else "\n\nProblems: " + "; ".join(rep["problems"]))
            except Exception as exc:  # shown to the user
                text = f"Doctor failed: {exc}"
            self._doctor_done.emit(text)

        threading.Thread(target=work, daemon=True).start()

    def _show_doctor(self, text: str) -> None:
        self.out.setPlainText(text)
        self.check_btn.setEnabled(True)


class SettingsPage(QWidget):
    changed = Signal()

    def __init__(self, settings: QSettings, parent=None):
        super().__init__(parent)
        self.settings = settings
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 16, 16, 16)
        t = QLabel("Settings")
        t.setObjectName("title")
        lay.addWidget(t)
        box = QGroupBox("Appearance")
        form = QFormLayout(box)
        self.theme = QComboBox()
        for k, label in (("light", "Light"), ("dark", "Dark"), ("retro", "Retro beige")):
            self.theme.addItem(label, k)
        self.theme.setCurrentIndex(self.theme.findData(settings.value("theme", "light")))
        self.scale = QDoubleSpinBox()
        self.scale.setRange(0.8, 2.0)
        self.scale.setSingleStep(0.1)
        self.scale.setValue(float(settings.value("font_scale", 1.0)))
        self.puppy = QCheckBox("Show わんこ the puppy")
        self.puppy.setChecked(settings.value("puppy", True, type=bool))
        self.motion = QCheckBox("Reduce motion")
        self.motion.setChecked(settings.value("reduced_motion", False, type=bool))
        form.addRow("Theme", self.theme)
        form.addRow("Font scale", self.scale)
        form.addRow(self.puppy)
        form.addRow(self.motion)
        lay.addWidget(box)
        info = QGroupBox("Storage & privacy")
        il = QVBoxLayout(info)
        lbl = QLabel(f"Projects: {paths.projects_dir()}\nAudio cache: {paths.audio_cache_dir()}\n"
                     f"Config: {paths.config_path()}\n\nKotowanko sends nothing over the network. "
                     "Recognition workers run offline.")
        lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
        il.addWidget(lbl)
        lay.addWidget(info)
        lay.addStretch(1)
        for w in (self.theme,):
            w.currentIndexChanged.connect(self._save)
        self.scale.valueChanged.connect(self._save)
        self.puppy.toggled.connect(self._save)
        self.motion.toggled.connect(self._save)

    def _save(self) -> None:
        self.settings.setValue("theme", self.theme.currentData())
        self.settings.setValue("font_scale", self.scale.value())
        self.settings.setValue("puppy", self.puppy.isChecked())
        self.settings.setValue("reduced_motion", self.motion.isChecked())
        self.changed.emit()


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
        self.home = HomePage(self._open_media, self._open_project)
        self.models = ModelsPage()
        self.settings_page = SettingsPage(self.settings)
        self.settings_page.changed.connect(self._settings_changed)
        for label, page in (("🏠  Home", self.home), ("🎧  Transcribe", self.transcribe),
                            ("🧩  Models", self.models), ("⚙  Settings", self.settings_page)):
            self.nav.addItem(label)
            self.stack.addWidget(page)
        self.nav.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.nav.setCurrentRow(0)
        self.transcribe.status.connect(lambda m: self.statusBar().showMessage(m, 15000))
        self.transcribe.puppy_state.connect(self.puppy.set_state)

        self._actions()
        self.statusBar().showMessage("Ready. わんこ is napping.")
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
        act("Save", QKeySequence.Save, lambda: self.transcribe.commit_edit(advance=False))
        act("Undo", QKeySequence.Undo, self.transcribe.undo)
        act("Redo", QKeySequence.Redo, self.transcribe.redo)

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

    def _settings_changed(self) -> None:
        self.colors.update(theme.apply_theme(QApplication.instance(), self.settings.value("theme", "light"),
                                             float(self.settings.value("font_scale", 1.0))))
        self.puppy.setVisible(self.settings.value("puppy", True, type=bool))
        self.puppy.set_reduced_motion(self.settings.value("reduced_motion", False, type=bool))
        self.transcribe.table.viewport().update()

    def closeEvent(self, ev) -> None:
        if self.transcribe.running:
            r = QMessageBox.question(self, "Kotowanko", "Recognition is running. Cancel it and quit?")
            if r != QMessageBox.Yes:
                ev.ignore()
                return
        self.settings.setValue("geometry", self.saveGeometry())
        self.transcribe.shutdown()
        super().closeEvent(ev)
