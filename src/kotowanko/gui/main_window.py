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
from ..services import translate as trsvc
from ..translate.server import get_model
from ..timebase import fmt_clock, parse_clock
from . import theme
from .idle import IdleWatcher
from .video_dialog import VideoDialog, VideoJob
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


class SegmentTable(QTableView):
    """Table with single-key review shortcuts (inactive while typing/IME)."""

    key_action = Signal(str)

    KEYS = {Qt.Key_Space: "play", Qt.Key_J: "prev", Qt.Key_K: "next", Qt.Key_L: "loop",
            Qt.Key_A: "approve", Qt.Key_D: "defer", Qt.Key_Return: "edit", Qt.Key_Enter: "edit",
            Qt.Key_Comma: "frame_back", Qt.Key_Period: "frame_fwd", Qt.Key_T: "translate",
            Qt.Key_N: "next_review", Qt.Key_P: "prev_review", Qt.Key_H: "try_harder",
            Qt.Key_S: "split", Qt.Key_M: "merge"}

    def keyPressEvent(self, ev) -> None:
        if ev.modifiers() in (Qt.NoModifier, Qt.KeypadModifier) and Qt.Key_1 <= ev.key() <= Qt.Key_9:
            self.key_action.emit(f"candidate:{ev.key() - Qt.Key_1}")
            ev.accept()
            return
        if ev.modifiers() in (Qt.NoModifier, Qt.KeypadModifier) and ev.key() in self.KEYS:
            self.key_action.emit(self.KEYS[ev.key()])
            ev.accept()
            return
        super().keyPressEvent(ev)


class TranscribePage(QWidget):
    status = Signal(str)
    puppy_state = Signal(str)
    _tr_unloaded = Signal(str)  # emitted from the idle watchdog thread

    def __init__(self, colors: dict, settings: QSettings, parent=None):
        super().__init__(parent)
        self._tr_unloaded.connect(self._on_tr_unloaded, Qt.QueuedConnection)
        self.colors = colors
        self.settings = settings
        self.info: MediaInfo | None = None
        self.project: Project | None = None
        self.project_path: Path | None = None
        self.source_id: str | None = None
        self.current: Segment | None = None
        self.thread: QThread | None = None
        self.job: TranscribeJob | TranslateJob | None = None
        self.tr_session: trsvc.TranslationSession | None = None
        self.target = "en"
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
        self.run_btn.clicked.connect(lambda: self.start_transcription())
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
        from .timeline import Timeline
        self.timeline = Timeline(colors)
        self.timeline.seek.connect(lambda t: self.player.seek(t))
        self.timeline.select.connect(self._timeline_select)
        self.timeline.retime.connect(self._timeline_retime)
        self.timeline.lock.connect(self._timeline_lock)
        self.timeline.split.connect(self.split_current)
        self.timeline.merge.connect(self.merge_current)
        self.player.position_changed.connect(self.timeline.set_playhead)
        lv.addWidget(self.timeline)
        split.addWidget(left)

        right = QSplitter(Qt.Vertical)
        self.model = SegmentsModel(colors)
        self.table = SegmentTable()
        self.table.setModel(self.model)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        # Shift/Ctrl+click selects several lines (to send only those to Claude/Codex); the current row is edited
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setAlternatingRowColors(False)
        self.table.verticalHeader().hide()
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(3, QHeaderView.Stretch)
        hh.setSectionResizeMode(4, QHeaderView.Stretch)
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
        self.romaji_label = QLabel("")
        self.romaji_label.setWordWrap(True)
        self.romaji_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.romaji_label.setAccessibleName("Romaji")
        self.raw_label = QLabel("")
        self.raw_label.setWordWrap(True)
        self.raw_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.flags_label = QLabel("")
        self.flags_label.setWordWrap(True)
        self.flags_label.setObjectName("muted")
        self.en_label = QLabel("English")
        self.en_label.setObjectName("muted")
        self.en_label.setWordWrap(True)
        self.en_editor = QPlainTextEdit()
        self.en_editor.setPlaceholderText("English translation (optional). Typing here makes it a manual "
                                          "translation that machine runs never overwrite. Ctrl+Enter saves.")
        self.en_editor.setAccessibleName("English translation")
        self.en_editor.setMaximumHeight(80)
        self.en_editor.installEventFilter(self)
        trow = QHBoxLayout()
        self.tr_missing_btn = QPushButton("Translate missing")
        self.tr_missing_btn.setToolTip("Translate lines without a current translation (local model; "
                                       "approved and manual lines are never touched). T in the list: this line.")
        self.tr_missing_btn.clicked.connect(lambda: self.start_translation(only_current=False))
        self.tr_line_btn = QPushButton("Retranslate line")
        self.tr_line_btn.clicked.connect(lambda: self.start_translation(only_current=True))
        self.tr_approve_btn = QPushButton("Approve EN ✓")
        self.tr_approve_btn.clicked.connect(self.approve_translation)
        self.tr_unload_btn = QPushButton("Unload translator")
        self.tr_unload_btn.setToolTip("Free the GPU memory used by the translation model")
        self.tr_unload_btn.clicked.connect(self.unload_translator)
        self.names_btn = QPushButton("Names…")
        self.names_btn.setToolTip("Character and other names found in this series; the translator keeps "
                                  "their spelling consistent")
        self.names_btn.clicked.connect(self.edit_names)
        self.polish_btn = QPushButton("Polish…")
        self.polish_btn.setToolTip("Second pass: a stronger model reads whole scenes and fixes mistranslations, "
                                   "literal idioms and wrong subjects. Claude/Codex send lines to their service; "
                                   "a local model keeps everything here.")
        self.polish_btn.clicked.connect(self.polish_translation)
        self.hosted_btn = QPushButton("Claude/Codex…")
        self.hosted_btn.setToolTip("Translate the Japanese with your installed Claude or Codex CLI: the whole "
                                   "episode, or the lines selected in the list (Shift/Ctrl+click). Sends those "
                                   "lines to Anthropic or OpenAI; asks first.")
        self.hosted_btn.clicked.connect(self.translate_hosted)
        self.export_lang = QComboBox()
        self.export_lang.addItem("Japanese", "ja")
        self.export_lang.addItem("English", "en")
        self.export_lang.addItem("Romaji", "romaji")
        self.export_lang.addItem("Hiragana", "hiragana")
        self.export_lang.addItem("Katakana", "katakana")
        self.export_lang.addItem("English + Japanese (ASS)", "en+ja")
        self.export_lang.addItem("English + Japanese + romaji (ASS)", "en+ja+romaji")
        self.export_lang.addItem("Furigana (kanji with readings)", "furigana")
        self.export_lang.addItem("Karaoke (Japanese, ASS)", "karaoke")
        self.export_lang.addItem("Karaoke + romaji (ASS)", "karaoke+romaji")
        self.export_lang.setToolTip("Language to export")
        for b in (self.tr_missing_btn, self.tr_line_btn, self.tr_approve_btn, self.polish_btn, self.hosted_btn,
                  self.names_btn, self.tr_unload_btn):
            trow.addWidget(b)
        trow.addStretch(1)
        self.script_combo = QComboBox()
        self.script_combo.setToolTip("Show the Japanese column in the list as written, in romaji or in hiragana "
                                     "(the lines themselves are not changed; hover a line for the original)")
        for label, code in (("Japanese", "ja"), ("Romaji", "romaji"), ("Hiragana", "hiragana")):
            self.script_combo.addItem(label, code)
        self.script_combo.currentIndexChanged.connect(self._script_changed)
        trow.addWidget(QLabel("List shows"))
        trow.addWidget(self.script_combo)
        trow.addWidget(QLabel("Export"))
        trow.addWidget(self.export_lang)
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
        self.export_fmt = QComboBox()
        for label, fmt in (("SRT", "srt"), ("ASS (styled)", "ass"), ("WebVTT", "vtt"), ("LRC (lyrics)", "lrc"),
                           ("Text", "txt")):
            self.export_fmt.addItem(label, fmt)
        self.export_fmt.setToolTip("Subtitle format. Two languages in one file (bilingual) need ASS.")
        self.export_btn = QPushButton("Export…")
        self.export_btn.clicked.connect(lambda: self.export(self.export_fmt.currentData()))
        self.video_btn = QPushButton("Video…")
        self.video_btn.setToolTip("Add subtitle tracks to a copy of the video, or burn them into the picture")
        self.video_btn.clicked.connect(self.make_video)
        self.preview_btn = QPushButton("Preview")
        self.preview_btn.setCheckable(True)
        self.preview_btn.setToolTip("Show the selected export language in the player as styled ASS (libass), "
                                    "exactly as it will look")
        self.preview_btn.toggled.connect(self._preview_toggled)
        self.export_lang.currentIndexChanged.connect(lambda _i: self.preview_btn.isChecked() and
                                                     self._preview_toggled(True))
        self.anki_btn = QPushButton("Anki…")
        self.anki_btn.setToolTip("Export this project's vocabulary (word, reading, meaning, example line) as an "
                                 "Anki-importable TSV (needs the offline dictionary)")
        self.anki_btn.clicked.connect(self.export_anki)
        # kept for compatibility with older code paths and tests
        self.export_srt, self.export_txt = self.export_btn, self.export_fmt
        self.saveproj_btn = QPushButton("💾 Save project")
        self.saveproj_btn.setToolTip("Ctrl+S: save every change to disk now (edits are also saved as you go)")
        self.saveproj_btn.clicked.connect(self.save_project)
        self.harder_btn = QPushButton("Try harder")
        self.harder_btn.setToolTip("H: recognise this line again from cleaned-up audio with each recogniser; "
                                   "the different hearings become alternatives (1–9). Nothing is replaced.")
        self.harder_btn.clicked.connect(self.try_harder)
        self.speakers_btn = QPushButton("Speakers")
        self.speakers_btn.setToolTip("Label every line by speaker (who speaks when). Heuristic; Ctrl+Z undoes.")
        self.speakers_btn.clicked.connect(self.label_speakers)
        for b in (self.saveproj_btn, self.save_btn, self.replay_btn, self.loop_btn, self.approve_btn, self.revert_btn,
                  self.harder_btn, self.speakers_btn):
            btns.addWidget(b)
        btns.addStretch(1)
        btns.addWidget(self.export_fmt)
        btns.addWidget(self.export_btn)
        btns.addWidget(self.preview_btn)
        btns.addWidget(self.video_btn)
        btns.addWidget(self.anki_btn)
        ev.addWidget(self.seg_label)
        ev.addWidget(self.editor)
        ev.addWidget(self.romaji_label)
        ev.addWidget(self.raw_label)
        ev.addWidget(self.flags_label)
        ev.addLayout(btns)
        ev.addWidget(self.en_label)
        ev.addWidget(self.en_editor)
        ev.addLayout(trow)
        right.addWidget(editor)
        from .words_panel import WordsPanel
        self.words = WordsPanel()
        right.addWidget(self.words)
        right.setStretchFactor(0, 5)
        right.setStretchFactor(1, 2)
        right.setStretchFactor(2, 2)
        right.setSizes([380, 330, 320])
        right.setCollapsible(0, False)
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
        if obj is self.en_editor and ev.type() == ev.Type.KeyPress:
            if ev.key() in (Qt.Key_Return, Qt.Key_Enter) and ev.modifiers() & Qt.ControlModifier:
                self.commit_edit(advance=True)
                return True
            if ev.key() == Qt.Key_Escape:
                self._load_editor(self.current)
                self.table.setFocus()
                return True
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
        import json as _json
        kind = (_json.loads(src["probe_json"] or "{}") or {}).get("kind")
        if kind in ("srt", "text"):
            self.open_text_project(path, Path(src["path"]).name)
            return
        media = Path(src["path"])
        if not media.is_file():
            media = self._relink(path, src)
            if media is None:
                return
        self.open_media(media, path)

    def open_text_project(self, path: Path, name: str) -> None:
        """A project imported from subtitles/text: no media, editing and translation only."""
        self.info = None
        self.stream_combo.clear()
        self.media_label.setText(f"Text project · {name} (no media)")
        self.media_label.setToolTip(str(path))
        self._open_project_file(path, path)
        self._update_enabled()
        self.status.emit(f"Opened text project {path.name}")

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
        if self.info is not None:
            def wav(path=target):
                from ..services.diarize import source_audio
                with Project.open(path) as p:
                    return source_audio(p)[1].path
            self.timeline.load_waveform(wav)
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
        from .timeline import Block
        self.timeline.set_blocks([Block(s.id, float(s.start), float(s.end), s.text_ja, tuple(s.locks),
                                        s.review_state) for s in segs if not s.formatting.get("untimed")])
        self.current = None
        row = self.model.row_of(keep_id) if keep_id else (0 if segs else -1)
        if row >= 0:
            self.table.selectRow(row)
        else:
            self._load_editor(None)
        self._update_enabled()

    # -- recognition -----------------------------------------------------------------
    def start_transcription(self, allow_fewer: bool = False) -> None:
        if not self.info or self.running:
            return
        try:
            start = parse_clock(self.start_edit.text() or "0")
            end = parse_clock(self.end_edit.text()) if self.end_edit.text().strip() else None
        except (ValueError, ZeroDivisionError):
            self._error("Range times must look like 1:30, 0:01:30.250 or 90")
            return
        self.commit_edit(advance=False)
        preset = self.preset_combo.currentData()
        if preset != "lyrics" and not allow_fewer and self._is_song():
            box = QMessageBox(QMessageBox.Question, "Kotowanko",
                              "This file was recognised as a song (Lyrics preset). Speech presets listen to the "
                              "whole mix and usually hear only a line or two of singing.\n\nUse the Lyrics preset?",
                              parent=self)
            lyr = box.addButton("Use Lyrics", QMessageBox.AcceptRole)
            box.addButton(f"Continue with {self.preset_combo.currentText()}", QMessageBox.DestructiveRole)
            box.addButton(QMessageBox.Cancel)
            box.exec()
            if box.clickedButton() is lyr:
                self.preset_combo.setCurrentIndex(self.preset_combo.findData("lyrics"))
                preset = "lyrics"
            elif box.buttonRole(box.clickedButton()) != QMessageBox.DestructiveRole:
                return
        req = tsvc.TranscribeRequest(
            media=self.info.path, project=self.project_path, stream_index=self.stream_combo.currentData(),
            start=start, end=end, preset=preset, allow_fewer=allow_fewer,
            initial_prompt=self.prompt_edit.text().strip() or None)
        self._run_job(TranscribeJob(req), "listen")

    def _script_changed(self) -> None:
        opt = None
        if self.project is not None:
            try:
                from ..services import romanize as rz
                opt = rz.options_from(self.project)
            except Exception:
                opt = None
        self.model.set_script(self.script_combo.currentData(), opt)
        if self.current is not None:
            row = self.model.row_of(self.current.id)
            if row >= 0:
                self.table.selectRow(row)

    def _is_song(self) -> bool:
        try:
            return self.project is not None and any(r["preset"] == "lyrics" for r in self.project.runs())
        except Exception:
            return False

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
        if res.held_back:
            QTimer.singleShot(300, lambda: self._ask_replace(res.held_back))
            self.status.emit(f"Kept your {res.held_back['current']} lines: the new recognition heard only "
                             f"{res.held_back['new']}.")
            self.puppy_state.emit("warn")
            return
        if self.preset_combo.currentData() == "lyrics":
            # second hearing, uncertain lines, repeats — queued right after the thread winds down
            QTimer.singleShot(300, self.analyze_lyrics)
        else:
            QTimer.singleShot(300, self.second_listen)
        b = res.backend
        dev = b.get("device", "?")
        note = "" if b.get("gpu") else " (CPU)"
        self.status.emit(f"{res.segments} lines, {res.flagged} flagged · {b.get('engine')} {dev}{note} · "
                         f"RTF {b.get('rtf')} · saved to {res.project.name}")
        self.puppy_state.emit("wag")
        QTimer.singleShot(4000, lambda: self.puppy_state.emit("nap"))

    def _ask_replace(self, held: dict) -> None:
        answer = QMessageBox.question(
            self, "Kotowanko",
            f"{self.preset_combo.currentText()} heard only {held['new']} line(s) here, where the current version has "
            f"{held['current']}, so your lines were kept.\n\nThis usually means the preset doesn't suit this audio "
            "(a speech preset on a song, or the wrong audio track).\n\nReplace the lines anyway? (Ctrl+Z undoes it.)",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer == QMessageBox.Yes:
            self.start_transcription(allow_fewer=True)

    def _on_failed(self, msg: str, cancelled: bool) -> None:
        if self.project_path and self.project_path.exists():
            self.project = Project.open(self.project_path)
        self.reload_segments()
        if cancelled:
            self.status.emit("Cancelled; finished lines are kept.")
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
        if hasattr(self, "words"):
            self.words.set_line(seg.text_ja if seg else "")
        if hasattr(self, "timeline"):
            self.timeline.set_current(seg.id if seg else None)
        self.editor.blockSignals(True)
        self.en_editor.blockSignals(True)
        if seg is None:
            self.editor.setPlainText("")
            self.seg_label.setText("No segment selected")
            self.raw_label.setText("")
            self.flags_label.setText("")
        else:
            self.editor.setPlainText(seg.text_ja)
            who = f" · {seg.speaker}" if seg.speaker else ""
            self.seg_label.setText(f"{fmt_clock(seg.start)} → {fmt_clock(seg.end)}  "
                                   f"({float(seg.duration):.2f} s) · {seg.review_state}{who}")
            raw = self.project.raw_segment(seg.raw_segment_id) if (self.project and seg.raw_segment_id) else None
            if raw is not None:
                run = self.project.db.execute("SELECT model, engine FROM runs WHERE id=?",
                                              (raw["run_id"],)).fetchone()
                same = raw["text"] == seg.text_ja
                self.raw_label.setText(f"Raw ({run['model']}): {raw['text']}" + ("" if not same else "  · unchanged"))
            else:
                self.raw_label.setText("")
            lines = [("heuristic · " if f.get("heuristic") else "") + f.get("detail", f["code"]) for f in seg.flags]
            for k, c in enumerate(self._candidates(seg)[:9]):
                lines.append(f"[{k + 1}] {c['text']}   ({c.get('engine', '?')}; press {k + 1} in the list to use)")
            self.flags_label.setText("\n".join(lines))
        self.romaji_label.setText(self._romaji_for(seg))
        tr = (seg.translations.get(self.target) if seg else None) or {}
        self.en_editor.setPlainText(tr.get("text", "") if isinstance(tr, dict) else "")
        if seg is None or not tr:
            self.en_label.setText("English — not translated yet")
        else:
            bits = [f"English — {tr.get('state', '?')}"]
            if tr.get("model") and tr.get("state") != "manual":
                bits.append(tr["model"])
            if tr.get("stale"):
                bits.append("⟳ stale: Japanese changed since")
            for pr in tr.get("problems") or []:
                bits.append("⚑ " + pr)
            rev = tr.get("review") or {}
            if rev.get("draft") and rev.get("text") == tr.get("text") or (rev.get("draft") and tr.get("unit_text")):
                bits.append(f"polished by {rev.get('by')}: {rev.get('reason', '')}")
                bits.append(f"first draft: {rev['draft']}")
            self.en_label.setText(" · ".join(bits))
        self.editor.blockSignals(False)
        self.en_editor.blockSignals(False)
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
        tr = seg.translations.get(self.target) or {}
        en = self.en_editor.toPlainText().strip()
        if en and en != (tr.get("text") or "").strip():
            try:
                seg = trsvc.set_manual_translation(self.project, seg.id, self.target, en)
            except ProjectError as exc:
                self._error(str(exc))
                return
            self.current = seg
            self.model.replace(seg)
            self._load_editor(seg)
            self.status.emit("Saved manual English translation.")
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

    def _candidates(self, seg) -> list[dict]:
        out = []
        for c in (seg.formatting.get("candidates") or []):
            if c.get("text") and c["text"] != seg.text_ja:
                out.append(c)
        if seg.raw_segment_id and self.project:
            raw = self.project.raw_segment(seg.raw_segment_id)
            if raw is not None:
                span = seg.formatting.get("raw_span")
                rt = raw["text"].strip()
                original = rt[span[0]:span[1]].strip() if span else rt
                if original and original != seg.text_ja and all(c["text"] != original for c in out):
                    out.insert(0, {"text": original, "engine": "original recognition"})
        return out

    def use_candidate(self, k: int) -> None:
        if not self.current or not self.project:
            return
        cands = self._candidates(self.current)
        if k < len(cands):
            self.editor.setPlainText(cands[k]["text"])
            self.commit_edit(advance=False)
            self.status.emit(f"Used alternative {k + 1} ({cands[k].get('engine', '')}). Ctrl+Z undoes it.")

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
        elif action == "translate":
            self.start_translation(only_current=True)
        elif action.startswith("candidate:"):
            self.use_candidate(int(action.split(":")[1]))
        elif action in ("next_review", "prev_review"):
            self.jump_review(1 if action == "next_review" else -1)
        elif action == "try_harder":
            self.try_harder()
        elif action == "split":
            self.split_current()
        elif action == "merge":
            self.merge_current()
        elif action == "frame_back":
            self.player.frame_step(back=True)
        elif action == "frame_fwd":
            self.player.frame_step()
        _ = row

    # -- timeline editing (all through the store: undoable) -------------------------------------------
    def _timeline_select(self, seg_id: str) -> None:
        row = self.model.row_of(seg_id)
        if row >= 0 and row != self.table.currentIndex().row():
            self.table.selectRow(row)

    def _timeline_retime(self, seg_id: str, start: float, end: float) -> None:
        if not self.project or self.running:
            self.reload_segments(seg_id)
            return
        seg = self.project.get_segment(seg_id)
        tb = seg.tb
        try:
            self.project.set_times(seg_id, tb.from_seconds_round(Fraction(start).limit_denominator(100000)),
                                   tb.from_seconds_round(Fraction(end).limit_denominator(100000)))
        except ProjectError as exc:
            self._error(str(exc))
        self.reload_segments(seg_id)
        self.status.emit(f"Retimed to {start:.2f}–{end:.2f} s (Ctrl+Z undoes).")

    def _timeline_lock(self, seg_id: str, field: str, on: bool) -> None:
        if not self.project:
            return
        seg = self.project.get_segment(seg_id)
        locks = set(seg.locks) | {field} if on else set(seg.locks) - {field}
        self.project.set_locks(seg_id, sorted(locks))
        self.reload_segments(seg_id)

    def split_current(self) -> None:
        if not self.current or not self.project or self.running:
            return
        self.commit_edit(advance=False)
        seg = self.project.get_segment(self.current.id)
        t = self.player.position() if self.player.ok else float(seg.start + seg.end) / 2
        if not float(seg.start) < t < float(seg.end):
            self.status.emit("Put the playhead inside the line to split it (click the timeline).")
            return
        frac = (t - float(seg.start)) / float(seg.duration)
        cut = round(len(seg.text_ja) * frac)
        try:  # cut at the nearest word boundary
            from ..japanese import morph
            bounds = [tok.offset for tok in morph.tokenize(seg.text_ja) if tok.offset > 0]
            if bounds:
                cut = min(bounds, key=lambda b: abs(b - cut))
        except Exception:
            pass
        cut = min(max(1, cut), max(1, len(seg.text_ja) - 1))
        try:
            first, _second = self.project.split(seg.id, seg.tb.from_seconds_round(Fraction(t).limit_denominator(100000)),
                                                cut)
        except ProjectError as exc:
            self._error(str(exc))
            return
        self.reload_segments(first.id)
        self.status.emit("Split the line (Ctrl+Z undoes).")

    def merge_current(self) -> None:
        if not self.current or not self.project or self.running:
            return
        self.commit_edit(advance=False)
        segs = self.model.segs
        i = next((k for k, s in enumerate(segs) if s.id == self.current.id), -1)
        if i < 0 or i + 1 >= len(segs):
            return
        try:
            merged = self.project.merge([segs[i].id, segs[i + 1].id])
        except ProjectError as exc:
            self._error(str(exc))
            return
        self.reload_segments(merged.id)
        self.status.emit("Merged with the next line (Ctrl+Z undoes).")

    def _needs_review(self, seg) -> bool:
        """Flagged by a heuristic, or alternatives were heard that differ from the line."""
        if seg.review_state in ("approved", "edited"):
            return False
        return seg.review_state in ("flagged", "deferred") or bool(seg.flags) or bool(self._candidates(seg))

    def jump_review(self, step: int) -> None:
        """Uncertainty review queue: next/previous line that still needs a look (N / P)."""
        segs = self.model.segs
        if not segs:
            return
        row = self.table.currentIndex().row()
        for k in range(1, len(segs) + 1):
            r = (row + step * k) % len(segs)
            if self._needs_review(segs[r]):
                self.table.selectRow(r)
                self.play_row(r)
                left = sum(1 for s in segs if self._needs_review(s))
                self.status.emit(f"{left} line(s) still need a look (N next, P previous, A approve, 1–9 use an "
                                 "alternative, H try harder).")
                return
        self.status.emit("Nothing left to review.")

    def try_harder(self) -> None:
        if not self.current or not self.project_path or self.running:
            return
        self.commit_edit(advance=False)
        from ..services.escalate import escalate
        sid, path = self.current.id, self.project_path
        self._run_job(FunctionJob(lambda progress, cancel: escalate(path, sid, progress=progress, cancel=cancel),
                                  lambda r: (f"Tried {len(r.attempts)} ways: {r.candidates} distinct hearing(s) "
                                             "added as alternatives (keys 1–9). Nothing was replaced.")), "listen")

    def second_listen(self) -> None:
        if not self.project_path or self.running or not self.info:
            return
        from ..services import second_listen as SL
        if not SL.pending(self.project_path):
            return
        path = self.project_path
        self._run_job(FunctionJob(lambda progress, cancel: SL.run(path, progress=progress, cancel=cancel),
                                  lambda r: (f"Second listen: added {r.added} missed line(s), fixed {r.replaced} thin "
                                             f"line(s) ({r.english} English), ignored {r.skipped_noise} noise. "
                                             "They are flagged: press N to review.")), "listen")

    def polish_translation(self) -> None:
        if not self.project_path or self.running:
            return
        self.commit_edit(advance=False)
        from ..services import review as RV
        from .review_dialog import ReviewDialog
        selected = self.selected_ids()
        dlg = ReviewDialog(self, "polish", len(selected))
        if dlg.exec() != ReviewDialog.Accepted:
            return
        reviewer, model = dlg.choice()
        req = RV.ReviewRequest(project=self.project_path, reviewer=reviewer, model=model, target=self.target,
                               force=dlg.forced(), segment_ids=selected if dlg.only_selected() else None)
        if self.tr_session is not None and reviewer.startswith("local:"):
            self.tr_session.close()  # one model on the GPU at a time; the translator reloads when next used

        def done(r):
            return (f"Polished with {r.reviewer}: changed {r.changed} of {r.reviewed} line(s); "
                    f"{r.misheard} may be misheard (flagged: N). The first draft is kept on each changed line. "
                    f"· {r.elapsed_s} s")
        self._run_job(FunctionJob(lambda progress, cancel: RV.review_project(req, progress, cancel), done), "study")

    def selected_ids(self) -> list[str]:
        """Ids of the lines selected in the list (several with Shift/Ctrl+click), in list order."""
        rows = sorted({i.row() for i in self.table.selectionModel().selectedRows()})
        return [self.model.segs[r].id for r in rows if 0 <= r < len(self.model.segs)]

    def translate_hosted(self) -> None:
        """Translate the Japanese with the user's Claude or Codex CLI (asks, and names the service, first)."""
        if not self.project_path or not self.model.segs or self.running:
            return
        self.commit_edit(advance=False)
        from .review_dialog import ReviewDialog
        selected = self.selected_ids()
        dlg = ReviewDialog(self, "translate", len(selected))
        if dlg.exec() != ReviewDialog.Accepted:
            return
        name, alias = dlg.choice()
        model = get_model(name + (f":{alias}" if alias else ""))
        # its own session: the local translator (and its GPU memory) is left as it is
        session = trsvc.TranslationSession(model, idle_timeout=None)
        req = trsvc.TranslateRequest(project=self.project_path, target=self.target, model=model.id,
                                     segment_ids=selected if dlg.only_selected() else None,
                                     force=dlg.forced(), source_id=self.source_id)
        self._run_job(TranslateJob(req, session), "study")

    def analyze_lyrics(self) -> None:
        if not self.project_path or self.running:
            return
        from ..services.lyrics import analyze
        path = self.project_path
        self._run_job(FunctionJob(lambda progress, cancel: analyze(path, progress=progress, cancel=cancel),
                                  lambda r: (f"Lyrics: {r.uncertain} of {r.lines} line(s) uncertain (flagged, left "
                                             f"as heard; alternatives on keys 1–9), {r.repeats} repeated passage(s). "
                                             "Export → Karaoke for timed lyrics.")), "listen")

    def label_speakers(self) -> None:
        if not self.project_path or self.running:
            return
        self.commit_edit(advance=False)
        from ..services.diarize import diarize_project
        path = self.project_path
        self._run_job(FunctionJob(lambda progress, cancel: diarize_project(path, progress=progress, cancel=cancel),
                                  lambda r: (f"{r.speakers} speaker(s) found; {r.labelled} line(s) labelled "
                                             f"(heuristic, about 4 in 5 right on our test episode; Ctrl+Z undoes).")),
                      "listen")

    def _on_function_done(self, res) -> None:
        keep = self.current.id if self.current else None
        if self.project_path and self.project_path.exists():
            self.project = Project.open(self.project_path)
        self.current = None
        self.reload_segments(keep)
        self.status.emit(self._fn_describe(res) if getattr(self, "_fn_describe", None) else "Done.")
        self.puppy_state.emit("wag")
        QTimer.singleShot(4000, lambda: self.puppy_state.emit("nap"))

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

    def _romaji_for(self, seg) -> str:
        if seg is None or not seg.text_ja.strip():
            return ""
        try:
            from ..services import romanize as rz
            opt = rz.options_from(self.project)
            text = rz.segment_romaji(seg, opt)
            mark = "🔒 " if "romaji" in seg.locks else ""
            return f"{mark}{text}"
        except Exception as exc:  # morphology missing: say so, keep editing usable
            return f"(romaji unavailable: {exc})"

    # -- translation ---------------------------------------------------------------
    def start_translation(self, only_current: bool) -> None:
        if not self.project_path or not self.model.segs or self.running:
            return
        self.commit_edit(advance=False)
        try:
            model = get_model(None)
        except KeyError as exc:
            self._error(f"{exc}\n\nRegister one with `kotowanko models add-translator`.")
            return
        if self.tr_session is None or self.tr_session.model.id != model.id:
            if self.tr_session:
                self.tr_session.close()
            self.tr_session = trsvc.TranslationSession(model, on_unload=self._tr_unloaded.emit)
        ids = [self.current.id] if (only_current and self.current) else None
        req = trsvc.TranslateRequest(project=self.project_path, target=self.target, model=model.id,
                                     segment_ids=ids, force=only_current, source_id=self.source_id)
        self._run_job(TranslateJob(req, self.tr_session), "study")

    def _run_job(self, job, puppy: str) -> None:
        if self.project:
            self.project.close()
            self.project = None
        self.job = job
        self.thread = QThread(self)
        self.job.moveToThread(self.thread)
        self.thread.started.connect(self.job.run)
        self.job.progress.connect(self._on_progress)
        if isinstance(job, VideoJob):
            self.job.finished.connect(self._on_video_done)
        elif isinstance(job, FunctionJob):
            self._fn_describe = job.describe  # kept: thread cleanup may clear self.job first
            self.job.finished.connect(self._on_function_done)
        elif isinstance(job, TranslateJob):
            self.job.finished.connect(self._on_translated)
        else:
            self.job.finished.connect(self._on_done)
        self.job.failed.connect(self._on_failed)
        for sig in (self.job.finished, self.job.failed):
            sig.connect(self.thread.quit)
        self.thread.finished.connect(self._thread_cleanup)
        self.progress.setValue(0)
        self.progress.show()
        self.run_btn.hide()
        self.cancel_btn.show()
        self.puppy_state.emit(puppy)
        self._update_enabled(running=True)
        self.thread.start()

    def _on_translated(self, res) -> None:
        keep = self.current.id if self.current else None
        self.project = Project.open(res.project)
        self.current = None
        self.reload_segments(keep)
        b = res.backend
        msg = (f"Translated {res.translated} line(s) with {res.model}"
               f"{' on ' + str(b.get('device')) if b.get('device') else ''}; "
               f"kept {res.skipped_protected} approved/manual; {len(res.flagged)} flagged · {res.elapsed_s} s")
        self.status.emit(msg)
        self.puppy_state.emit("warn" if res.flagged else "wag")
        QTimer.singleShot(4000, lambda: self.puppy_state.emit("nap"))

    def approve_translation(self) -> None:
        self.commit_edit(advance=False)
        if not self.current or not self.project:
            return
        try:
            seg = trsvc.approve_translation(self.project, self.current.id, self.target)
        except ProjectError as exc:
            self._error(str(exc))
            return
        self.current = seg
        self.model.replace(seg)
        self._load_editor(seg)

    def edit_names(self) -> None:
        if not self.project_path or self.running:
            return
        self.commit_edit(advance=False)
        from .names_dialog import NamesDialog
        NamesDialog(self.project_path, self).exec()

    def _on_tr_unloaded(self, msg: str) -> None:
        self.status.emit(msg)
        self._update_enabled()

    def unload_translator(self) -> None:
        if self.tr_session:
            self.tr_session.close()
            self.status.emit("Translation model unloaded; GPU memory freed.")
        self._update_enabled()

    # -- export --------------------------------------------------------------------
    def export(self, fmt: str) -> None:
        self.commit_edit(advance=False)
        if not self.project or not self.model.segs:
            return
        lang = self.export_lang.currentData()
        if ("+" in lang or lang == "karaoke") and fmt != "ass":
            fmt = "ass"  # bilingual tracks only exist in ASS
            self.export_fmt.setCurrentIndex(self.export_fmt.findData("ass"))
        name = export_svc.default_name(self.project, self.source_id, lang, fmt)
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
            res = export_svc.export(self.project, fmt, dest, lang, self.source_id, overwrite=True)
        except (OSError, ProjectError) as exc:
            self._error(str(exc))
            return
        self.settings.setValue("export_dir", str(dest.parent))
        ok = "verified" if res.verified else "VERIFICATION FAILED"
        self.status.emit(f"Exported {dest.name}: {res.events} lines, {ok} — {res.detail}")
        if not res.verified:
            self._error(f"Export written but verification failed: {res.detail}")

    def _preview_toggled(self, on: bool) -> None:
        if not on or not self.project:
            self.player.preview_subtitles(None)
            return
        import tempfile
        lang = self.export_lang.currentData()
        if not hasattr(self, "_preview_dir"):
            self._preview_dir = Path(tempfile.mkdtemp(prefix="kotowanko-preview-"))
        dest = self._preview_dir / f"preview.{lang.replace('+', '-')}.ass"
        try:
            export_svc.export(self.project, "ass", dest, lang, self.source_id, overwrite=True)
        except (OSError, ProjectError) as exc:
            self.preview_btn.setChecked(False)
            self._error(str(exc))
            return
        self.player.preview_subtitles(str(dest))
        self.status.emit("Previewing styled subtitles in the player (toggle Preview to hide).")

    def save_project(self) -> None:
        """Commit the line being edited (Japanese and English) and write everything durably to disk."""
        if not self.project:
            return
        self.commit_edit(advance=False)
        try:
            self.project.checkpoint()  # fold the write-ahead log into the project file
        except Exception as exc:  # noqa: BLE001 - shown, never swallowed
            self._error(f"Could not save: {exc}")
            return
        self.status.emit(f"Saved {self.project_path.name} — all changes are on disk.")
        self.puppy_state.emit("wag")
        QTimer.singleShot(2500, lambda: self.puppy_state.emit("nap"))

    def make_video(self) -> None:
        self.commit_edit(advance=False)
        if not self.project_path or not self.info or self.running:
            if not self.info:
                self._error("This project has no video file attached.")
            return
        dlg = VideoDialog(self.info.path, self.project_path, self)
        if dlg.exec() != VideoDialog.Accepted:
            return
        req = dlg.request()
        if req.dest.exists():
            r = QMessageBox.question(self, "Kotowanko", f"{req.dest.name} exists. Replace it?")
            if r != QMessageBox.Yes:
                return
        self._run_job(VideoJob(req), "study")

    def _on_video_done(self, res) -> None:
        if self.project_path and self.project_path.exists():
            self.project = Project.open(self.project_path)
        self.reload_segments(self.current.id if self.current else None)
        self.status.emit(f"✓ {res.path.name}: {res.detail}")
        self.puppy_state.emit("wag")
        QTimer.singleShot(4000, lambda: self.puppy_state.emit("nap"))

    def export_anki(self) -> None:
        self.commit_edit(advance=False)
        if not self.project_path:
            return
        from ..japanese import dictionary
        ok, why = dictionary.available()
        if not ok:
            self._error(f"The offline dictionary is not installed ({why}). Install it on the Models page.")
            return
        start = Path(self.settings.value("export_dir", str(Path.home()))) / f"{self.project_path.stem}.anki.tsv"
        path, _ = QFileDialog.getSaveFileName(self, "Export Anki notes", str(start), "Tab-separated (*.tsv)")
        if not path:
            return
        from ..services.study import export_anki
        try:
            n = export_anki(self.project_path, Path(path), source_id=self.source_id, overwrite=True)
        except (OSError, ProjectError, ValueError) as exc:
            self._error(str(exc))
            return
        self.status.emit(f"Wrote {n} Anki notes to {Path(path).name} (import as tab-separated, HTML on).")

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
        for w in (self.export_btn, self.export_fmt, self.anki_btn, self.tr_missing_btn):
            w.setEnabled(has_segs and not running)
        self.en_editor.setEnabled(has_seg and not running)
        self.tr_line_btn.setEnabled(has_seg and not running)
        self.names_btn.setEnabled(has_segs and not running)
        for w in (self.polish_btn, self.hosted_btn):
            w.setEnabled(has_segs and not running)
        self.video_btn.setEnabled(has_segs and not running and self.info is not None)
        self.harder_btn.setEnabled(has_seg and not running and self.info is not None)
        self.speakers_btn.setEnabled(has_segs and not running and self.info is not None)
        self.saveproj_btn.setEnabled(self.project is not None)
        cur_tr = (self.current.translations.get(self.target) or {}) if self.current else {}
        self.tr_approve_btn.setEnabled(has_seg and not running and bool(cur_tr.get("text")))
        self.tr_unload_btn.setEnabled(self.tr_session is not None and self.tr_session.endpoint is not None
                                      and not running)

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
        if self.tr_session:
            self.tr_session.close()
        self.player.shutdown()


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
        row = QHBoxLayout()
        b1 = QPushButton("Open media…")
        b1.setObjectName("primary")
        b1.clicked.connect(open_media)
        b2 = QPushButton("Open project…")
        b2.clicked.connect(open_project)
        b3 = QPushButton("Lyrics video…")
        b3.setToolTip("A Japanese song and a picture → a video with karaoke lyrics, romaji and English")
        b3.clicked.connect(self.lyrics_video.emit)
        row.addWidget(b1)
        row.addWidget(b2)
        row.addWidget(b3)
        row.addStretch(1)
        lay.addLayout(row)
        lay.addSpacing(10)
        box = QGroupBox("Make subtitles in one step")
        bl = QVBoxLayout(box)
        hint = QLabel("Pick one or more episodes. Kotowanko recognises the Japanese, translates it on your "
                      "computer and saves subtitle files next to each video (players load them automatically).")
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
        self.go_btn = QPushButton("🎬  Make subtitles…")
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
        brow.addWidget(self.go_btn)
        brow.addWidget(self.stop_btn)
        brow.addWidget(self.bar, 1)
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
                if m.format != "plamo":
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
        files, _ = QFileDialog.getOpenFileNames(self, "Choose episodes", start, MEDIA_FILTER)
        if files:
            self.settings.setValue("last_dir", str(Path(files[0]).parent))
            self.run([Path(f) for f in files], langs)

    def run(self, files: list[Path], langs: tuple[str, ...]) -> None:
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
        QTimer.singleShot(4000, lambda: self.puppy_state.emit("nap"))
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


class TranslateTextPage(QWidget):
    """Paste Japanese or open a TXT/SRT (any Japanese encoding), then translate it in the workspace."""

    open_project = Signal(object, bool)  # path, translate now

    def __init__(self, parent=None):
        super().__init__(parent)
        from ..text.encoding import LABELS
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 16, 16, 16)
        t = QLabel("Translate Text")
        t.setObjectName("title")
        lay.addWidget(t)
        note = QLabel("Paste Japanese text or open a TXT/SRT file. It becomes a project that you can review "
                      "line by line, with Japanese and English side by side. Translation runs on your local model only.")
        note.setWordWrap(True)
        note.setObjectName("muted")
        lay.addWidget(note)
        row = QHBoxLayout()
        self.open_btn = QPushButton("Open TXT / SRT…")
        self.open_btn.clicked.connect(self.choose_file)
        self.enc = QComboBox()
        self.enc.addItem("Auto-detect encoding", None)
        for k in ("utf-8", "utf-8-sig", "utf-16", "cp932", "shift_jis", "euc_jp", "iso2022_jp"):
            self.enc.addItem(LABELS.get(k, k), k)
        self.enc.currentIndexChanged.connect(self._reload_preview)
        self.file_label = QLabel("")
        self.file_label.setObjectName("muted")
        row.addWidget(self.open_btn)
        row.addWidget(self.enc)
        row.addWidget(self.file_label, 1)
        lay.addLayout(row)
        self.text = QPlainTextEdit()
        self.text.setPlaceholderText("ここに日本語を貼り付けてください… (paste Japanese here)")
        f = self.text.font()
        f.setPointSizeF(f.pointSizeF() * 1.3)
        self.text.setFont(f)
        lay.addWidget(self.text, 1)
        self.converted = QPlainTextEdit()
        self.converted.setReadOnly(True)
        self.converted.setFont(f)
        self.converted.setAccessibleName("Converted text")
        self.converted.hide()
        lay.addWidget(self.converted, 1)
        brow = QHBoxLayout()
        self.go = QPushButton("Import && translate")
        self.go.setObjectName("primary")
        self.go.clicked.connect(lambda: self.submit(True))
        self.only = QPushButton("Import only")
        self.only.clicked.connect(lambda: self.submit(False))
        self.romaji_btn = QPushButton("→ Romaji")
        self.romaji_btn.setToolTip("Write the Japanese above in romaji (Hepburn, from the offline dictionary's "
                                   "readings; names and rare words can be read wrong)")
        self.romaji_btn.clicked.connect(lambda: self.convert("romaji"))
        self.kana_btn = QPushButton("→ Hiragana")
        self.kana_btn.setToolTip("Write the Japanese above in hiragana (kanji replaced by their reading)")
        self.kana_btn.clicked.connect(lambda: self.convert("hiragana"))
        self.copy_btn = QPushButton("Copy")
        self.copy_btn.clicked.connect(lambda: QApplication.clipboard().setText(self.converted.toPlainText()))
        self.copy_btn.hide()
        for b in (self.romaji_btn, self.kana_btn, self.copy_btn):
            brow.addWidget(b)
        brow.addStretch(1)
        brow.addWidget(self.only)
        brow.addWidget(self.go)
        lay.addLayout(brow)
        self.path: Path | None = None

    def convert(self, script: str) -> None:
        """Romaji or hiragana of the text box, line by line, shown below it (nothing is imported)."""
        text = self.text.toPlainText()
        if not text.strip():
            return
        from ..services import romanize as rz
        try:
            out = rz.romanize_text(text, rz.options_from(None)) if script == "romaji" else rz.kana_text(text, script)
        except Exception as exc:  # the morphology dictionary is missing
            QMessageBox.warning(self, "Kotowanko", f"Cannot convert: {exc}\n\nInstall the dictionary from the "
                                                  "Models page (UniDic).")
            return
        self.converted.setPlainText(out)
        self.converted.show()
        self.copy_btn.show()

    def choose_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open Japanese text or subtitles", str(Path.home()),
                                              "Text and subtitles (*.txt *.srt);;All files (*)")
        if path:
            self.load_file(Path(path))

    def load_file(self, path: Path) -> None:
        self.path = path
        self._reload_preview()

    def _reload_preview(self) -> None:
        if not self.path:
            return
        from ..text.encoding import decode_bytes
        try:
            dec = decode_bytes(self.path.read_bytes(), self.enc.currentData())
        except (OSError, LookupError) as exc:
            QMessageBox.warning(self, "Kotowanko", str(exc))
            return
        self.text.setPlainText(dec.text)
        self.text.setReadOnly(True)
        alt = f" (also possible: {', '.join(dec.alternatives)})" if dec.alternatives else ""
        self.file_label.setText(f"{self.path.name} · {dec.label} [{dec.confidence}]{alt}")

    def submit(self, translate: bool) -> None:
        from ..services import importer
        try:
            if self.path:
                res = importer.import_file(self.path, None, self.enc.currentData())
            else:
                txt = self.text.toPlainText()
                if not txt.strip():
                    return
                first = txt.strip().splitlines()[0][:20].strip() or "pasted"
                safe = "".join(c for c in first if c not in '/\\:*?"<>|')
                res = importer.import_text(txt, None, title=safe or "pasted")
        except (OSError, ValueError, ProjectError) as exc:
            QMessageBox.warning(self, "Kotowanko", str(exc))
            return
        self.path = None
        self.text.setReadOnly(False)
        self.text.clear()
        self.file_label.setText("")
        self.open_project.emit(res.project, translate)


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
        packs_box = QGroupBox("Data packs (installed only when you click Install)")
        self.packs_layout = QVBoxLayout(packs_box)
        lay.addWidget(packs_box)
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

    def _fill_packs(self) -> None:
        from ..services import installers
        while self.packs_layout.count():
            item = self.packs_layout.takeAt(0)
            if item.widget():
                item.widget().hide()
                item.widget().deleteLater()
        for p in installers.packs():
            row = QWidget()
            h = QHBoxLayout(row)
            h.setContentsMargins(0, 0, 0, 0)
            ok = p.installed()
            label = QLabel(f"{'✓' if ok else '·'} <b>{p.title}</b> — {p.purpose} "
                           f"<span style='color:gray'>({p.download_mib:.0f} MiB, {p.license})</span>")
            label.setWordWrap(True)
            h.addWidget(label, 1)
            btn = QPushButton("Installed" if ok else "Install…")
            btn.setEnabled(not ok)
            btn.clicked.connect(lambda _=False, pid=p.id: self.install_pack(pid))
            h.addWidget(btn)
            self.packs_layout.addWidget(row)

    def install_pack(self, pack_id: str) -> None:
        from ..services import installers
        p = installers.get(pack_id)
        r = QMessageBox.question(self, "Install data pack", p.describe() + "\n\nDownload and install now?")
        if r != QMessageBox.Yes:
            return
        self.out.setPlainText(f"Installing {p.title}…")

        def work():
            try:
                p.install(lambda f, s: self._doctor_done.emit(f"Installing {p.title}: {s} {f * 100:.0f}%"), None)
                msg = f"✓ {p.title} installed."
            except Exception as exc:
                msg = f"✗ {p.title} failed: {type(exc).__name__}: {exc}"
            self._doctor_done.emit(msg + "\n")
        threading.Thread(target=work, daemon=True).start()

    def refresh(self) -> None:
        self._fill_packs()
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
        try:
            from ..translate.server import list_models
            from .. import paths as _p
            default = _p.load_config().get("translation", {}).get("default")
            for m in list_models():
                d = m.to_json()
                size = f"{d['size_bytes'] / 2**30:.2f} GiB" if d.get("size_bytes") else ""
                lines.append(f"{'★' if m.id == default else '·'} Translator {m.label or m.id} — {m.format}, {size} "
                             f"{m.gguf or m.url} ({m.license})")
        except Exception as exc:  # config problems are shown, not fatal
            lines.append(f"Translators: {exc}")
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
        if text.startswith(("✓", "✗")) and "install" in text:
            self._fill_packs()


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
        res = QGroupBox("Resources")
        rf = QFormLayout(res)
        self.idle = QDoubleSpinBox()
        self.idle.setRange(0, 48)
        self.idle.setSingleStep(0.5)
        self.idle.setDecimals(1)
        self.idle.setSuffix(" h")
        self.idle.setSpecialValueText("Never")
        self.idle.setValue((paths.idle_seconds() or 0) / 3600)
        self.idle.setToolTip("After this long without use, the translation model is unloaded (GPU memory "
                             "freed) and Kotowanko closes. Running jobs and playback count as use. "
                             "Edits are already saved. 0 = never.")
        rf.addRow("Unload model and close when unused for", self.idle)
        lay.addWidget(res)
        info = QGroupBox("Storage && privacy")
        il = QVBoxLayout(info)
        lbl = QLabel(f"Projects: {paths.projects_dir()}\nAudio cache: {paths.audio_cache_dir()}\n"
                     f"Config: {paths.config_path()}\n\nKotowanko sends nothing over the network, with one exception "
                     "you start yourself: Names… → Look up cast online sends the show title you confirm to AniList. "
                     "Recognition and translation run offline.")
        lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
        il.addWidget(lbl)
        lay.addWidget(info)
        lay.addStretch(1)
        for w in (self.theme,):
            w.currentIndexChanged.connect(self._save)
        self.scale.valueChanged.connect(self._save)
        self.puppy.toggled.connect(self._save)
        self.motion.toggled.connect(self._save)
        self.idle.editingFinished.connect(self._save_idle)

    def _save_idle(self) -> None:
        if (paths.idle_seconds() or 0) / 3600 == self.idle.value():
            return
        # write only our key into the user's file (not the merged defaults)
        import json
        path = paths.config_path()
        try:
            user = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        except (OSError, json.JSONDecodeError):
            return
        user["idle_hours"] = self.idle.value()
        paths.save_config(user)
        self.changed.emit()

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
                i = self.transcribe.preset_combo.findData("lyrics")
                if i >= 0:
                    self.transcribe.preset_combo.setCurrentIndex(i)
        LyricVideoDialog(self, edit, self.settings).exec()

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
        self.transcribe.open_project(Path(path))
        if translate:
            self.transcribe.start_translation(only_current=False)

    def _settings_changed(self) -> None:
        self.colors.update(theme.apply_theme(QApplication.instance(), self.settings.value("theme", "light"),
                                             float(self.settings.value("font_scale", 1.0))))
        self.puppy.setVisible(self.settings.value("puppy", True, type=bool))
        self.puppy.set_reduced_motion(self.settings.value("reduced_motion", False, type=bool))
        self.transcribe.table.viewport().update()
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
