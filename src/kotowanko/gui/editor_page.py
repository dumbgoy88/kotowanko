"""The Transcribe & Edit workspace: media, recognition, the line list, player, translation and export.

Recognition, translation and file actions are mixins in editor_recognition.py, editor_translation.py
and editor_files.py."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

from PySide6.QtCore import QSettings, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QActionGroup
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDoubleSpinBox, QHBoxLayout, QHeaderView, QLabel,
                               QLineEdit, QMenu, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
                               QScrollArea, QSizePolicy, QSplitter, QTableView, QVBoxLayout, QWidget)

from ..asr import presets
from ..media.probe import MediaInfo
from ..project.store import Project, ProjectError, Segment
from ..services import translate as trsvc
from ..timebase import fmt_clock
from .editor_files import FilesMixin
from .editor_recognition import RecognitionMixin
from .editor_translation import TranslationMixin
from .jobs import TranscribeJob, TranslateJob
from .player import Player
from .segments_model import SegmentsModel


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


class TranscribePage(RecognitionMixin, TranslationMixin, FilesMixin, QWidget):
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
        self._opened = 0  # counts openings: delayed work for an earlier project is dropped
        self._nap = QTimer(self, singleShot=True)
        self._nap.timeout.connect(self._nap_now)

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)

        # -- top bar: what is open, and the four things to do with it -----------------------------
        self.file_btn, self.open_act, self.openp_act, self.saveproj_act = self._menu_button("File", (
            ("Open media…\tCtrl+O", self.choose_media, ""),
            ("Open project…", self.choose_project, ""),
            None,
            ("Save project\tCtrl+S", self.save_project, "Edits are saved as you go; this writes them to disk now")))
        self.media_label = QLabel("Drop a video or audio file here, or open one.")
        self.media_label.setObjectName("muted")
        self.media_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.media_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)  # a long name never widens the window
        self.setup_btn = QPushButton("Recognise")
        self.setup_btn.setCheckable(True)
        self.setup_btn.setToolTip("Audio track, time range, preset and hints for hearing the Japanese")
        (self.translate_btn, self.tr_missing_act, self.best_act, self.polish_act, self.hosted_act, self.names_act,
         self.tr_unload_act) = self._menu_button("Translate", (
            ("Translate missing lines", lambda: self.start_translation(only_current=False),
             "Lines without a current translation (local model; approved and manual lines are never touched)"),
            ("Best quality…", self.translate_best,
             "Slow: several translators on this computer translate the lines one after the other, and the version "
             "they agree on is kept. Ctrl+Z undoes."),
            ("Polish…", self.polish_translation,
             "Second pass: a stronger model reads whole scenes and fixes mistranslations, literal idioms and wrong "
             "subjects. Claude/Codex send lines to their service; a local model keeps everything here."),
            ("Translate with Claude/Codex…", self.translate_hosted,
             "Use your installed Claude or Codex CLI: the whole episode, or the lines selected in the list "
             "(Shift/Ctrl+click). Sends those lines to Anthropic or OpenAI; asks first."),
            None,
            ("Names…", self.edit_names, "Character and other names in this series; the translator keeps their "
                                        "spelling consistent"),
            ("Unload translator", self.unload_translator, "Free the GPU memory used by the translation model")))
        self.best_act.setVisible(False)
        self.translate_btn.menu().aboutToShow.connect(
            lambda: self.best_act.setVisible(self.vote_model() is not None))
        self.exportbar_btn = QPushButton("Export")
        self.exportbar_btn.setCheckable(True)
        self.exportbar_btn.setToolTip("Subtitle files, a video with subtitles, a karaoke video, Anki vocabulary")
        (self.more_btn, self.review_act, self.recheck_act, self.speakers_act, self.why_act) = self._menu_button(
            "More", (
                ("Next line to review\tN", lambda: self.jump_review(1), ""),
                ("Recheck all…", self.recheck_all,
                 "Slow (about a quarter of an hour an episode): hear the slower half of the lines with anime-whisper "
                 "and Whisper large-v3 too and keep the version the recognisers agree on. Changed lines are flagged; "
                 "Ctrl+Z undoes. Needs the anime-whisper pack."),
                ("Label speakers", self.label_speakers,
                 "Label every line by speaker (who speaks when). Heuristic; Ctrl+Z undoes."),
                ("Why no line here?", self.explain_position,
                 "Explain the playback position: what recognition heard here, whether its voice detector found "
                 "speech, and what second listen decided")))
        self.script = "ja"
        script_menu = self.more_btn.menu().addMenu("List shows")
        self.script_group = QActionGroup(self)
        for label, code in (("Japanese", "ja"), ("Romaji", "romaji"), ("Hiragana", "hiragana")):
            a = script_menu.addAction(label)
            a.setCheckable(True)
            a.setChecked(code == "ja")
            a.triggered.connect(lambda _=False, c=code: self.set_script(c))
            self.script_group.addAction(a)
        bar = QHBoxLayout()
        bar.addWidget(self.file_btn)
        bar.addWidget(self.media_label, 1)
        for b in (self.setup_btn, self.translate_btn, self.exportbar_btn, self.more_btn):
            bar.addWidget(b)
        root.addLayout(bar)

        # -- recognition setup (opens by itself for media without lines) ---------------------------
        self.stream_combo = QComboBox()
        self.stream_combo.setToolTip("Audio track to recognise")
        self.stream_combo.currentIndexChanged.connect(self._stream_changed)
        self.stream_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.stream_combo.setMinimumContentsLength(16)
        self.start_edit = QLineEdit("0:00")
        self.end_edit = QLineEdit()
        self.end_edit.setPlaceholderText("end")
        for e in (self.start_edit, self.end_edit):
            e.setMaximumWidth(110)
            e.setToolTip("Time like 1:30, 0:01:30.250 or 90")
        marks = []
        for mark, e, what in (("[", self.start_edit, "start"), ("]", self.end_edit, "end")):
            m = QPushButton(mark)
            m.setObjectName("small")
            m.setToolTip(f"Set the range {what} to the playback position")
            m.clicked.connect(lambda _=False, box=e: box.setText(fmt_clock(self.player.position())))
            marks.append(m)
        self.preset_combo = QComboBox()
        for p in presets.PRESETS.values():
            if p.available:  # unfinished presets are hidden
                self.preset_combo.addItem(p.label, p.id)
                self.preset_combo.setItemData(self.preset_combo.count() - 1, p.description, Qt.ToolTipRole)
        self.preset_combo.setCurrentIndex(self.preset_combo.findData(presets.default_preset()))
        self.prompt_edit = QLineEdit()
        self.prompt_edit.setPlaceholderText("Hints: names, terms (optional)")
        self.prompt_edit.setToolTip("Names and terms, separated by commas. Haas and ReazonSpeech favour them where they "
                                    "sound alike, together with the series' names (Names…); Whisper presets read "
                                    "them as a prompt. Review lines that match hints closely.")
        self.run_btn = QPushButton("Start")
        self.run_btn.setObjectName("primary")
        self.run_btn.clicked.connect(lambda: self.start_transcription())
        self.setup_bar = self._panel(self.setup_btn, (
            QLabel("Track"), (self.stream_combo, 2), QLabel("Range"), self.start_edit, marks[0], QLabel("–"),
            self.end_edit, marks[1], QLabel("Preset"), self.preset_combo, (self.prompt_edit, 2), self.run_btn))
        root.addWidget(self.setup_bar)

        # -- export ----------------------------------------------------------------------------------
        self.export_lang = QComboBox()
        for label, code in (("Japanese", "ja"), ("English", "en"), ("Romaji", "romaji"), ("Hiragana", "hiragana"),
                            ("Katakana", "katakana"), ("English + Japanese (ASS)", "en+ja"),
                            ("English + Japanese + romaji (ASS)", "en+ja+romaji"),
                            ("Furigana (kanji with readings)", "furigana"), ("Karaoke (ASS)", "karaoke"),
                            ("Karaoke + romaji (ASS)", "karaoke+romaji")):
            self.export_lang.addItem(label, code)
        self.export_lang.setToolTip("Language to export")
        self.export_fmt = QComboBox()
        for label, fmt in (("SRT", "srt"), ("ASS (styled)", "ass"), ("WebVTT", "vtt"), ("LRC (lyrics)", "lrc"),
                           ("Text", "txt")):
            self.export_fmt.addItem(label, fmt)
        self.export_fmt.setToolTip("Subtitle format. Two languages in one file (bilingual) need ASS.")
        self.export_btn = QPushButton("Save subtitles…")
        self.export_btn.setObjectName("primary")
        self.export_btn.clicked.connect(lambda: self.export(self.export_fmt.currentData()))
        self.preview_btn = QPushButton("Preview")
        self.preview_btn.setCheckable(True)
        self.preview_btn.setToolTip("Show the selected export language in the player as styled ASS (libass), "
                                    "exactly as it will look")
        self.preview_btn.toggled.connect(self._preview_toggled)
        self.export_lang.currentIndexChanged.connect(lambda _i: self.preview_btn.isChecked() and
                                                     self._preview_toggled(True))
        self.video_btn = QPushButton("Video…")
        self.video_btn.setToolTip("Add subtitle tracks to a copy of the video, or burn them into the picture")
        self.video_btn.clicked.connect(self.make_video)
        self.karaoke_btn = QPushButton("Karaoke video…")
        self.karaoke_btn.setToolTip("For a song: a picture or a video with these lines lighting up as they are sung, with "
                                    "or without the singer")
        self.karaoke_btn.clicked.connect(self.make_karaoke_video)
        self.anki_btn = QPushButton("Anki…")
        self.anki_btn.setToolTip("Export this project's vocabulary (word, reading, meaning, example line) as an "
                                 "Anki-importable TSV (needs the offline dictionary)")
        self.anki_btn.clicked.connect(self.export_anki)
        self.export_bar = self._panel(self.exportbar_btn, (
            QLabel("Subtitles"), self.export_lang, self.export_fmt, self.preview_btn, self.export_btn, None,
            QLabel("Or make"), self.video_btn, self.karaoke_btn, self.anki_btn))
        root.addWidget(self.export_bar)

        # -- progress (only while something runs) ----------------------------------------------------
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.stage_label = QLabel("")
        self.stage_label.setObjectName("muted")
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.cancel_transcription)
        self.job_bar = QWidget()
        prog = QHBoxLayout(self.job_bar)
        prog.setContentsMargins(0, 0, 0, 0)
        prog.addWidget(self.progress, 1)
        prog.addWidget(self.stage_label)
        prog.addWidget(self.cancel_btn)
        self.job_bar.hide()
        root.addWidget(self.job_bar)

        # -- left: the video, and the words of the current line under it ----------------------------
        split = QSplitter(Qt.Horizontal)
        left = QSplitter(Qt.Vertical)
        self.video_pane = QWidget()
        lv = QVBoxLayout(self.video_pane)
        lv.setContentsMargins(0, 0, 0, 0)
        self.player = Player(self, video=True)
        self.player.position_changed.connect(self._on_position)
        lv.addWidget(self.player, 1)
        transport = QHBoxLayout()
        self.play_btn = QPushButton("▶ / ❚❚")
        self.play_btn.setToolTip("Play/pause (Space in the list)")
        self.play_btn.clicked.connect(self.player.toggle)
        self.pos_label = QLabel("0:00:00.000")
        self.pos_label.setObjectName("muted")
        self.speed = QDoubleSpinBox()
        self.speed.setRange(0.25, 2.0)
        self.speed.setSingleStep(0.05)
        self.speed.setValue(1.0)
        self.speed.setSuffix("×")
        self.speed.setToolTip("Playback speed (pitch preserved)")
        self.speed.valueChanged.connect(self.player.set_speed)
        self.apply_padding()
        transport.addWidget(self.play_btn)
        transport.addWidget(self.pos_label)
        transport.addStretch(1)
        transport.addWidget(self.speed)
        lv.addLayout(transport)
        left.addWidget(self.video_pane)
        from .words_panel import WordsPanel
        self.words = WordsPanel()
        left.addWidget(self.words)
        left.setStretchFactor(0, 3)
        left.setStretchFactor(1, 2)
        left.setSizes([420, 260])
        split.addWidget(left)

        # -- right: the line list, and the line being edited ----------------------------------------
        right = QSplitter(Qt.Vertical)
        self.model = SegmentsModel(colors)
        self.table = SegmentTable()
        self.table.setModel(self.model)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        # Shift/Ctrl+click selects several lines (to send only those to Claude/Codex); the current row is edited
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setAlternatingRowColors(False)
        self.table.setShowGrid(False)
        self.table.verticalHeader().hide()
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(3, QHeaderView.Stretch)
        hh.setSectionResizeMode(4, QHeaderView.Stretch)
        hh.setHighlightSections(False)
        self.table.hideColumn(2)  # the end time: in the tooltip, above the editor and on the timeline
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
        self.replay_btn = QPushButton("Replay")
        self.replay_btn.clicked.connect(lambda: self.play_row(self.table.currentIndex().row()))
        self.loop_btn = QPushButton("Loop")
        self.loop_btn.setCheckable(True)
        self.loop_btn.toggled.connect(self._loop_toggled)
        self.approve_btn = QPushButton("Approve")
        self.approve_btn.setToolTip("A in the list: approve and advance")
        self.approve_btn.clicked.connect(lambda: self.set_state("approved", advance=True))
        (self.line_btn, self.save_act, self.save_next_act, self.tr_line_act, self.tr_approve_act, self.harder_act, self.split_act,
         self.merge_act, self.revert_act) = self._menu_button("Line", (
            ("Save this line", lambda: self.commit_edit(advance=False), ""),
            ("Save and go to the next\tCtrl+Enter", lambda: self.commit_edit(advance=True), ""),
            None,
            ("Translate again\tT", lambda: self.start_translation(only_current=True), ""),
            ("Approve the English", self.approve_translation, "Machine runs never overwrite approved English"),
            None,
            ("Try harder\tH", self.try_harder,
             "Recognise this line again from cleaned-up audio with each recogniser; the different hearings become "
             "alternatives (1–9). Nothing is replaced."),
            ("Split at the playhead\tS", self.split_current, ""),
            ("Merge with the next\tM", self.merge_current, ""),
            ("Restore the first hearing", self.restore_raw, "Put the original recognition text back in the editor")))
        head = QHBoxLayout()
        head.addWidget(self.seg_label, 1)
        for b in (self.replay_btn, self.loop_btn, self.approve_btn, self.line_btn):
            head.addWidget(b)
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
        self.en_label = QLabel("English")
        self.en_label.setObjectName("muted")
        self.en_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.en_editor = QPlainTextEdit()
        self.en_editor.setPlaceholderText("English translation (optional). Typing here makes it a manual "
                                          "translation that machine runs never overwrite. Ctrl+Enter saves.")
        self.en_editor.setAccessibleName("English translation")
        self.en_editor.setMaximumHeight(80)
        self.en_editor.installEventFilter(self)
        # everything there is to know about the line, last: its length never moves the two editors
        self.raw_label = QLabel("")
        self.flags_label = QLabel("")
        notes = QWidget()
        nv = QVBoxLayout(notes)
        nv.setContentsMargins(0, 0, 0, 0)
        for w in (self.flags_label, self.raw_label):
            w.setWordWrap(True)
            w.setObjectName("muted")
            w.setTextInteractionFlags(Qt.TextSelectableByMouse)
            nv.addWidget(w)
        nv.addStretch(1)
        self.notes = QScrollArea()
        self.notes.setWidget(notes)
        self.notes.setWidgetResizable(True)
        self.notes.setFrameShape(QScrollArea.NoFrame)
        self.notes.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.notes.setMinimumHeight(3 * self.fontMetrics().lineSpacing())
        self.romaji_label.setMinimumHeight(self.fontMetrics().lineSpacing())
        ev.addLayout(head)
        for w in (self.editor, self.romaji_label, self.en_label, self.en_editor):
            ev.addWidget(w)
        ev.addWidget(self.notes, 1)
        right.addWidget(editor)
        right.setStretchFactor(0, 3)
        right.setStretchFactor(1, 1)
        right.setSizes([420, 300])
        right.setCollapsible(0, False)
        split.addWidget(right)
        split.setStretchFactor(0, 2)
        split.setStretchFactor(1, 3)
        split.setSizes([480, 760])
        root.addWidget(split, 1)

        # -- timeline, the full width ---------------------------------------------------------------
        from .timeline import Timeline
        self.timeline = Timeline(colors)
        self.timeline.seek.connect(lambda t: self.player.seek(t) if self.info else self.timeline.set_playhead(t))
        self.timeline.select.connect(self._timeline_select)
        self.timeline.retime.connect(self._timeline_retime)
        self.timeline.lock.connect(self._timeline_lock)
        self.timeline.split.connect(self.split_current)
        self.timeline.merge.connect(self.merge_current)
        self.player.position_changed.connect(self.timeline.set_playhead)
        root.addWidget(self.timeline)
        self.timeline.hide()
        self._update_enabled()

    # -- timers ---------------------------------------------------------------------
    def _nap_later(self, ms: int = 4000) -> None:
        self._nap.start(ms)

    def _nap_now(self) -> None:
        if not self.running:
            self.puppy_state.emit("nap")

    def _later(self, ms: int, fn) -> None:
        """Run ``fn`` shortly, unless another project was opened or the page closed in between."""
        opened = self._opened
        QTimer.singleShot(ms, self, lambda: fn() if opened == self._opened else None)

    # -- building blocks -----------------------------------------------------------
    def _menu_button(self, text: str, entries) -> tuple:
        """A button with a menu: (button, action, action…). Entries are (label, slot, tooltip); None is a line."""
        b = QPushButton(text)
        menu = QMenu(b)
        menu.setToolTipsVisible(True)
        acts = []
        for e in entries:
            if e is None:
                menu.addSeparator()
                continue
            label, slot, tip = e
            a = menu.addAction(label)
            a.setToolTip(tip)
            a.triggered.connect(lambda _=False, fn=slot: fn())
            acts.append(a)
        b.setMenu(menu)
        return b, *acts

    def _panel(self, button: QPushButton, items) -> QWidget:
        """A strip of controls that ``button`` shows and hides; opening one closes the other."""
        panel = QWidget()
        row = QHBoxLayout(panel)
        row.setContentsMargins(0, 0, 0, 0)
        for it in items:
            if it is None:
                row.addStretch(1)
            elif isinstance(it, tuple):
                row.addWidget(*it)
            else:
                row.addWidget(it)
        panel.hide()

        def toggled(on: bool) -> None:
            panel.setVisible(on)
            if on:
                for other in (self.setup_btn, self.exportbar_btn):
                    if other is not button:
                        other.setChecked(False)
        button.toggled.connect(toggled)
        return panel

    # -- drag and drop -----------------------------------------------------------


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


    def reload_segments(self, keep_id: str | None = None) -> None:
        segs = self.project.segments(self.source_id) if self.project else []
        was = self.table.currentIndex().row()
        self.model.set_segments(segs)
        from .timeline import Block
        self.timeline.set_blocks([Block(s.id, float(s.start), float(s.end), s.text_ja, tuple(s.locks),
                                        s.review_state) for s in segs if not s.formatting.get("untimed")])
        self.timeline.setVisible(self.info is not None or bool(self.timeline.blocks))  # plain text has no times
        self.current = None
        row = self.model.row_of(keep_id) if keep_id else -1
        if row < 0:  # the line is gone (undone split, merge): stay near it
            row = min(max(was, 0) if keep_id else 0, len(segs) - 1)
        if row >= 0:
            self.table.selectRow(row)
        else:
            self._load_editor(None)
        self._update_enabled()

    # -- recognition -----------------------------------------------------------------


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
            if self.editor.toPlainText() != seg.text_ja:  # unchanged text keeps its cursor
                self.editor.setPlainText(seg.text_ja)
            who = f" · {seg.speaker}" if seg.speaker else ""
            self.seg_label.setText(f"{fmt_clock(seg.start)} → {fmt_clock(seg.end)}  "
                                   f"({float(seg.duration):.2f} s) · {seg.review_state}{who}")
            raw = self.project.raw_segment(seg.raw_segment_id) if (self.project and seg.raw_segment_id) else None
            if raw is not None:
                run = self.project.db.execute("SELECT model, engine FROM runs WHERE id=?",
                                              (raw["run_id"],)).fetchone()
                shown = {seg.text_ja.strip()} | {c["text"].strip() for c in self._candidates(seg)[:9]}
                self.raw_label.setText("" if raw["text"].strip() in shown
                                       else f"First heard as: {raw['text']}  ({run['model']})")
            else:
                self.raw_label.setText("")
            lines = [("heuristic · " if f.get("heuristic") else "") + f.get("detail", f["code"]) for f in seg.flags]
            tr = seg.translations.get(self.target) or {}
            lines = [f"⚑ {pr}" for pr in tr.get("problems") or []] + lines
            cands = self._candidates(seg)[:9]
            if cands:
                lines.append("Other hearings (press the number in the list to use one):")
            lines += [f"{k + 1}  {c['text']}   ({c.get('engine', '?')})" for k, c in enumerate(cands)]
            self.flags_label.setText("\n".join(lines))
        self.romaji_label.setText(self._romaji_for(seg))
        tr = (seg.translations.get(self.target) if seg else None) or {}
        en = tr.get("text", "") if isinstance(tr, dict) else ""
        if self.en_editor.toPlainText() != en:
            self.en_editor.setPlainText(en)
        if seg is None or not tr:
            self.en_label.setText("English · not translated yet")
            self.en_label.setToolTip("")
        else:
            bits = [f"English · {tr.get('state', '?')}"]
            if tr.get("stale"):
                bits.append("⟳ stale: Japanese changed since")
            if tr.get("problems"):
                bits.append("⚑ check")
            self.en_label.setToolTip(tr.get("model") or "")
            rev = tr.get("review") or {}
            if rev.get("draft") and rev.get("text") == tr.get("text") or (rev.get("draft") and tr.get("unit_text")):
                self.flags_label.setText("\n".join(x for x in (
                    self.flags_label.text(), f"Polished by {rev.get('by')}: {rev.get('reason', '')}",
                    f"First draft: {rev['draft']}") if x))
            self.en_label.setText(" · ".join(bits))
        for w in (self.raw_label, self.flags_label):
            w.setVisible(bool(w.text()))
        self.editor.blockSignals(False)
        self.en_editor.blockSignals(False)
        self._update_enabled()

    def commit_edit(self, advance: bool) -> None:
        seg = self.current
        if seg is None or self.project is None:
            return
        text = self.editor.toPlainText().strip()
        en = self.en_editor.toPlainText().strip()
        before = seg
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
        if en and en != (tr.get("text") or "").strip():
            try:
                seg = trsvc.set_manual_translation(self.project, seg.id, self.target, en)
            except ProjectError as exc:
                self._error(str(exc))
                return
            self.current = seg
            self.model.replace(seg)
            self.status.emit("Saved manual English translation.")
        if seg is not before:
            self._load_editor(seg)  # flags, alternatives, reading and the stale mark follow the text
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
        if seg and self.info:
            self.player.pause()
            self.player.seek(seg.start)

    def play_row(self, row: int) -> None:
        seg = self._seg_at(row)
        if seg and self.info:
            self.player.play_range(seg.start, seg.end, loop=self.loop_btn.isChecked())

    def _loop_toggled(self, on: bool) -> None:
        if on:
            self.play_row(self.table.currentIndex().row())
        else:
            self.player.stop_loop()

    def explain_position(self) -> None:
        if not self.project_path or self.running or not self.info:
            return
        from ..services.diagnose import diagnose
        from .jobs import FunctionJob
        at, path = float(self.player.position()), self.project_path
        self._run_job(FunctionJob(lambda progress, cancel: diagnose(path, at, 3.0), self._show_diagnosis), "listen")

    def _show_diagnosis(self, d) -> str:
        from PySide6.QtWidgets import QMessageBox
        heard = "\n".join(f"  {x['start']:.1f}–{x['end']:.1f}  {x['text']}" for x in d.heard) or "  (nothing)"
        steps = "\n".join(f"  {e['kind']} {e['a']:.1f}–{e['b']:.1f}: {e['outcome']}" for e in d.second_listen) or "  (none)"
        QMessageBox.information(self, "Why no line here?",
                                f"{fmt_clock(d.at)}: {d.verdict}\n\nFirst recognition heard near here:\n{heard}\n\n"
                                f"Second listen near here:\n{steps}\n\n(Heuristic evidence; `kotowanko diagnose` "
                                "shows the same.)")
        return d.verdict

    def apply_padding(self) -> None:
        """Seconds played before and after a replayed line (Settings)."""
        self.player.preroll = self.player.postroll = float(self.settings.value("preroll", 0.2))

    def on_key_action(self, action: str) -> None:
        if action in ("play", "loop", "frame_back", "frame_fwd") and not self.info:
            return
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
        if not self.info:
            t = self.timeline.playhead
        else:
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
                if not self.running:
                    self.puppy_state.emit("tilt")
                    self._nap_later(2500)
                left = sum(1 for s in segs if self._needs_review(s))
                self.status.emit(f"{left} line(s) still need a look (N next, P previous, A approve, 1–9 use an "
                                 "alternative, H try harder).")
                return
        self.status.emit("Nothing left to review.")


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


    # -- translation ---------------------------------------------------------------


    # -- export --------------------------------------------------------------------


    # -- helpers -------------------------------------------------------------------
    def _update_enabled(self, running: bool | None = None) -> None:
        running = self.running if running is None else running
        has_media = self.info is not None
        has_seg = self.current is not None and self.project is not None
        has_segs = bool(self.model.segs) and self.project is not None
        idle = not running
        cur_tr = (self.current.translations.get(self.target) or {}) if self.current else {}
        loaded = self.tr_session is not None and self.tr_session.endpoint is not None
        for on, widgets in (
            (idle, (self.stream_combo, self.start_edit, self.end_edit, self.preset_combo, self.prompt_edit,
                    self.open_act, self.openp_act)),
            (idle and has_media, (self.setup_btn, self.run_btn)),
            (idle and (has_segs or loaded), (self.translate_btn,)),
            (idle and has_segs, (self.tr_missing_act, self.best_act, self.polish_act, self.hosted_act, self.names_act,
                                 self.export_btn, self.export_fmt, self.anki_btn, self.review_act)),
            (has_segs and has_media and self.player.ok, (self.preview_btn,)),
            (idle and has_segs and has_media, (self.video_btn, self.karaoke_btn, self.speakers_act,
                                               self.recheck_act)),
            (idle and self.project is not None and has_media, (self.why_act,)),
            (idle and has_seg, (self.editor, self.en_editor, self.approve_btn, self.line_btn)),
            (idle and has_seg and has_media, (self.harder_act,)),
            (idle and bool(cur_tr.get("text")), (self.tr_approve_act,)),
            (idle and loaded, (self.tr_unload_act,)),
            (has_segs, (self.exportbar_btn,)),
            (idle and has_seg and self.model.row_of(self.current.id) + 1 < len(self.model.segs), (self.merge_act,)),
            (idle and has_seg and bool(self.current.raw_segment_id), (self.revert_act,)),
            (has_seg and has_media and self.player.ok, (self.replay_btn, self.loop_btn)),
            (self.project is not None, (self.saveproj_act,)),
        ):
            for w in widgets:
                w.setEnabled(on)
        if idle and not has_segs:
            self.exportbar_btn.setChecked(False)

    def _error(self, msg: str) -> None:
        self.status.emit("Error: " + msg.splitlines()[0][:200])
        QMessageBox.warning(self, "Kotowanko", msg)

    def shutdown(self) -> None:
        self._opened += 1
        self._nap.stop()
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
