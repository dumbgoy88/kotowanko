"""The Transcribe & Edit workspace: media, recognition, the line list, player, translation and export.

Recognition, translation and file actions are mixins in editor_recognition.py, editor_translation.py
and editor_files.py."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

from PySide6.QtCore import QSettings, Qt, QThread, Signal
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDoubleSpinBox, QHBoxLayout, QHeaderView, QLabel,
                               QLineEdit, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QSplitter,
                               QTableView, QVBoxLayout, QWidget)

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
        self.prompt_edit.setToolTip("Names and terms, separated by commas. ReazonSpeech favours them as hotwords "
                                    "(a line that would change beyond the names keeps its first hearing); Whisper "
                                    "presets read them as a prompt. Review lines that match hints closely.")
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
        self.why_btn = QPushButton("Why no line here?")
        self.why_btn.setToolTip("Explain the playback position: what recognition heard here, whether its voice "
                                "detector found speech, and what second listen decided")
        self.why_btn.clicked.connect(self.explain_position)
        transport.addWidget(self.play_btn)
        transport.addWidget(self.pos_label)
        transport.addWidget(self.why_btn)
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
        self.recheck_btn = QPushButton("Recheck all…")
        self.recheck_btn.setToolTip("Slow (about a quarter of an hour an episode): hear the slower half of the lines "
                                    "with anime-whisper and Whisper large-v3 too and keep the version the recognisers agree on. Changed "
                                    "lines are flagged; Ctrl+Z undoes. Needs the anime-whisper pack.")
        self.recheck_btn.clicked.connect(self.recheck_all)
        for b in (self.saveproj_btn, self.save_btn, self.replay_btn, self.loop_btn, self.approve_btn, self.revert_btn,
                  self.harder_btn, self.speakers_btn, self.recheck_btn):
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

    def explain_position(self) -> None:
        if not self.project_path or self.running:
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
        self.recheck_btn.setEnabled(has_segs and not running and self.info is not None)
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
