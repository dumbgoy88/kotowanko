"""Make subtitles: what to make and how, asked after the episodes are chosen."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout, QLabel,
                               QPushButton, QVBoxLayout, QWidget)

from ..project.store import ProjectError
from ..services import glossary, pipeline
from ..services.review import HOSTED, available

LANGUAGES = (("en", "English"), ("ja", "Japanese"), ("romaji", "Romaji"))
MAX_SERIES = 4  # rows for the characters; the rest is asked about on Start like any new series


def add_translators(combo: QComboBox, chosen: str, normal: str, slower: str) -> list:
    """The local ways to translate: one translator, or several that vote. Each item's data is (model id, note).
    Returns all configured models."""
    from ..services.vote import MIN_VOTERS, voters
    from ..translate.server import list_models
    try:
        models = list_models()
    except Exception:  # a broken config must not keep the window from opening; the run reports it
        models = []
    combo.addItem("Normal", ("", normal))
    for m in models:
        if m.kind != "vote":
            continue
        ready = len(voters(m)[0])
        combo.addItem(m.label or m.id, (m.id, f"{ready} translators on this computer translate every line and the "
                                              f"version they agree on is kept. {slower}"))
        i = combo.count() - 1
        if ready < MIN_VOTERS:
            combo.setItemText(i, f"{m.label or m.id} (only {ready} of {len(m.voters)} translators ready)")
            combo.model().item(i).setEnabled(False)
        elif m.id == chosen:
            combo.setCurrentIndex(i)
    return models


class SubtitlesDialog(QDialog):
    """``options()`` is what the queue takes, ``chosen_files()`` the episodes without those left out.

    Languages, translator and polishing are remembered. Replacing files, doing episodes again and sending lines to a
    hosted service are asked every time.
    """

    def __init__(self, files: list[Path], settings: QSettings, parent=None):
        super().__init__(parent)
        self.files, self.settings = files, settings
        self.done_before = [f for f in files if self._recognised(f)]
        self.setWindowTitle("Make subtitles")
        self.setMinimumWidth(620)
        lay = QVBoxLayout(self)
        names = [f.name for f in files]
        head = QLabel(names[0] if len(names) == 1 else f"{len(names)} episodes: {names[0]} … {names[-1]}")
        head.setTextFormat(Qt.PlainText)
        head.setWordWrap(True)
        head.setToolTip("\n".join(names[:40]))
        lay.addWidget(head)
        self.form = QFormLayout()
        self.form.setVerticalSpacing(10)
        lay.addLayout(self.form)

        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        self.lang_boxes = {}
        for code, label in LANGUAGES:
            cb = QCheckBox(label)
            cb.setChecked(settings.value(f"oneclick_{code}", code == "en", type=bool))
            cb.toggled.connect(self._update)
            self.lang_boxes[code] = cb
            h.addWidget(cb)
        h.addStretch(1)
        self.form.addRow("Subtitles", row)

        self.translator = QComboBox()
        self.translator_note = self._note()
        self.form.addRow("English", self._with_note(self.translator, self.translator_note))
        self.polish = QComboBox()
        self.polish.setToolTip("After translating, a stronger model reads each episode and fixes mistranslations and "
                               "literal idioms (Polish… in the editor)")
        self.polish_note = self._note()
        self.consent = QCheckBox()
        self.consent.toggled.connect(self._update)
        self.form.addRow("Polish with", self._with_note(self.polish, self.polish_note, self.consent))
        self._fill_models()

        self.cast_rows: dict[str, QLabel] = {}
        for series in self._series()[:MAX_SERIES]:
            self._add_cast_row(series)

        self.again = QComboBox()
        self.again.addItem("Keep the lines, only do what is missing", "keep")
        self.again.addItem("Translate again", "translate")
        self.again.addItem("Listen and translate again", "listen")
        self.again.setToolTip("Lines you edited or approved are kept either way")
        self.again_touched = False
        self.again.activated.connect(self._again_chosen)
        self.form.addRow("Done before", self._with_note(self.again, self._note(
            self._count(len(self.done_before), "episode has", "episodes have") + " lines from an earlier run.")))
        self.form.setRowVisible(self.form.rowCount() - 1, bool(self.done_before))
        self.replace_cb = QCheckBox("Replace them")
        self.replace_cb.toggled.connect(self._update)
        self.replace_note = self._note()
        self.form.addRow("Existing files", self._with_note(self.replace_cb, self.replace_note))
        self.replace_row = self.form.rowCount() - 1

        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.start_btn = self.buttons.button(QDialogButtonBox.Ok)
        self.start_btn.setText("Start")
        self.start_btn.setObjectName("primary")
        self.buttons.accepted.connect(self._accept)
        self.buttons.rejected.connect(self.reject)
        lay.addSpacing(6)
        lay.addWidget(self.buttons)
        self.translator.currentIndexChanged.connect(self._translator_chosen)
        self.polish.currentIndexChanged.connect(self._polish_chosen)
        self._translator_chosen()

    # -- what is there ------------------------------------------------------------------
    @staticmethod
    def _recognised(media: Path) -> bool:
        try:
            return pipeline._has_recognition(pipeline._project_path(pipeline.SubtitleJob(media=media)))
        except (OSError, sqlite3.Error, ProjectError):  # the run itself reports it
            return False

    def _series(self) -> list[str]:
        out: dict[str, None] = {}
        for f in self.files:
            try:
                out[pipeline.series_of(pipeline.SubtitleJob(media=f))] = None
            except (OSError, sqlite3.Error, ProjectError):
                continue
        return [s for s in out if s and s != "untitled"]

    def _fill_models(self) -> None:
        models = add_translators(self.translator, self.settings.value("oneclick_translator", "", type=str),
                                 "One translator. Fast.", "Better, but several minutes more per episode.")
        self.polish.addItem("Nobody", "")
        found = available()
        if found.get("claude"):
            self.polish.addItem("Claude Opus (sends lines to Anthropic)", "claude|opus")
        if found.get("codex"):
            self.polish.addItem("Codex (sends lines to OpenAI)", "codex|")
        for m in models:
            if m.format != "plamo" and m.kind != "vote":
                self.polish.addItem(f"{m.label or m.id} (on this computer)", f"local:{m.id}|")
        self.polish.setCurrentIndex(max(0, self.polish.findData(self.settings.value("oneclick_polish", "", type=str))))

    # -- layout -------------------------------------------------------------------------
    @staticmethod
    def _count(n: int, one: str, many: str) -> str:
        return f"{n} {one if n == 1 else many}"

    @staticmethod
    def _note(text: str = "") -> QLabel:
        note = QLabel(text)
        note.setTextFormat(Qt.PlainText)
        note.setObjectName("muted")
        note.setWordWrap(True)
        return note

    @staticmethod
    def _with_note(*widgets: QWidget) -> QWidget:
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(3)
        for w in widgets:
            v.addWidget(w)
        return box

    def _add_cast_row(self, series: str) -> None:
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        label = QLabel()
        label.setTextFormat(Qt.PlainText)
        label.setWordWrap(True)
        button = QPushButton("Look up…")
        button.setToolTip("Knowing the names helps Kotowanko hear and spell them right. Only the title you confirm is "
                          "sent, to AniList (anime only).")
        button.clicked.connect(lambda _=False, s=series: self._look_up(s))
        h.addWidget(label, 1)
        h.addWidget(button)
        self.cast_rows[series] = label
        self._show_cast(series)
        self.form.addRow("" if len(self.cast_rows) > 1 else "Characters", row)

    def _show_cast(self, series: str) -> None:
        g = glossary.load(series)
        n = sum(e.origin == "online" and e.enabled for e in g.entries)
        self.cast_rows[series].setText(f"{series}: " + (self._count(n, "name", "names") + " looked up" if g.online
                                                        else "not looked up"))

    def _look_up(self, series: str) -> None:
        from .cast_dialog import CastDialog
        CastDialog(series, self).exec()
        self._show_cast(series)

    def _fit(self) -> None:
        """As tall as the notes shown need; Qt does not grow a window for text that wraps."""
        lay = self.layout()
        lay.activate()
        width = max(self.width(), self.minimumWidth())
        self.resize(width, lay.totalHeightForWidth(width))

    def showEvent(self, ev) -> None:
        super().showEvent(ev)
        self._fit()  # the real font and style are known now

    # -- choices ------------------------------------------------------------------------
    def _translator_chosen(self, *_args) -> None:
        self.translator_note.setText(self.translator.currentData()[1])
        if not self.again_touched:  # otherwise a better translator would change nothing in an episode done before
            self.again.setCurrentIndex(self.again.findData("translate" if self.translator.currentData()[0] else "keep"))
        self._update()

    def _polish_chosen(self, *_args) -> None:
        self.consent.setChecked(False)
        self._update()

    def _again_chosen(self, *_args) -> None:
        self.again_touched = True

    def _hosted(self) -> str:
        name = (self.polish.currentData() or "").split("|")[0]
        return name if name in HOSTED and self.lang_boxes["en"].isChecked() else ""

    def _existing(self) -> dict[Path, list[Path]]:
        langs = self.options()["languages"]
        out = {f: [d for d in (pipeline.subtitle_path(f, lang) for lang in langs) if d.exists()] for f in self.files}
        return {f: found for f, found in out.items() if found}

    def _update(self, *_args) -> None:
        english = self.lang_boxes["en"].isChecked()
        self.translator.setEnabled(english)
        self.polish.setEnabled(english)
        hosted = self._hosted()
        if hosted:
            self.polish_note.setText(f"⚠ This sends every episode's Japanese lines, their English, the series names and "
                                     f"the show description to {HOSTED[hosted]}, under your own login and quota.")
            self.consent.setText(f"Send the lines to {HOSTED[hosted].split(' (')[0]}")
        self.polish_note.setVisible(bool(hosted))
        self.consent.setVisible(bool(hosted))
        existing = self._existing()
        self.form.setRowVisible(self.replace_row, bool(existing))
        self.replace_note.setText(self._count(len(existing), "episode already has", "episodes already have")
                                  + " these subtitle files"
                                  + ("." if self.replace_cb.isChecked() else " and will be left out."))
        self.start_btn.setEnabled(bool(self.options()["languages"] and self.chosen_files()
                                       and (not hosted or self.consent.isChecked())))
        QTimer.singleShot(0, self, self._fit)  # once the notes just shown or hidden count

    def chosen_files(self) -> list[Path]:
        if self.replace_cb.isChecked():
            return list(self.files)
        existing = self._existing()
        return [f for f in self.files if f not in existing]

    def options(self) -> dict:
        langs = tuple(code for code, cb in self.lang_boxes.items() if cb.isChecked())
        again = self.again.currentData() if self.done_before else "keep"
        opts = {"languages": langs, "overwrite": self.replace_cb.isChecked(),
                "recognise": "always" if again == "listen" else "if-needed"}
        if "en" in langs:
            reviewer, _, review_model = (self.polish.currentData() or "").partition("|")
            opts.update(model=self.translator.currentData()[0] or None, retranslate=again != "keep",
                        review=reviewer, review_model=review_model or None)
        return opts

    def _accept(self) -> None:
        for code, cb in self.lang_boxes.items():
            self.settings.setValue(f"oneclick_{code}", cb.isChecked())
        self.settings.setValue("oneclick_translator", self.translator.currentData()[0])
        self.settings.setValue("oneclick_polish", self.polish.currentData() or "")
        self.accept()
