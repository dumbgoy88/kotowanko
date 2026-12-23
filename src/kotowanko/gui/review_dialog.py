"""Send lines to Claude or Codex through their installed CLIs (or a local model, for polishing).

Two jobs share this dialog:

- ``polish``: a stronger model reviews the current English and fixes what is wrong (services/review.py);
- ``translate``: Claude or Codex translates the Japanese itself (services/translate.py with model ``claude``…).

Either can cover the whole episode or only the lines selected in the list.
"""

from __future__ import annotations

from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel, QVBoxLayout)

from .. import paths
from ..translate.hosted import HOSTED, available

# Measured on two episodes (BENCHMARKS.md): Opus fixed about 3× as many lines as Sonnet, +4 vs +1.3 chrF.
MODELS = {"claude": [("Opus (best)", "opus"), ("Sonnet (faster)", "sonnet"), ("CLI default", "")],
          "codex": [("CLI default", "")]}
LABELS = {"claude": "Claude (Claude Code CLI)", "codex": "Codex (Codex CLI)"}

INTRO = {
    "polish": "A stronger model reads whole scenes (Japanese, the current English, names, idiom notes) and fixes "
              "what is wrong: mistranslations, idioms translated word for word, wrong subjects. Lines you wrote "
              "or approved are never changed. Every changed line keeps its first draft, and lines that look "
              "misheard are flagged for you (N).",
    "translate": "Claude or Codex translates the Japanese itself, a scene at a time, with the series names, idiom "
                 "notes and the show description. Lines you wrote or approved are never changed, and Ctrl+Z "
                 "undoes the whole run. Select several lines in the list (Shift/Ctrl+click) to send only those.",
}


class ReviewDialog(QDialog):
    def __init__(self, parent=None, mode: str = "polish", selected: int = 0):
        super().__init__(parent)
        self.mode = mode
        self.setWindowTitle("Polish translation" if mode == "polish" else "Translate with Claude or Codex")
        lay = QVBoxLayout(self)
        intro = QLabel(INTRO[mode])
        intro.setWordWrap(True)
        lay.addWidget(intro)
        form = QFormLayout()
        self.who = QComboBox()
        found = available()
        for name in HOSTED:
            if found.get(name):
                self.who.addItem(LABELS[name], name)
            else:
                self.who.addItem(f"{LABELS[name]} — not installed", None)
        if mode == "polish":
            try:
                from ..translate.server import list_models
                for m in list_models():
                    if m.format != "plamo" and m.kind != "vote":
                        self.who.addItem(f"Local: {m.label or m.id} (stays on this computer)", f"local:{m.id}")
            except Exception:
                pass
        form.addRow("Reviewer" if mode == "polish" else "Translator", self.who)
        self.model = QComboBox()
        form.addRow("Model", self.model)
        self.scope = QComboBox()
        self.scope.addItem("Whole episode", "all")
        if selected:
            self.scope.addItem(f"Selected line{'s' if selected > 1 else ''} ({selected})", "selected")
            if selected > 1:
                self.scope.setCurrentIndex(1)
        form.addRow("Lines", self.scope)
        lay.addLayout(form)
        self.force = QCheckBox("Replace machine translations that are already there" if mode == "translate"
                               else "Review again lines this reviewer already checked")
        self.force.setChecked(mode == "translate")
        self.force.setToolTip("Your own and approved lines are never touched either way.")
        lay.addWidget(self.force)
        self.notice = QLabel()
        self.notice.setWordWrap(True)
        lay.addWidget(self.notice)
        self.consent = QCheckBox()
        lay.addWidget(self.consent)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Ok).setText("Polish" if mode == "polish" else "Translate")
        self.buttons.accepted.connect(self._accept)
        self.buttons.rejected.connect(self.reject)
        lay.addWidget(self.buttons)
        cfg = paths.load_config().get(self._cfg_key, {})
        idx = self.who.findData(cfg.get("reviewer"))
        if idx >= 0:
            self.who.setCurrentIndex(idx)
        elif self.who.findData("claude") >= 0:
            self.who.setCurrentIndex(self.who.findData("claude"))
        self.who.currentIndexChanged.connect(self._update)
        self.consent.toggled.connect(self._update)
        self.scope.currentIndexChanged.connect(self._update)
        self._update()
        m = self.model.findData(cfg.get("model", "opus"))
        if m >= 0:
            self.model.setCurrentIndex(m)

    @property
    def _cfg_key(self) -> str:
        return "review" if self.mode == "polish" else "hosted_translate"

    def _update(self) -> None:
        name = self.who.currentData()
        self.model.blockSignals(True)
        current = self.model.currentData()
        self.model.clear()
        for label, value in MODELS.get(name or "", [("—", "")]):
            self.model.addItem(label, value)
        i = self.model.findData(current)
        if i >= 0:
            self.model.setCurrentIndex(i)
        self.model.setEnabled(name in MODELS)
        self.model.blockSignals(False)
        hosted = name in HOSTED
        what = "the episode's" if self.scope.currentData() == "all" else "the selected"
        if name is None:
            self.notice.setText("That CLI was not found. Install it and sign in, then try again.")
        elif hosted:
            sent = ("Japanese lines and their current English" if self.mode == "polish" else "Japanese lines")
            if self.scope.currentData() != "all":
                sent += " (plus about 20 lines around them, with their English, as context)"
            self.notice.setText(
                f"⚠ This sends {what} {sent}, the series names and the show description to {HOSTED[name]}, "
                "under your own login, and uses your plan's quota. The CLI runs with no tools, in an empty "
                f"folder. Nothing is sent until you press {self.buttons.button(QDialogButtonBox.Ok).text()}.")
            self.consent.setText(f"Send {what} lines to {HOSTED[name].split(' (')[0]}")
        else:
            self.notice.setText("Runs on this computer; nothing leaves it. The translation model is unloaded first.")
        self.consent.setVisible(hosted)
        ok = name is not None and (not hosted or self.consent.isChecked())
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(ok)

    def _accept(self) -> None:
        reviewer, model = self.choice()
        cfg = paths.load_config()
        cfg[self._cfg_key] = {"reviewer": reviewer, "model": model or ""}
        paths.save_config(cfg)
        self.accept()

    def choice(self) -> tuple[str, str | None]:
        return self.who.currentData(), (self.model.currentData() or None)

    def only_selected(self) -> bool:
        return self.scope.currentData() == "selected"

    def forced(self) -> bool:
        return self.force.isChecked()
