"""Choose who polishes the translation: Claude or Codex through their installed CLIs, or a local model."""

from __future__ import annotations

from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel, QVBoxLayout)

from .. import paths
from ..services import review as RV

# Measured on two episodes (BENCHMARKS.md): Opus fixed about 3× as many lines as Sonnet, +4 vs +1.3 chrF.
MODELS = {"claude": [("Opus (best)", "opus"), ("Sonnet (faster, fewer fixes)", "sonnet"), ("CLI default", "")],
          "codex": [("CLI default", "")]}


class ReviewDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Polish translation")
        lay = QVBoxLayout(self)
        intro = QLabel("A stronger model reads whole scenes (Japanese, the current English, names, idiom notes) and "
                       "fixes what is wrong: mistranslations, idioms translated word for word, wrong subjects. "
                       "Lines you wrote or approved are never changed. Every changed line keeps its first draft, "
                       "and lines that look misheard are flagged for you (N).")
        intro.setWordWrap(True)
        lay.addWidget(intro)
        form = QFormLayout()
        self.who = QComboBox()
        found = RV.available()
        for name, where in RV.HOSTED.items():
            label = {"claude": "Claude (Claude Code CLI)", "codex": "Codex (Codex CLI)"}[name]
            if found.get(name):
                self.who.addItem(label, name)
            else:
                self.who.addItem(f"{label} — not installed", None)
        try:
            from ..translate.server import list_models
            for m in list_models():
                if m.format != "plamo":
                    self.who.addItem(f"Local: {m.label or m.id} (stays on this computer)", f"local:{m.id}")
        except Exception:
            pass
        form.addRow("Reviewer", self.who)
        self.model = QComboBox()
        form.addRow("Model", self.model)
        lay.addLayout(form)
        self.notice = QLabel()
        self.notice.setWordWrap(True)
        lay.addWidget(self.notice)
        self.consent = QCheckBox()
        lay.addWidget(self.consent)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Ok).setText("Polish")
        self.buttons.accepted.connect(self._accept)
        self.buttons.rejected.connect(self.reject)
        lay.addWidget(self.buttons)
        cfg = paths.load_config().get("review", {})
        idx = self.who.findData(cfg.get("reviewer"))
        if idx >= 0:
            self.who.setCurrentIndex(idx)
        elif self.who.findData("claude") >= 0:
            self.who.setCurrentIndex(self.who.findData("claude"))
        self.who.currentIndexChanged.connect(self._update)
        self.consent.toggled.connect(self._update)
        self._update()
        m = self.model.findData(cfg.get("model", ""))
        if m >= 0:
            self.model.setCurrentIndex(m)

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
        hosted = name in RV.HOSTED
        if name is None:
            self.notice.setText("That CLI was not found. Install it and sign in, then try again.")
        elif hosted:
            self.notice.setText(
                f"⚠ This sends the project's Japanese lines, their current English, the series names and the show "
                f"description to {RV.HOSTED[name]}, under your own login, and uses your plan's quota. The CLI runs "
                "with no tools, in an empty folder. Nothing is sent until you press Polish.")
            self.consent.setText(f"Send this episode's lines to {RV.HOSTED[name].split(' (')[0]}")
        else:
            self.notice.setText("Runs on this computer; nothing leaves it. The translation model is unloaded first.")
        self.consent.setVisible(hosted)
        ok = name is not None and (not hosted or self.consent.isChecked())
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(ok)

    def _accept(self) -> None:
        reviewer, model = self.choice()
        cfg = paths.load_config()
        cfg["review"] = {"reviewer": reviewer, "model": model or ""}
        paths.save_config(cfg)
        self.accept()

    def choice(self) -> tuple[str, str | None]:
        return self.who.currentData(), (self.model.currentData() or None)
