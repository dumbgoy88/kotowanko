"""Settings: threads, idle shutdown, appearance."""

from __future__ import annotations

from PySide6.QtCore import QSettings, Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QLabel, QVBoxLayout,
                               QWidget)

from .. import paths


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
        play = QGroupBox("Playback")
        pf = QFormLayout(play)
        self.preroll = QDoubleSpinBox()
        self.preroll.setRange(0, 3)
        self.preroll.setSingleStep(0.1)
        self.preroll.setSuffix(" s")
        self.preroll.setValue(float(settings.value("preroll", 0.2)))
        self.preroll.setToolTip("Playing a line starts this much earlier and stops this much later")
        pf.addRow("Extra time around a replayed line", self.preroll)
        lay.addWidget(play)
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
                     f"Config: {paths.config_path()}\n\nRecognition and translation run on this computer. Only things "
                     "you start or agree to use the network: Claude or Codex (sends the lines to Anthropic or OpenAI), "
                     "looking up a show's characters (sends its title to AniList; asked once per series), Jisho ↗, "
                     "and downloads on the Models page.")
        lbl.setWordWrap(True)
        lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
        il.addWidget(lbl)
        lay.addWidget(info)
        lay.addStretch(1)
        for w in (self.theme,):
            w.currentIndexChanged.connect(self._save)
        self.scale.valueChanged.connect(self._save)
        self.preroll.valueChanged.connect(self._save)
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
        self.settings.setValue("preroll", self.preroll.value())
        self.settings.setValue("puppy", self.puppy.isChecked())
        self.settings.setValue("reduced_motion", self.motion.isChecked())
        self.changed.emit()
