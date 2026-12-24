"""Video with subtitles: add them as tracks (MKV, stream copy) or burn them into the picture."""

from __future__ import annotations

import shutil
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import QObject, Signal, Slot
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                               QFormLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QRadioButton,
                               QVBoxLayout, QWidget)

from ..media.extract import Cancelled
from . import file_picker

TRACKS = (("English", "en"), ("English + Japanese (bilingual)", "en+ja"), ("Japanese", "ja"), ("Romaji", "romaji"),
          ("English + Japanese + romaji (study)", "en+ja+romaji"))


@dataclass
class VideoRequest:
    mode: str  # mux | burn
    media: Path
    project: Path
    languages: list[str] = field(default_factory=list)
    dest: Path | None = None
    encoder: str = "auto"
    layout: str = "top"
    replace_subs: bool = False


class VideoJob(QObject):
    progress = Signal(float, str)
    finished = Signal(object)
    failed = Signal(str, bool)

    def __init__(self, req: VideoRequest):
        super().__init__()
        self.req = req
        self.cancel = threading.Event()

    @Slot()
    def run(self) -> None:
        from ..services import video as V
        r = self.req
        work = Path(tempfile.mkdtemp(prefix="kotowanko-video-"))
        try:
            self.progress.emit(0.0, "exporting subtitles")
            files = V.export_tracks(r.project, r.languages, "auto", work, r.layout)
            if r.mode == "mux":
                tracks = []
                for i, (lang, path) in enumerate(zip(r.languages, files)):
                    code, title = V.track_for(lang)
                    tracks.append(V.SubTrack(path, code, title, default=(i == 0)))
                res = V.mux(r.media, tracks, r.dest, overwrite=True, keep_existing=not r.replace_subs,
                            progress=lambda f, s: self.progress.emit(f, s), cancel=self.cancel)
            else:
                res = V.burn(r.media, files[0], r.dest, overwrite=True, encoder=r.encoder,
                             progress=lambda f, s: self.progress.emit(f, s), cancel=self.cancel)
        except Cancelled:
            self.failed.emit("cancelled", True)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}", False)
        else:
            self.finished.emit(res)
        finally:
            shutil.rmtree(work, ignore_errors=True)


class VideoDialog(QDialog):
    def __init__(self, media: Path, project: Path, parent=None):
        super().__init__(parent)
        self.media, self.project = Path(media), Path(project)
        self.setWindowTitle("Video with subtitles")
        lay = QVBoxLayout(self)
        self.mux_rb = QRadioButton("Add subtitle tracks — new MKV, picture and sound copied unchanged (seconds). "
                                   "Players let you switch tracks.")
        self.burn_rb = QRadioButton("Burn into the picture — re-encode (minutes; GPU when available). "
                                    "For TVs and devices that can't show subtitle tracks.")
        self.mux_rb.setChecked(True)
        group = QButtonGroup(self)
        group.addButton(self.mux_rb)
        group.addButton(self.burn_rb)
        for rb in (self.mux_rb, self.burn_rb):
            rb.toggled.connect(self._mode_changed)
            lay.addWidget(rb)
        form = QFormLayout()
        self.tracks = QWidget()
        tl = QVBoxLayout(self.tracks)
        tl.setContentsMargins(0, 0, 0, 0)
        self.track_boxes = []
        for label, code in TRACKS:
            cb = QCheckBox(label)
            cb.setChecked(code in ("en+ja", "en"))
            cb.setProperty("code", code)
            self.track_boxes.append(cb)
            tl.addWidget(cb)
        tl.addWidget(QLabel("The first checked track becomes the default."))
        form.addRow("Tracks", self.tracks)
        self.replace = QCheckBox("Drop the video's own subtitle tracks")
        form.addRow("", self.replace)
        self.burn_lang = QComboBox()
        for label, code in TRACKS:
            self.burn_lang.addItem(label, code)
        form.addRow("Burn", self.burn_lang)
        self.encoder = QComboBox()
        from ..services.video import ENCODERS
        for e in ENCODERS:
            self.encoder.addItem({"auto": "Automatic (GPU if it works)"}.get(e, e), e)
        form.addRow("Encoder", self.encoder)
        self.layout_combo = QComboBox()
        self.layout_combo.addItem("Japanese at the top", "top")
        self.layout_combo.addItem("Japanese above English", "stacked")
        form.addRow("Bilingual layout", self.layout_combo)
        out_row = QHBoxLayout()
        self.dest = QLineEdit()
        browse = QPushButton("…")
        browse.clicked.connect(self._browse)
        out_row.addWidget(self.dest, 1)
        out_row.addWidget(browse)
        form.addRow("Save as", out_row)
        lay.addLayout(form)
        note = QLabel("The original file is never changed. The new file is checked (streams, duration, "
                      "subtitles readable or visible) before it is saved.")
        note.setWordWrap(True)
        note.setObjectName("muted")
        lay.addWidget(note)
        box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        box.button(QDialogButtonBox.Ok).setText("Start")
        box.accepted.connect(self._accept)
        box.rejected.connect(self.reject)
        lay.addWidget(box)
        self._mode_changed()

    def _mode_changed(self) -> None:
        mux = self.mux_rb.isChecked()
        self.tracks.setEnabled(mux)
        self.replace.setEnabled(mux)
        self.burn_lang.setEnabled(not mux)
        self.encoder.setEnabled(not mux)
        stem = self.media.stem
        name = f"{stem}.kotowanko.mkv" if mux else f"{stem}.burned-{self.burn_lang.currentData().replace('+', '-')}.mkv"
        self.dest.setText(str(self.media.with_name(name)))

    def _browse(self) -> None:
        path = file_picker.save_file(self, "Save video as", self.dest.text(), "Video (*.mkv *.mp4)")
        if path:
            self.dest.setText(path)

    def _accept(self) -> None:
        if not self.request().languages:
            return
        if Path(self.dest.text()).resolve() == self.media.resolve():
            return
        self.accept()

    def request(self) -> VideoRequest:
        mux = self.mux_rb.isChecked()
        langs = ([cb.property("code") for cb in self.track_boxes if cb.isChecked()] if mux
                 else [self.burn_lang.currentData()])
        return VideoRequest("mux" if mux else "burn", self.media, self.project, langs, Path(self.dest.text()),
                            self.encoder.currentData(), self.layout_combo.currentData(), self.replace.isChecked())
