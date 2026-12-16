"""Translate Text: pasted Japanese or a text file, with romaji/hiragana buttons."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QApplication, QComboBox, QFileDialog, QHBoxLayout, QLabel, QMessageBox,
                               QPlainTextEdit, QPushButton, QVBoxLayout, QWidget)

from ..project.store import ProjectError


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
