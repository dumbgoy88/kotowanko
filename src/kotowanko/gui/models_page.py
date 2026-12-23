"""Models: installed engines and weights, translators, optional data packs."""

from __future__ import annotations

import threading

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QAbstractItemView, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QMessageBox,
                               QPlainTextEdit, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ..asr import engines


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
                             f"{m.gguf or m.url or ' + '.join(m.voters)} ({m.license})")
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
