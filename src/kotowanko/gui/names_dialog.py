"""Series name glossary editor: see what was found, fix spellings, switch entries on or off."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QHBoxLayout, QInputDialog, QLabel,
                               QMessageBox, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout)

from ..project.store import Project
from ..services import glossary as G

COLS = ("Use", "Japanese", "English", "Kind", "Confidence", "Seen", "Why")


class NamesDialog(QDialog):
    def __init__(self, project_path: Path, parent=None):
        super().__init__(parent)
        self.project_path = Path(project_path)
        with Project.open(self.project_path) as p:
            self.series = G.series_of_project(p) or self.project_path.stem
        self.setWindowTitle("Names in this series")
        self.resize(900, 520)
        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        self.series_label = QLabel()
        top.addWidget(self.series_label, 1)
        rename = QPushButton("Change series…")
        rename.setToolTip("Episodes with the same series share one name list")
        rename.clicked.connect(self._change_series)
        top.addWidget(rename)
        lay.addLayout(top)
        note = QLabel("Found automatically in every episode of the series and given to the translator for "
                      "lines that contain them. Edit an English spelling to fix it for good (your entries are "
                      "never overwritten). Confidence is a heuristic, not a fact.")
        note.setWordWrap(True)
        note.setObjectName("muted")
        lay.addWidget(note)
        self.table = QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemChanged.connect(self._changed)
        lay.addWidget(self.table, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        rebuild = buttons.addButton("Rebuild from episodes", QDialogButtonBox.ActionRole)
        rebuild.clicked.connect(self.rebuild)
        add = buttons.addButton("Add name…", QDialogButtonBox.ActionRole)
        add.clicked.connect(self._add)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
        self._loading = False
        g = G.load(self.series)
        if not g.entries:
            self.rebuild()
        else:
            self._fill(g)

    def rebuild(self) -> None:
        try:
            g = G.build(self.series, [self.project_path])
        except Exception as exc:  # dictionary missing etc.
            QMessageBox.warning(self, "Kotowanko", f"Could not build the name list: {exc}")
            return
        self._fill(g)

    def _fill(self, g: G.Glossary) -> None:
        self._loading = True
        self.series_label.setText(f"<b>{self.series}</b> · {len(g.enabled())} in use · "
                                  f"{len(g.projects)} episode(s) scanned")
        self.table.setRowCount(len(g.entries))
        for r, e in enumerate(g.entries):
            use = QTableWidgetItem()
            use.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
            use.setCheckState(Qt.Checked if e.enabled else Qt.Unchecked)
            cells = [use, QTableWidgetItem(e.source), QTableWidgetItem(e.target), QTableWidgetItem(e.kind),
                     QTableWidgetItem(e.confidence), QTableWidgetItem(f"{e.count}×"),
                     QTableWidgetItem(e.reason.removeprefix("[off] "))]
            for c, item in enumerate(cells):
                if c not in (0, 2):
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                if c == 1 and e.examples:
                    item.setToolTip("\n".join(e.examples))
                self.table.setItem(r, c, item)
        self.table.resizeColumnsToContents()
        self._loading = False

    def _changed(self, item: QTableWidgetItem) -> None:
        if self._loading:
            return
        source = self.table.item(item.row(), 1).text()
        if item.column() == 0:
            G.set_enabled(self.series, source, item.checkState() == Qt.Checked)
        elif item.column() == 2:
            text = item.text().strip()
            if text:
                G.set_entry(self.series, source, text, self.table.item(item.row(), 3).text() or "person")
            self._fill(G.load(self.series))

    def _add(self) -> None:
        ja, ok = QInputDialog.getText(self, "Add name", "Japanese, as it is written in the subtitles:")
        if not ok or not ja.strip():
            return
        en, ok = QInputDialog.getText(self, "Add name", f"English for {ja.strip()}:")
        if not ok or not en.strip():
            return
        G.set_entry(self.series, ja.strip(), en.strip())
        self._fill(G.load(self.series))

    def _change_series(self) -> None:
        name, ok = QInputDialog.getText(self, "Series", "Series name (episodes with the same name share names):",
                                        text=self.series)
        if not ok or not name.strip():
            return
        with Project.open(self.project_path) as p:
            G.set_series(p, name.strip())
        self.series = name.strip()
        self.rebuild()
