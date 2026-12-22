"""Series name glossary editor: see what was found, fix spellings, switch entries on or off."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QHBoxLayout, QInputDialog, QLabel,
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
        self.kanji = QCheckBox("Romanise kanji names that have no English yet (a guess from the dictionary reading)")
        self.kanji.setToolTip("Readings of kanji names are guesses: 岳 can be Gaku or Takeshi. A guess the translator "
                              "already contradicted stays switched off. Saved for this series.")
        self.kanji.setChecked(bool(G.load(self.series).options.get("romanize_kanji", False)))
        self.kanji.toggled.connect(self._kanji_toggled)
        lay.addWidget(self.kanji)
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
        online = buttons.addButton("Look up cast online…", QDialogButtonBox.ActionRole)
        online.setToolTip("Asks AniList (anime only) for the official cast. Sends only the title you confirm.")
        online.clicked.connect(self.lookup_online)
        misheard = buttons.addButton("Misheard names…", QDialogButtonBox.ActionRole)
        misheard.setToolTip("Names recognition wrote differently from the looked-up cast (クロカネ for クロガネ). "
                            "You choose which to fix; a sound-alike guess, often right but not always.")
        misheard.clicked.connect(self.misheard_names)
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

    def _kanji_toggled(self, on: bool) -> None:
        G.set_option(self.series, "romanize_kanji", on)
        self.rebuild()

    def lookup_online(self) -> None:
        from ..services import cast_lookup as CL
        title, ok = QInputDialog.getText(
            self, "Look up cast online",
            f"Kotowanko will send this title to {CL.HOST} (AniList) and nothing else.\n"
            "AniList covers anime; live-action shows are not in it.\n\nTitle to search:", text=self.series)
        if not ok or not title.strip():
            return
        QGuiApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            shows = CL.search(title.strip())
        except CL.LookupError_ as exc:
            QGuiApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "Kotowanko", str(exc))
            return
        QGuiApplication.restoreOverrideCursor()
        if not shows:
            QMessageBox.information(self, "Kotowanko", "No match on AniList.")
            return
        labels = [s.label() for s in shows]
        choice, ok = QInputDialog.getItem(self, "Look up cast online", "Which show is it?", labels, 0, False)
        if not ok:
            return
        show = shows[labels.index(choice)]
        QGuiApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            g, show, n = CL.import_cast(self.series, show.id)
        except CL.LookupError_ as exc:
            QGuiApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "Kotowanko", str(exc))
            return
        QGuiApplication.restoreOverrideCursor()
        self._fill(g)
        QMessageBox.information(self, "Kotowanko", f"Added {n} names from {show.label()}.\n\nNames that are also "
                                "ordinary words (like 桜, cherry blossom) are off until you switch them on. "
                                "Your own entries were kept.")

    def misheard_names(self) -> None:
        from PySide6.QtWidgets import QListWidget, QListWidgetItem
        found = G.suggest_cast_names(self.series)
        if not found:
            QMessageBox.information(self, "Kotowanko", "No name in the list sounds like a cast name it isn't. "
                                    "Look up the cast online first if you haven't.")
            return
        dlg = QDialog(self)
        dlg.setWindowTitle("Misheard names")
        lay = QVBoxLayout(dlg)
        note = QLabel("These names sound like the cast but were written differently. Ticked ones become your "
                      "entries: the translator then writes the cast name for them. The Japanese stays as heard.")
        note.setWordWrap(True)
        lay.addWidget(note)
        lst = QListWidget()
        for sg in found:
            item = QListWidgetItem(f"{sg.source}  →  {sg.target}   (sounds like {sg.cast}; seen {sg.count}×)")
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Unchecked)
            lst.addItem(item)
        lay.addWidget(lst, 1)
        box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        box.accepted.connect(dlg.accept)
        box.rejected.connect(dlg.reject)
        lay.addWidget(box)
        dlg.resize(560, 380)
        if dlg.exec() != QDialog.Accepted:
            return
        for i, sg in enumerate(found):
            if lst.item(i).checkState() == Qt.Checked:
                G.accept_alias(self.series, sg.source, sg.target, sg.cast)
        self._fill(G.load(self.series))

    def _fill(self, g: G.Glossary) -> None:
        self._loading = True
        has_cast = any(e.origin == "online" for e in g.entries)
        self.series_label.setText(f"<b>{self.series}</b> · {len(g.enabled())} in use · "
                                  f"{len(g.projects)} episode(s) scanned"
                                  + ("" if has_cast else " · <i>tip: Look up cast online: it is what fixes main "
                                     "characters' names the recogniser mishears</i>"))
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
