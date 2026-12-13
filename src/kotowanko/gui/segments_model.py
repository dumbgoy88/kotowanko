"""Table model over a project's segments."""

from __future__ import annotations

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PySide6.QtGui import QColor

from ..project.store import Segment
from ..timebase import fmt_clock

COLUMNS = ("#", "Start", "End", "Japanese", "English", "Review")
TARGET = "en"

STATE_MARK = {"new": "", "flagged": "⚑ check", "edited": "✎ edited", "approved": "✓ approved",
              "deferred": "… later"}


class SegmentsModel(QAbstractTableModel):
    def __init__(self, colors: dict, parent=None):
        super().__init__(parent)
        self.segs: list[Segment] = []
        self.colors = colors

    def set_segments(self, segs: list[Segment]) -> None:
        self.beginResetModel()
        self.segs = segs
        self.endResetModel()

    def replace(self, seg: Segment) -> None:
        for i, s in enumerate(self.segs):
            if s.id == seg.id:
                self.segs[i] = seg
                self.dataChanged.emit(self.index(i, 0), self.index(i, len(COLUMNS) - 1))
                return

    def row_of(self, seg_id: str) -> int:
        for i, s in enumerate(self.segs):
            if s.id == seg_id:
                return i
        return -1

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.segs)

    def columnCount(self, parent=QModelIndex()) -> int:
        return len(COLUMNS)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role == Qt.DisplayRole and orientation == Qt.Horizontal:
            return COLUMNS[section]
        return None

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        s = self.segs[index.row()]
        col = index.column()
        if role == Qt.DisplayRole:
            if col == 0:
                return index.row() + 1
            if col == 1:
                return fmt_clock(s.start)
            if col == 2:
                return fmt_clock(s.end)
            if col == 3:
                return s.text_ja.replace("\n", " ⏎ ")
            if col == 4:
                tr = s.translations.get(TARGET)
                if not isinstance(tr, dict) or not tr.get("text"):
                    return ""
                mark = ("⟳ " if tr.get("stale") else "") + ("⚑ " if tr.get("problems") else "")
                mark += "✓ " if tr.get("state") == "approved" else ("✎ " if tr.get("state") == "manual" else "")
                return mark + tr["text"].replace("\n", " ⏎ ")
            if col == 5:
                mark = STATE_MARK.get(s.review_state, s.review_state)
                if s.flags and s.review_state not in ("flagged",):
                    mark = (mark + " ⚑").strip()
                return mark
        if role == Qt.ToolTipRole:
            if col == 4:
                tr = s.translations.get(TARGET)
                if isinstance(tr, dict) and tr.get("text"):
                    bits = [f"{tr.get('state', '?')} · {tr.get('model', '')}"]
                    if tr.get("stale"):
                        bits.append("stale: the Japanese changed after this was translated")
                    bits += tr.get("problems") or []
                    return "\n".join(bits)
                return None
            if s.flags:
                return "\n".join(("(heuristic) " if f.get("heuristic") else "") + f.get("detail", f["code"])
                                 for f in s.flags)
            return None
        if role == Qt.BackgroundRole:
            key = {"flagged": "flag", "approved": "approved", "edited": "edited"}.get(s.review_state)
            return QColor(self.colors[key]) if key else None
        if role == Qt.TextAlignmentRole and col in (0, 1, 2):
            return int(Qt.AlignRight | Qt.AlignVCenter)
        if role == Qt.AccessibleTextRole:
            return f"{fmt_clock(s.start)} to {fmt_clock(s.end)}: {s.text_ja}. {s.review_state}"
        return None
