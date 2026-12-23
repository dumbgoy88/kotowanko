"""Table model over a project's segments."""

from __future__ import annotations

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PySide6.QtGui import QColor

from ..project.store import Segment
from ..timebase import fmt_clock

COLUMNS = ("", "Time", "End", "Japanese", "English", "Review")
TARGET = "en"

STATE_MARK = {"new": "", "flagged": "⚑ check", "edited": "✎ edited", "approved": "✓ approved",
              "deferred": "… later"}


class SegmentsModel(QAbstractTableModel):
    def __init__(self, colors: dict, parent=None):
        super().__init__(parent)
        self.segs: list[Segment] = []
        self.colors = colors
        self.script = "ja"  # Japanese column shows: ja (as written) | romaji | hiragana
        self._opt = None
        self._cache: dict = {}

    def set_script(self, script: str, opt=None) -> None:
        """Show the Japanese column as written, in romaji or in hiragana (the text itself is unchanged)."""
        self.beginResetModel()
        self.script, self._opt = script, opt
        self._cache.clear()
        self.endResetModel()

    def japanese(self, s: Segment) -> str:
        if self.script == "ja" or not s.text_ja.strip():
            return s.text_ja
        key = (s.id, s.text_ja, s.romaji, s.romaji_stale, str(s.reading_overrides), self.script)
        if key not in self._cache:
            try:
                from ..services import romanize as rz
                if self.script == "romaji":
                    text = rz.segment_romaji(s, self._opt or rz.options_from(None))
                else:
                    text = rz.kana_text(s.text_ja, self.script, s.reading_overrides)
            except Exception:  # no morphology dictionary: show the Japanese rather than nothing
                text = s.text_ja
            self._cache[key] = text
        return self._cache[key]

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
            if section == 3 and self.script != "ja":
                return {"romaji": "Romaji", "hiragana": "Hiragana"}.get(self.script, COLUMNS[3])
            return COLUMNS[section]
        if role == Qt.TextAlignmentRole and orientation == Qt.Horizontal and section >= 3:
            return int(Qt.AlignLeft | Qt.AlignVCenter)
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
                return fmt_clock(s.start, ms=False)
            if col == 2:
                return fmt_clock(s.end)
            if col == 3:
                return self.japanese(s).replace("\n", " ⏎ ")
            if col == 4:
                tr = s.translations.get(TARGET)
                if not isinstance(tr, dict) or not tr.get("text"):
                    return ""
                mark = ("⟳ " if tr.get("stale") else "") + ("⚑ " if tr.get("problems") else "")
                mark += "✓ " if tr.get("state") == "approved" else ""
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
            if col == 1:
                return f"{fmt_clock(s.start)} → {fmt_clock(s.end)}"
            if col == 3 and self.script != "ja":
                return s.text_ja
            if s.flags:
                return "\n".join(("(heuristic) " if f.get("heuristic") else "") + f.get("detail", f["code"])
                                 for f in s.flags)
            return None
        if role == Qt.BackgroundRole and col == 5:  # only the mark: a tinted row for every flag is a patchwork
            key = {"flagged": "flag", "approved": "approved", "edited": "edited"}.get(s.review_state)
            return QColor(self.colors[key]) if key else None
        if role == Qt.ForegroundRole and col in (0, 1, 2) and "muted" in self.colors:
            return QColor(self.colors["muted"])
        if role == Qt.TextAlignmentRole and col in (0, 1, 2):
            return int(Qt.AlignRight | Qt.AlignVCenter)
        if role == Qt.AccessibleTextRole:
            return f"{fmt_clock(s.start)} to {fmt_clock(s.end)}: {s.text_ja}. {s.review_state}"
        return None
