"""Waveform timeline: lines as blocks over the audio, drag an edge to retime, click to seek.

Keys (in the line list): S splits the current line at the playhead, M merges it with the next.
Right-click a block to lock its timing or text against automation. Every change goes through the
project store, so Ctrl+Z undoes it. Wheel zooms around the cursor; Shift+wheel scrolls.
"""

from __future__ import annotations

import threading
import wave
from dataclasses import dataclass

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QAction, QColor, QPainter, QPen
from PySide6.QtWidgets import QMenu, QSizePolicy, QWidget

BINS_PER_S = 100  # waveform resolution: one peak per 10 ms
EDGE_PX = 6


@dataclass
class Block:
    id: str
    start: float
    end: float
    text: str
    locks: tuple[str, ...] = ()
    state: str = "new"


def load_peaks(path: str) -> "list[float] | object":
    """Peak amplitude per 10 ms of a 16-bit mono WAV, normalised to 0..1."""
    import numpy as np
    with wave.open(path, "rb") as w:
        sr, n = w.getframerate(), w.getnframes()
        data = np.frombuffer(w.readframes(n), dtype="<i2")
    step = max(1, sr // BINS_PER_S)
    usable = len(data) // step * step
    peaks = np.abs(data[:usable].astype(np.int32)).reshape(-1, step).max(axis=1).astype(np.float32)
    top = float(np.percentile(peaks, 99.5)) or 1.0
    return np.clip(peaks / top, 0, 1)


class Timeline(QWidget):
    seek = Signal(float)
    select = Signal(str)
    retime = Signal(str, float, float)
    lock = Signal(str, str, bool)  # id, field, locked
    split = Signal()
    merge = Signal()
    _peaks_ready = Signal(int, object)

    def __init__(self, colors: dict | None = None, parent=None):
        super().__init__(parent)
        self.colors = colors or {}
        self.setMinimumHeight(110)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.ClickFocus)
        self.blocks: list[Block] = []
        self.current: str | None = None
        self.playhead = 0.0
        self.view_start = 0.0
        self.span = 20.0
        self.duration = 0.0
        self.peaks = None
        self._load = 0  # a slower, older waveform must not replace a newer one
        self.note = ""  # shown in place of the waveform
        self._drag: tuple[str, str, float, float] | None = None  # id, edge, start, end
        self._peaks_ready.connect(self._set_peaks)
        self.setToolTip("Drag a line's edge to retime · click to seek · wheel to zoom · S split · M merge · "
                        "right-click to lock")

    # -- data ------------------------------------------------------------------------------------
    def set_blocks(self, blocks: list[Block], duration: float | None = None) -> None:
        self.blocks = sorted(blocks, key=lambda b: b.start)
        if duration:
            self.duration = duration
        elif self.blocks:
            self.duration = max(self.duration, self.blocks[-1].end)
        self.update()

    def set_current(self, block_id: str | None) -> None:
        self.current = block_id
        b = self._block(block_id)
        if b and not (self.view_start <= b.start and b.end <= self.view_start + self.span):
            self.view_start = max(0.0, (b.start + b.end) / 2 - self.span / 2)
        self.update()

    def set_playhead(self, t: float) -> None:
        self.playhead = t
        if not (self.view_start <= t <= self.view_start + self.span) and self._drag is None:
            self.view_start = max(0.0, t - self.span * 0.2)
        self.update()

    def clear_waveform(self) -> None:
        self._load += 1
        self.peaks, self.note = None, ""
        self.update()

    def load_waveform(self, path_fn) -> None:
        """``path_fn()`` returns the 16 kHz WAV path (may extract audio first); runs off the GUI thread."""
        self.peaks, self.note = None, "loading waveform…"
        self._load += 1
        load = self._load
        self.update()

        def work():
            try:
                peaks = load_peaks(str(path_fn()))
            except Exception:  # extraction failed: blocks still work
                peaks = None
            try:
                self._peaks_ready.emit(load, peaks)
            except RuntimeError:  # the window closed meanwhile
                pass
        threading.Thread(target=work, daemon=True).start()

    def _set_peaks(self, load: int, peaks) -> None:
        if load != self._load:
            return
        self.peaks, self.note = peaks, ""
        if peaks is not None:
            self.duration = max(self.duration, len(peaks) / BINS_PER_S)
        self.update()

    # -- geometry ----------------------------------------------------------------------------------
    def _x(self, t: float) -> float:
        return (t - self.view_start) / self.span * self.width()

    def _t(self, x: float) -> float:
        return self.view_start + x / max(1, self.width()) * self.span

    def _block(self, block_id):
        return next((b for b in self.blocks if b.id == block_id), None)

    def _lane(self) -> QRectF:
        h = self.height()
        return QRectF(0, h * 0.62, self.width(), h * 0.34)

    def _hit(self, x: float, y: float):
        lane = self._lane()
        if not (lane.top() - 4 <= y <= lane.bottom() + 4):
            return None, None
        for b in self.blocks:
            x0, x1 = self._x(b.start), self._x(b.end)
            if abs(x - x0) <= EDGE_PX:
                return b, "start"
            if abs(x - x1) <= EDGE_PX:
                return b, "end"
            if x0 < x < x1:
                return b, "body"
        return None, None

    # -- painting ----------------------------------------------------------------------------------
    def paintEvent(self, _ev) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor(self.colors.get("alt", "#f6f0f8")))
        wave_h = h * 0.58
        mid = wave_h / 2 + 4
        if self.peaks is not None and len(self.peaks):
            p.setPen(QPen(QColor(self.colors.get("accent2", "#9a7fd1")), 1))
            for x in range(w):
                i = int(self._t(x) * BINS_PER_S)
                if 0 <= i < len(self.peaks):
                    a = float(self.peaks[i]) * (wave_h / 2 - 2)
                    p.drawLine(QPointF(x, mid - a), QPointF(x, mid + a))
        else:
            p.setPen(QColor(self.colors.get("muted", "#888")))
            p.drawText(QRectF(0, 0, w, wave_h), Qt.AlignCenter, self.note)
        # second ticks
        p.setPen(QColor(self.colors.get("border", "#ccc")))
        step = 1 if self.span <= 30 else 5 if self.span <= 120 else 30
        t = int(self.view_start // step) * step
        while t <= self.view_start + self.span:
            x = self._x(t)
            p.drawLine(QPointF(x, h - 3), QPointF(x, h))
            t += step
        lane = self._lane()
        for b in self.blocks:
            x0, x1 = self._x(b.start), self._x(b.end)
            if x1 < 0 or x0 > w:
                continue
            r = QRectF(x0, lane.top(), max(2.0, x1 - x0), lane.height())
            cur = b.id == self.current
            fill = QColor(self.colors.get("accent", "#e46aa4") if cur else self.colors.get("button", "#fde6f1"))
            if b.state == "approved" and not cur:
                fill = QColor("#cfe9d6")
            p.setPen(QPen(QColor(self.colors.get("accent", "#e46aa4")), 2 if cur else 1))
            p.setBrush(fill)
            p.drawRoundedRect(r, 3, 3)
            label = ("🔒" if "timing" in b.locks else "") + b.text
            p.setPen(QColor("white" if cur else self.colors.get("text", "#333")))
            p.drawText(r.adjusted(4, 0, -2, 0), Qt.AlignVCenter | Qt.AlignLeft,
                       p.fontMetrics().elidedText(label, Qt.ElideRight, int(max(0, r.width() - 6))))
        x = self._x(self.playhead)
        p.setPen(QPen(QColor("#d33"), 2))
        p.drawLine(QPointF(x, 0), QPointF(x, h))
        p.end()

    # -- interaction -------------------------------------------------------------------------------
    def mousePressEvent(self, ev) -> None:  # noqa: N802
        b, part = self._hit(ev.position().x(), ev.position().y())
        if ev.button() == Qt.RightButton and b:
            self._menu(b, ev.globalPosition().toPoint())
            return
        if ev.button() != Qt.LeftButton:
            return
        if b and part in ("start", "end") and "timing" not in b.locks:
            self._drag = (b.id, part, b.start, b.end)
            self.select.emit(b.id)
            return
        if b:
            self.select.emit(b.id)
        self.seek.emit(max(0.0, self._t(ev.position().x())))

    def mouseMoveEvent(self, ev) -> None:  # noqa: N802
        x = ev.position().x()
        if self._drag is None:
            b, part = self._hit(x, ev.position().y())
            self.setCursor(Qt.SizeHorCursor if part in ("start", "end") and b and "timing" not in b.locks
                           else Qt.ArrowCursor)
            return
        bid, edge, s, e = self._drag
        b = self._block(bid)
        i = self.blocks.index(b)
        prev_end = self.blocks[i - 1].end if i > 0 else 0.0
        next_start = self.blocks[i + 1].start if i + 1 < len(self.blocks) else max(self.duration, e + 60)
        t = self._t(x)
        if edge == "start":
            s = min(max(t, prev_end), e - 0.1)
        else:
            e = max(min(t, next_start), s + 0.1)
        self._drag = (bid, edge, s, e)
        b.start, b.end = s, e
        self.update()

    def mouseReleaseEvent(self, ev) -> None:  # noqa: N802
        if self._drag is not None:
            bid, _edge, s, e = self._drag
            self._drag = None
            self.retime.emit(bid, s, e)

    def wheelEvent(self, ev) -> None:  # noqa: N802
        dy = ev.angleDelta().y()
        if ev.modifiers() & Qt.ShiftModifier:
            self.view_start = max(0.0, self.view_start - dy / 120 * self.span * 0.15)
        else:
            anchor = self._t(ev.position().x())
            factor = 0.8 if dy > 0 else 1.25
            self.span = min(max(2.0, self.span * factor), max(30.0, self.duration or 600.0))
            self.view_start = max(0.0, anchor - (anchor - self.view_start) * factor)
        self.update()

    def _menu(self, b: Block, pos) -> None:
        self.select.emit(b.id)
        m = QMenu(self)
        for field, label in (("timing", "Lock timing"), ("text_ja", "Lock Japanese text")):
            a = QAction(label, m)
            a.setCheckable(True)
            a.setChecked(field in b.locks)
            a.toggled.connect(lambda on, f=field: self.lock.emit(b.id, f, on))
            m.addAction(a)
        m.addSeparator()
        m.addAction("Split at playhead (S)", self.split.emit)
        m.addAction("Merge with next (M)", self.merge.emit)
        m.exec(pos)
