"""わんこ: an original cream floppy-eared pixel puppy with pink headphones.

States: nap (idle), listen (recognition), study (translation), tilt
(uncertain line), wag (completed), warn (error).  Honours reduced motion.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import QWidget

PALETTE = {
    "P": "#f37fb5",  # headphones
    "h": "#c95890",  # headphone shading
    "C": "#fbeccb",  # cream fur
    "c": "#e2c08f",  # floppy ears
    "K": "#3b2a2a",  # eyes / nose / paws
    "p": "#ff9db5",  # tongue
    "w": "#ffffff",  # eye shine
    "z": "#9c7a5a",  # closed eye line
    "t": "#e2c08f",  # tail
}

BASE = [
    "....PPPPPPPP........",
    "...P........P.......",
    "..hP.CCCCCC.Ph......",
    ".cPPCCCCCCCCPPc.....",
    ".cPPCCCCCCCCPPc.....",
    ".ccCCKCCCCKCCcc.....",
    ".ccCCwCCCCwCCcc.....",
    "..cCCCCKKCCCCc......",
    "...CCCCppCCCC.......",
    "....CCCCCCCC........",
    "...CCCCCCCCCC.......",
    "..CCCCCCCCCCCC......",
    "..CCCCCCCCCCCC......",
    "..CCCCCCCCCCCC......",
    "..CC.CC..CC.CC......",
    "..KK.KK..KK.KK......",
]

TAIL_UP = {(10, 14): "t", (9, 15): "t", (8, 16): "t"}
TAIL_SIDE = {(11, 14): "t", (11, 15): "t", (10, 16): "t"}
TAIL_DOWN = {(12, 14): "t", (13, 15): "t"}


class Puppy(QWidget):
    STATES = ("nap", "listen", "study", "tilt", "wag", "warn")

    def __init__(self, parent=None, pixel: int = 4, reduced_motion: bool = False):
        super().__init__(parent)
        self.pixel = pixel
        self.state = "nap"
        self.frame = 0
        self.reduced_motion = reduced_motion
        self.setFixedSize(20 * pixel + 40, 16 * pixel + 12)
        self.setToolTip("わんこ")
        self.setAccessibleName("Kotowanko puppy status")
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(450)

    def set_state(self, state: str) -> None:
        if state not in self.STATES:
            return
        self.state = state
        self.frame = 0
        labels = {"nap": "napping (idle)", "listen": "listening (recognising)",
                  "study": "studying (translating)", "tilt": "head tilt (uncertain line)",
                  "wag": "wagging (done!)", "warn": "holding a warning sign (error)"}
        self.setAccessibleDescription(labels[state])
        self.setToolTip("わんこ — " + labels[state])
        self.update()

    def set_reduced_motion(self, on: bool) -> None:
        self.reduced_motion = on
        self.update()

    def _tick(self) -> None:
        if self.reduced_motion or self.state == "nap" or not self.isVisible():  # asleep means still
            return
        self.frame = (self.frame + 1) % 4
        self.update()

    def _grid(self) -> list[list[str]]:
        g = [list(row) for row in BASE]
        st, f = self.state, (0 if self.reduced_motion else self.frame)
        if st == "nap":
            for x in (5, 10):
                g[5][x] = "z"
                g[6][x] = "C"
            tail = TAIL_DOWN
        elif st == "wag":
            tail = TAIL_UP if f % 2 == 0 else TAIL_SIDE
        elif st == "listen":
            tail = TAIL_SIDE
            if f % 2:  # little head bob: blink
                g[6][5] = g[6][10] = "C"
        else:
            tail = TAIL_SIDE
        for (r, c), v in tail.items():
            g[r][c] = v
        return g

    def paintEvent(self, _ev) -> None:
        qp = QPainter(self)
        qp.setRenderHint(QPainter.Antialiasing, False)
        px = self.pixel
        ox, oy = 8, 8
        bob = 0
        if self.state == "listen" and not self.reduced_motion and self.frame % 2:
            bob = 1
        qp.save()
        if self.state == "tilt":
            qp.translate(ox + 8 * px, oy + 8 * px)
            qp.rotate(-12)
            qp.translate(-(ox + 8 * px), -(oy + 8 * px))
        for r, row in enumerate(self._grid()):
            for c, ch in enumerate(row):
                if ch == ".":
                    continue
                qp.fillRect(ox + c * px, oy + (r + bob) * px, px, px, QColor(PALETTE[ch]))
        qp.restore()
        font = QFont(self.font())
        font.setBold(True)
        if self.state == "nap":
            qp.setPen(QColor("#9b87d6"))
            font.setPointSizeF(max(7.0, px * 2.2))
            qp.setFont(font)
            dz = 0 if self.reduced_motion else (self.frame % 2) * 3
            qp.drawText(QPointF(ox + 15 * px, oy + 3 * px - dz), "z")
            qp.drawText(QPointF(ox + 17 * px, oy + 1 * px - dz), "Z")
        elif self.state == "listen":
            qp.setPen(QColor("#e46fa8"))
            font.setPointSizeF(max(7.0, px * 2.4))
            qp.setFont(font)
            if self.reduced_motion or self.frame % 2 == 0:
                qp.drawText(QPointF(ox + 15 * px, oy + 4 * px), "♪")
        elif self.state == "study":  # tiny dictionary held in paws
            book = QRectF(ox + 4 * px, oy + 11 * px, 6 * px, 4 * px)
            qp.fillRect(book, QColor("#6a5acd"))
            qp.fillRect(QRectF(book.x() + px * 0.5, book.y() + px * 0.5, book.width() - px, px),
                        QColor("#ffffff"))
            qp.setPen(QColor("#ffffff"))
            font.setPointSizeF(max(6.0, px * 1.6))
            qp.setFont(font)
            qp.drawText(QRectF(book.x(), book.y() + px, book.width(), book.height() - px),
                        Qt.AlignCenter, "辞")
        elif self.state == "tilt":
            qp.setPen(QColor("#9b87d6"))
            font.setPointSizeF(max(8.0, px * 3))
            qp.setFont(font)
            qp.drawText(QPointF(ox + 16 * px, oy + 4 * px), "?")
        elif self.state == "warn":
            sign = QRectF(ox + 13 * px, oy + 2 * px, 6 * px, 6 * px)
            qp.fillRect(QRectF(sign.center().x() - px / 2, sign.bottom(), px, 6 * px), QColor("#8a6a4a"))
            qp.fillRect(sign, QColor("#ffd23f"))
            qp.setPen(QColor("#3b2a2a"))
            qp.drawRect(sign)
            font.setPointSizeF(max(8.0, px * 3))
            qp.setFont(font)
            qp.drawText(sign, Qt.AlignCenter, "!")
        elif self.state == "wag":
            qp.setPen(QColor("#e46fa8"))
            font.setPointSizeF(max(7.0, px * 2.4))
            qp.setFont(font)
            qp.drawText(QPointF(ox + 15 * px, oy + 3 * px), "♥" if self.frame % 2 == 0 else "✦")
        qp.end()
