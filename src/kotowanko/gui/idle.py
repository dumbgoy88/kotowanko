"""Close the GUI when nobody has used it for a while (``idle_hours`` in config.json, default 3).

"Used" means keyboard, mouse or touch input in any Kotowanko window, a running job, or the
built-in player playing. Edits are saved as they are made, so closing loses nothing; a running
job always blocks the shutdown.
"""

from __future__ import annotations

import time
from typing import Callable

from PySide6.QtCore import QEvent, QObject, QTimer

_ACTIVITY = {QEvent.KeyPress, QEvent.MouseButtonPress, QEvent.MouseMove, QEvent.Wheel,
             QEvent.TouchBegin, QEvent.TouchUpdate, QEvent.Shortcut, QEvent.InputMethod}


class IdleWatcher(QObject):
    """Calls ``on_idle`` once the app has been unused for ``limit`` seconds.

    ``busy`` is polled on every check; while it returns True the idle clock is reset.
    """

    def __init__(self, app, limit: float | None, busy: Callable[[], bool], on_idle: Callable[[], None],
                 period_ms: int = 60_000, clock: Callable[[], float] = time.monotonic):
        super().__init__(app)
        self.limit = limit
        self.busy = busy
        self.on_idle = on_idle
        self.clock = clock
        self.last_activity = clock()
        app.installEventFilter(self)
        self.timer = QTimer(self)
        self.timer.setInterval(period_ms)
        self.timer.timeout.connect(self.check)
        self.timer.start()

    def eventFilter(self, obj, ev) -> bool:  # noqa: N802 (Qt API)
        if ev.type() in _ACTIVITY:
            self.last_activity = self.clock()
        return False

    def touch(self) -> None:
        self.last_activity = self.clock()

    def idle_for(self) -> float:
        return self.clock() - self.last_activity

    def check(self) -> bool:
        """True when ``on_idle`` was called (once per timer start)."""
        if not self.timer.isActive():
            return False
        if self.busy():
            self.touch()
            return False
        if self.limit is None or self.idle_for() < self.limit:
            return False
        self.timer.stop()
        self.on_idle()
        return True
