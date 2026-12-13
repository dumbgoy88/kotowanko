"""GUI entry point: ``kotowanko-gui [media-or-project]``."""

from __future__ import annotations

import locale
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtWidgets import QApplication

    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(argv)
    app.setApplicationName("kotowanko")
    app.setApplicationDisplayName("ことわんこ！ Kotowanko")
    app.setDesktopFileName("kotowanko")
    locale.setlocale(locale.LC_NUMERIC, "C")  # libmpv requires C numeric locale

    from .main_window import MainWindow
    win = MainWindow()
    win.show()
    args = [a for a in argv[1:] if not a.startswith("-")]
    if args:
        win.open_path(Path(args[0]).resolve())
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
