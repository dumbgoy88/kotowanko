"""GUI entry point: ``kotowanko-gui [media-or-project]``."""

from __future__ import annotations

import locale
import os
import sys
from pathlib import Path


def _desktop_entry_installed() -> bool:
    data_home = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local/share")
    dirs = [data_home, *(os.environ.get("XDG_DATA_DIRS") or "/usr/local/share:/usr/share").split(":")]
    return any((Path(d) / "applications" / "kotowanko.desktop").is_file() for d in dirs if d)


ICON = Path(__file__).with_name("kotowanko.svg")


def _ensure_icon() -> None:
    """The desktop entry names the icon ``kotowanko``; without it installed, the taskbar and Alt+Tab show a
    blank one (KDE on Wayland takes the icon from the entry, not the window). Put it in place if missing."""
    data_home = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    dest = data_home / "icons/hicolor/scalable/apps/kotowanko.svg"
    try:
        if ICON.is_file() and (not dest.is_file() or dest.read_bytes() != ICON.read_bytes()):
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".svg.tmp")
            tmp.write_bytes(ICON.read_bytes())
            tmp.replace(dest)
    except OSError:
        pass  # read-only home or similar: the window icon below still covers X11 and the title bar


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtWidgets import QApplication

    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(argv)
    app.setApplicationName("kotowanko")
    app.setApplicationDisplayName("ことわんこ！ Kotowanko")
    from PySide6.QtGui import QIcon
    if ICON.is_file():
        app.setWindowIcon(QIcon(str(ICON)))
    if os.environ.get("FLATPAK_ID") == "io.github.dumbgoy88.Kotowanko":
        app.setDesktopFileName(os.environ["FLATPAK_ID"])
    elif _desktop_entry_installed():
        # Only announce the app ID when a matching .desktop file exists; otherwise the
        # XDG portal rejects registration and Qt prints a (harmless) warning.
        app.setDesktopFileName("kotowanko")
        _ensure_icon()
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
