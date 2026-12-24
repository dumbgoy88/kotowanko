"""The file pickers. Always use these, never ``QFileDialog.getOpenFileName`` and friends.

Qt's own picker works out a type and an icon for every file in a folder, also the ones the filter hides, on the GUI
thread. Where the name is not enough it reads the file. In a cloud folder that read waits for a download, and the whole window
freezes. The pickers here go by the name only and never open a file.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QFileInfo, QMimeDatabase
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QDialog, QFileDialog, QFileIconProvider


def _mime(info: QFileInfo):
    return QMimeDatabase().mimeTypeForFile(info, QMimeDatabase.MatchMode.MatchExtension)


class NameOnlyIconProvider(QFileIconProvider):
    """File types and icons from the name. (Qt's own versions of both read the file.)"""

    def type(self, info: QFileInfo) -> str:
        return _mime(info).comment() if info.isFile() else super().type(info)

    def icon(self, what) -> QIcon:  # a QFileInfo or an IconType
        if not isinstance(what, QFileInfo) or not what.isFile():
            return super().icon(what)
        mime = _mime(what)
        for name in (mime.iconName(), mime.genericIconName()):
            if QIcon.hasThemeIcon(name):
                return QIcon.fromTheme(name)
        return super().icon(QFileIconProvider.IconType.File)


def _pick(parent, title: str, start: str | Path, filters: str, *, many: bool = False, save: bool = False) -> list[str]:
    dialog = QFileDialog(parent, title)
    icons = NameOnlyIconProvider()  # the dialog does not own it: keep it alive until exec() returns
    dialog.setIconProvider(icons)
    dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave if save else QFileDialog.AcceptMode.AcceptOpen)
    dialog.setFileMode(QFileDialog.FileMode.AnyFile if save else
                       QFileDialog.FileMode.ExistingFiles if many else QFileDialog.FileMode.ExistingFile)
    dialog.setNameFilters(filters.split(";;"))
    start = Path(start)
    folder = next((p for p in (start, *start.parents) if p.is_dir()), Path.home())  # it may be gone by now
    dialog.setDirectory(str(folder))
    if start != folder and (save or start.is_file()):
        dialog.selectFile(start.name)
    try:
        return dialog.selectedFiles() if dialog.exec() == QDialog.DialogCode.Accepted else []
    finally:
        dialog.setIconProvider(None)
        dialog.deleteLater()


def open_file(parent, title: str, start: str | Path, filters: str) -> str:
    """The chosen file, or "" when cancelled."""
    return next(iter(_pick(parent, title, start, filters)), "")


def open_files(parent, title: str, start: str | Path, filters: str) -> list[str]:
    return _pick(parent, title, start, filters, many=True)


def save_file(parent, title: str, start: str | Path, filters: str) -> str:
    """Where to save, or "" when cancelled. ``start`` may name the file; replacing one is confirmed in the dialog."""
    return next(iter(_pick(parent, title, start, filters, save=True)), "")
