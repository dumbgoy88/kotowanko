"""The file pickers never read the files they list (a read in a cloud folder froze the window)."""
import ctypes
import os
import struct
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["KOTOWANKO_NO_MPV"] = "1"

pytest.importorskip("PySide6")

from PySide6.QtCore import QFileInfo, QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog, QFileIconProvider, QFileSystemModel, QLineEdit  # noqa: E402

from kotowanko.gui import file_picker  # noqa: E402

FILTER = "Video (*.mkv *.mp4)"
PNG = b"\x89PNG\r\n\x1a\n" + bytes(64)


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _in_dialog(act):
    """Run ``act(dialog)`` once the picker is open; an error in it fails the test instead of leaving it open."""
    errors = []

    def later():
        d = QApplication.activeModalWidget()
        try:
            act(d)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)
            d.reject()
    QTimer.singleShot(200, later)
    return errors


def test_type_comes_from_the_name_only(app, tmp_path):
    plain = tmp_path / "no_extension"
    plain.write_bytes(PNG)
    info = QFileInfo(str(plain))
    ours, unknown = file_picker.NameOnlyIconProvider(), tmp_path / "other"
    unknown.write_bytes(b"\0")
    assert QFileIconProvider().type(info) != QFileIconProvider().type(QFileInfo(str(unknown)))  # Qt reads the file
    assert ours.type(info) == ours.type(QFileInfo(str(unknown)))
    assert ours.type(QFileInfo(str(tmp_path))) == QFileIconProvider().type(QFileInfo(str(tmp_path)))


def test_no_picker_uses_qts_own_shortcuts():
    gui = Path(file_picker.__file__).parent
    assert [p.name for p in gui.glob("*.py") if "QFileDialog" in p.read_text(encoding="utf-8")] == ["file_picker.py"]


def _files_read(folder: Path):
    """Names of files in ``folder`` that were opened or read since the last call (inotify)."""
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.inotify_init1(os.O_NONBLOCK)
    assert fd >= 0 and libc.inotify_add_watch(fd, os.fsencode(folder), 0x20 | 0x1) >= 0  # IN_OPEN | IN_ACCESS

    def seen() -> set[str]:
        names = set()
        try:
            data = os.read(fd, 65536)
        except BlockingIOError:
            return names
        while data:
            _, mask, _, n = struct.unpack_from("iIII", data)
            if not mask & 0x40000000:  # the folder itself (IN_ISDIR) may be listed
                names.add(data[16:16 + n].rstrip(b"\0").decode())
            data = data[16 + n:]
        return names
    return seen


def test_open_lists_without_reading_and_returns_the_choice(app, tmp_path):
    for name in ("a.mkv", "b.mkv", "disc", "disc.iso", "clip.ts"):
        (tmp_path / name).write_bytes(PNG)
    read = _files_read(tmp_path)
    QFileIconProvider().type(QFileInfo(str(tmp_path / "disc")))
    assert read() == {"disc"}  # Qt's own provider does read it, and the watch notices

    def act(d):
        assert isinstance(d, QFileDialog)
        model = d.findChild(QFileSystemModel)
        end = time.monotonic() + 5
        while not model.type(model.index(str(tmp_path / "b.mkv"))) and time.monotonic() < end:
            QApplication.processEvents()
        assert model.type(model.index(str(tmp_path / "b.mkv")))  # the folder has been listed
        assert read() == set()
        d.findChild(QLineEdit, "fileNameEdit").setText('"a.mkv" "b.mkv"')
        d.accept()
    errors = _in_dialog(act)
    got = file_picker.open_files(None, "Choose", tmp_path, FILTER)
    assert not errors
    assert sorted(Path(p).name for p in got) == ["a.mkv", "b.mkv"]


def test_save_suggests_the_name_and_cancel_returns_nothing(app, tmp_path):
    seen = []
    errors = _in_dialog(lambda d: (seen.append(d.selectedFiles()), d.accept()))
    assert file_picker.save_file(None, "Save", tmp_path / "new.mkv", FILTER) == str(tmp_path / "new.mkv")
    assert not errors and seen == [[str(tmp_path / "new.mkv")]]
    errors = _in_dialog(lambda d: d.reject())
    assert file_picker.save_file(None, "Save", tmp_path / "new.mkv", FILTER) == ""
    errors = _in_dialog(lambda d: d.reject())
    assert file_picker.open_file(None, "Open", tmp_path, FILTER) == "" and not errors


def test_a_folder_that_is_gone_opens_the_nearest_one(app, tmp_path):
    seen = []
    errors = _in_dialog(lambda d: (seen.append(d.directory().absolutePath()), d.reject()))
    file_picker.open_file(None, "Open", tmp_path / "gone" / "deeper", FILTER)
    assert not errors and seen == [str(tmp_path)]
