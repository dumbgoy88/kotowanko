"""Offscreen GUI smoke test: open a project, edit with the editor, undo, export."""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["KOTOWANKO_NO_MPV"] = "1"

pytest.importorskip("PySide6")

from PySide6.QtCore import QSettings, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from kotowanko.formats.srt import parse_srt  # noqa: E402
from kotowanko.project.store import Project  # noqa: E402
from kotowanko.services import export as export_svc  # noqa: E402

from .conftest import make_offset_media, needs_ffmpeg  # noqa: E402
from .test_store import _seed  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@needs_ffmpeg
def test_open_edit_undo_export(app, tmp_path, monkeypatch):
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / "qs"))
    media = make_offset_media(tmp_path, "mkv")
    proj_path = tmp_path / "ep.koto"
    with Project.create(proj_path) as p:
        ids = _seed(p, 3)
        p.db.execute("UPDATE sources SET path=?", (str(media),))
    from kotowanko.gui.main_window import MainWindow
    w = MainWindow()
    w.show()
    w.open_path(proj_path)
    t = w.transcribe
    assert t.model.rowCount() == 3
    t.table.selectRow(1)
    app.processEvents()
    assert t.editor.toPlainText() == "生1"
    # single-key shortcuts must not fire while typing in the editor (IME safety)
    t.editor.setFocus()
    t.editor.selectAll()
    QTest.keyClicks(t.editor, "aj")
    assert t.table.currentIndex().row() == 1
    t.editor.setPlainText("現金で払う")
    QTest.keyClick(t.editor, Qt.Key_Return, Qt.ControlModifier)  # save + advance
    app.processEvents()
    assert t.table.currentIndex().row() == 2
    with Project.open(proj_path) as p:
        assert p.get_segment(ids[1]).text_ja == "現金で払う"
    # A in the list approves and advances; J goes back
    t.table.setFocus()
    QTest.keyClick(t.table, Qt.Key_J)
    QTest.keyClick(t.table, Qt.Key_A)
    with Project.open(proj_path) as p:
        assert p.get_segment(ids[1]).review_state == "approved"
    t.undo()
    t.undo()
    with Project.open(proj_path) as p:
        assert p.get_segment(ids[1]).text_ja == "生1"
    dest = tmp_path / "out.ja.srt"
    monkeypatch.setattr("kotowanko.gui.main_window.QFileDialog.getSaveFileName",
                        lambda *a, **k: (str(dest), ""))
    t.export("srt")
    assert [e.text for e in parse_srt(dest.read_text(encoding="utf-8"))] == ["生0", "生1", "生2"]
    w.close()
    _ = export_svc
