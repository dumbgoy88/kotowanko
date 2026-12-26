"""Editor page: what is visible, what can be pressed, and work that must not reach the wrong project."""
import os
import threading

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["KOTOWANKO_NO_MPV"] = "1"

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, QSettings, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from kotowanko.project.store import Project  # noqa: E402

from .conftest import make_offset_media, needs_ffmpeg  # noqa: E402
from .test_store import _seed  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def page(app, tmp_path, monkeypatch):
    # an unexpected dialog would block the run for ever: answer questions, turn warnings into failures
    monkeypatch.setattr("PySide6.QtWidgets.QMessageBox.question", lambda *a, **k: QMessageBox.Yes)
    monkeypatch.setattr("PySide6.QtWidgets.QMessageBox.warning", lambda *a, **k: pytest.fail(str(a[2:])))
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / "qs"))
    from kotowanko.gui.main_window import MainWindow
    w = MainWindow()
    w.resize(1280, 800)
    w.show()
    yield w
    w.close()


def _project(tmp_path, media, n):
    path = tmp_path / f"ep{n}.koto"
    with Project.create(path) as p:
        _seed(p, 3)
        p.db.execute("UPDATE sources SET path=?", (str(media),))
        if not n:
            p.db.execute("DELETE FROM segments")
    return path


@needs_ffmpeg
def test_setup_opens_only_for_media_without_lines(page, tmp_path):
    media = make_offset_media(tmp_path, "mkv")
    t = page.transcribe
    page.open_path(_project(tmp_path, media, 0))
    assert t.model.rowCount() == 0 and t.setup_bar.isVisible()
    page.open_path(_project(tmp_path, media, 3))
    assert t.model.rowCount() == 3 and not t.setup_bar.isVisible()
    t.setup_btn.click()
    assert t.setup_bar.isVisible()
    t.exportbar_btn.click()  # one strip at a time
    assert t.export_bar.isVisible() and not t.setup_bar.isVisible()
    assert page.width() == 1280  # the controls no longer force a wide window


def test_text_project_hides_the_player(page, tmp_path):
    from kotowanko.services import importer
    src = tmp_path / "a.ja.srt"
    src.write_text("1\n00:00:01,000 --> 00:00:02,000\nはい\n", encoding="utf-8")
    page.open_path(importer.import_file(src, project=tmp_path / "a.koto").project)
    t = page.transcribe
    assert t.model.rowCount() == 1 and not t.video_pane.isVisible()
    assert not t.setup_btn.isEnabled() and t.translate_btn.isEnabled()


def test_theme_switches_back(page):
    s = page.settings_page
    light = page.colors["window"]
    s.theme.setCurrentIndex(s.theme.findData("dark"))
    assert page.colors["window"] != light
    s.theme.setCurrentIndex(s.theme.findData("light"))
    assert page.colors["window"] == light


@pytest.fixture
def text(page, tmp_path):
    """A text project of three lines, opened."""
    from kotowanko.services import importer
    src = tmp_path / "t.ja.srt"
    src.write_text("".join(f"{i}\n00:00:0{i},000 --> 00:00:0{i},900\nはい{i}\n\n" for i in (1, 2, 3)), encoding="utf-8")
    page.open_path(importer.import_file(src, project=tmp_path / "t.koto").project)
    return page.transcribe


def test_a_busy_line_does_not_move_the_editors(page, text):
    ids = [s.id for s in text.model.segs]
    heavy = [{"text": f"候補{k}", "engine": "x"} for k in range(9)]
    seg = text.model.segs[1]
    seg.formatting["candidates"] = heavy
    seg.flags.append({"code": "x", "detail": "long " * 60})
    seg.translations["en"] = {"text": "Yes", "state": "machine", "problems": ["p " * 80, "q"]}
    QApplication.processEvents()

    def places():
        QTest.qWait(30)
        return [w.mapTo(page, QPoint(0, 0)).y() for w in (text.editor, text.en_editor)]
    text.table.selectRow(0)
    plain = places()
    text.table.selectRow(1)
    assert "候補8" in text.flags_label.text() and places() == plain
    assert ids


def test_nothing_opens_over_a_running_job(page, text, tmp_path):
    from kotowanko.gui.jobs import FunctionJob
    go = threading.Event()
    path = text.project_path
    text._run_job(FunctionJob(lambda progress, cancel: go.wait(10), lambda r: "done"), "listen")
    assert text.running and text.job_bar.isVisible()
    assert text.open_project(tmp_path / "other.koto") is False and text.open_media(tmp_path / "x.mkv") is False
    text.choose_media()  # Ctrl+O: returns without a dialog
    assert text.project_path == path
    go.set()
    for _ in range(100):
        if text.running:
            QTest.qWait(50)
    assert not text.running and not text.job_bar.isVisible() and text.model.rowCount() == 3


def test_translate_this_line_needs_a_line(page, text, monkeypatch):
    ran = []
    monkeypatch.setattr(text, "_run_job", lambda *a: ran.append(a))
    text.current = None
    text.start_translation(only_current=True)
    assert not ran


def test_undoing_a_split_stays_near_the_line(page, text):
    text.table.selectRow(1)
    text.timeline.set_playhead(2.45)
    text.split_current()
    assert text.model.rowCount() == 4
    text.table.selectRow(2)  # the half that undo removes
    text.undo()
    assert text.model.rowCount() == 3 and text.current is not None and text.table.currentIndex().row() == 2


def test_delayed_work_is_dropped_with_its_project(page, text):
    ran = []
    text._later(20, lambda: ran.append("old"))
    text.open_project(text.project_path)
    text._later(20, lambda: ran.append("new"))
    QTest.qWait(80)
    assert ran == ["new"]


def test_using_an_alternative_refreshes_the_line(page, text):
    text.en_editor.setPlainText("Yes")
    text.commit_edit(advance=False)
    text.current.formatting["candidates"] = [{"text": "灰", "engine": "x"}]
    text.use_candidate(0)
    assert text.current.text_ja == "灰" and "edited" in text.seg_label.text() and "stale" in text.en_label.text()
    text.editor.setPlainText("灰だ")  # an English edit still being typed is saved with the Japanese one
    text.en_editor.setPlainText("Ash")
    text.commit_edit(advance=False)
    assert text.current.translations["en"]["text"] == "Ash" and text.en_editor.toPlainText() == "Ash"


def test_what_can_be_pressed_without_media(page, text, monkeypatch):
    ran = []
    monkeypatch.setattr(text, "_run_job", lambda *a: ran.append(a))
    for key in (Qt.Key_H, Qt.Key_L, Qt.Key_Space):
        QTest.keyClick(text.table, key)
    assert not ran and not text.loop_btn.isChecked()
    assert not text.preview_btn.isEnabled() and not text.replay_btn.isEnabled()
    assert text.merge_act.isEnabled() and not text.revert_act.isEnabled()  # imported: never heard
    text.table.selectRow(2)
    assert not text.merge_act.isEnabled()


def test_translator_can_be_unloaded_with_no_lines(page, text):
    from types import SimpleNamespace
    text.model.set_segments([])
    text.tr_session = SimpleNamespace(endpoint="x", idle_timeout=None, close=lambda: None)
    text._load_editor(None)
    assert text.translate_btn.isEnabled() and text.tr_unload_act.isEnabled()
    assert not text.tr_missing_act.isEnabled()


def test_export_strip_closes_with_the_project(page, text):
    text.exportbar_btn.click()
    assert text.export_bar.isVisible()
    text.open_project(text.project_path)
    assert not text.export_bar.isVisible()


def test_an_old_waveform_cannot_come_back(app):
    from kotowanko.gui.timeline import Timeline
    t = Timeline()
    go, before = threading.Event(), set(threading.enumerate())
    t.load_waveform(lambda: go.wait(5) and "/nonexistent")
    loader, = set(threading.enumerate()) - before
    old = t._load
    t.clear_waveform()
    t._set_peaks(old, [0.5])
    assert t.peaks is None and t.note == ""
    go.set()
    loader.join(5)  # it holds the widget: ending later, it took it away while the next test restyled every widget


def test_closing_right_after_a_review_jump(app, tmp_path):
    from kotowanko.gui.main_window import MainWindow
    w = MainWindow()
    page = w.transcribe
    page._nap_later(20)
    page._later(20, lambda: pytest.fail("ran after closing"))
    w.close()
    w.deleteLater()  # as Qt does it: destroying it at once left the application's event filters dangling
    QTest.qWait(60)


def test_readings(page, text):
    from types import SimpleNamespace as S
    seg = lambda t, locks=(), romaji=None: S(text_ja=t, locks=locks, romaji=romaji, romaji_stale=False,  # noqa: E731
                                             reading_overrides={})
    assert text._romaji_for(seg("are my friend.")) == ""
    assert text._romaji_for(seg("ﾊｲ", ("romaji",), "hai")) == "🔒 hai"
    assert text._romaji_for(seg("ﾊｲ", (), "hai")) == "hai"


def test_best_quality_is_offered_only_when_translators_can_vote(page, text, monkeypatch, tmp_path):
    from kotowanko.translate.server import TranslatorModel, add_model
    menu = text.translate_btn.menu()
    menu.aboutToShow.emit()
    assert not text.best_act.isVisible()
    for vid in "abc":
        add_model(TranslatorModel(vid, "endpoint", "json-batch", url="http://127.0.0.1:9", label=vid.upper()))
    add_model(TranslatorModel("best", "vote", "vote", voters=["a", "b", "c", "gone"]))
    menu.aboutToShow.emit()
    assert text.best_act.isVisible()
    ran, asked = [], []
    monkeypatch.setattr(text, "_run_job", lambda job, *a: ran.append(job))
    monkeypatch.setattr("PySide6.QtWidgets.QMessageBox.question",
                        lambda *a, **k: asked.append(a[2]) or QMessageBox.No)
    text.best_act.trigger()
    assert "• A\n• B\n• C" in asked[0] and "gone: not configured" in asked[0] and not ran
    monkeypatch.setattr("PySide6.QtWidgets.QMessageBox.question", lambda *a, **k: QMessageBox.Yes)
    text.best_act.trigger()
    job, = ran
    assert job.session.model.id == "best" and job.req.force and job.req.segment_ids is None


def test_a_vote_is_not_offered_for_polishing(page, text):
    from kotowanko.gui.review_dialog import ReviewDialog
    from kotowanko.translate.server import TranslatorModel, add_model
    add_model(TranslatorModel("best", "vote", "vote", voters=["a", "b", "c"], label="Best"))
    dlg = ReviewDialog(text, "polish", 0)
    assert not any("Best" in dlg.who.itemText(i) for i in range(dlg.who.count()))
    dlg.deleteLater()


@needs_ffmpeg
def test_karaoke_video_uses_the_lines_and_shows_what_it_changed(page, tmp_path, monkeypatch):
    """Export → Karaoke video…: the window gets this song and project, may write to it, and the editor shows that."""
    from types import SimpleNamespace

    from kotowanko.gui import lyric_video_dialog as D
    media = make_offset_media(tmp_path, "mkv")
    t = page.transcribe
    page.open_path(_project(tmp_path, media, 3))
    seen = []

    class Window:
        def __init__(self, parent, open_in_editor, settings, edited):
            seen.append(edited)
            self.result = SimpleNamespace(dest=tmp_path / "song (lyrics).mp4", detail="fine")

        def exec(self):
            assert t.project is None  # the editor does not hold the file meanwhile
            with Project.open(t.project_path) as p, p.edit("Translate") as g:
                seg = p.segments()[1]
                before = seg.snapshot()
                seg.translations["en"] = {"text": "Under the rain", "state": "machine", "stale": False}
                g.update(seg, before)
    monkeypatch.setattr(D, "LyricVideoDialog", Window)
    t.table.selectRow(1)
    t.exportbar_btn.click()
    assert t.karaoke_btn.isVisible() and t.karaoke_btn.isEnabled()
    t.karaoke_btn.click()
    assert seen == [(media, t.project_path, "ja")]
    assert t.project is not None and t.current is t.model.segs[1]
    assert t.en_editor.toPlainText() == "Under the rain"
