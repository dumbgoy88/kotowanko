"""The Lyrics video window: what it asks for a Japanese and for an English song."""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["KOTOWANKO_NO_MPV"] = "1"
pytest.importorskip("PySide6")

from PySide6.QtCore import QSettings  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from kotowanko.gui import lyric_video_dialog as D  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def dialog(app, tmp_path, monkeypatch):
    def make():
        dlg = D.LyricVideoDialog(settings=QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat))
        dlg.show()
        app.processEvents()
        return dlg
    for name in ("song.flac", "cover.png"):
        (tmp_path / name).write_bytes(b"x")
    asked = []
    monkeypatch.setattr(D.LyricVideoJob, "run", lambda self: (asked.append(self.req), self.failed.emit("x", True)))
    make.folder, make.asked = tmp_path, asked
    return make


def shown(dlg):
    return [code for code, cb in dlg.show_boxes.items() if cb.isVisible()]


def start(app, dlg, folder):
    dlg.song.setText(str(folder / "song.flac"))
    dlg.picture.setText(str(folder / "cover.png"))
    dlg.dest.setText(str(folder / "out.mp4"))
    dlg._start()
    for _ in range(200):
        app.processEvents()
        if dlg.job is None:
            break
        dlg.thread.wait(10)


def test_the_choices_follow_the_language(app, dialog):
    dlg = dialog()
    assert dlg.language.currentData() == "ja" and shown(dlg) == ["karaoke", "romaji", "en"]
    dlg.language.setCurrentIndex(dlg.language.findData("en"))
    dlg._language_chosen()
    app.processEvents()
    assert shown(dlg) == ["next"] and "an English song" in dlg.intro.text() and "romaji" not in dlg.intro.text()
    dlg.close()
    again = dialog()
    assert again.language.currentData() == "en"  # remembered
    again.close()


def test_pasted_lyrics_choose_the_language_until_the_user_does(app, dialog):
    dlg = dialog()
    dlg.lyrics.setPlainText("I know that you will never\nwalk with the rain")
    assert dlg.language.currentData() == "en"
    dlg.lyrics.setPlainText("夢を見ていた\n空へ飛んでいく")
    assert dlg.language.currentData() == "ja"
    dlg.language.setCurrentIndex(dlg.language.findData("en"))
    dlg._language_chosen()
    dlg.lyrics.setPlainText("夢を見ていた")
    assert dlg.language.currentData() == "en"
    dlg.close()


def test_what_is_sent_to_the_video(app, dialog, monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: pytest.fail("asked something"))
    dlg = dialog()
    start(app, dlg, dialog.folder)
    dlg.language.setCurrentIndex(dlg.language.findData("en"))
    dlg._language_chosen()
    start(app, dlg, dialog.folder)
    dlg.show_boxes["next"].setChecked(False)
    start(app, dlg, dialog.folder)
    assert [(r.language, r.lines) for r in dialog.asked] == [
        ("ja", ("karaoke", "romaji", "en")), ("en", ("karaoke", "next")), ("en", ("karaoke",))]
    dlg.close()
