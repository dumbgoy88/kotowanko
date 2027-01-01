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
    dlg.background.setText(str(folder / "cover.png"))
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


def test_from_the_editor_it_uses_the_edited_lines(app, dialog, tmp_path, monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: pytest.fail("asked something"))
    song, project = tmp_path / "song.flac", tmp_path / "edited.koto"
    dlg = D.LyricVideoDialog(settings=QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat),
                             edited=(song, project, "ja"))
    dlg.show()
    app.processEvents()
    assert not any(w.isVisible() for w in (dlg.song, dlg.language, dlg.lyrics, dlg.again, dlg.fix_btn))
    assert dlg.dest.text() == str(tmp_path / "song (lyrics).mp4")
    dlg._start()  # no picture: the song's own cover
    while dlg.job is not None:
        app.processEvents()
        dlg.thread and dlg.thread.wait(10)
    req = dialog.asked[-1]
    assert (req.audio, req.project, req.background, req.language) == (song, project, None, "ja")
    assert req.recognise == "if-needed" and req.lyrics_text is None and req.singer and req.translator is None
    dlg.close()


def test_the_singer_can_be_taken_out(app, dialog, monkeypatch):
    from kotowanko.services import variants
    dlg = dialog()
    assert not dlg.no_singer.isEnabled()  # no separation pack here
    dlg.close()
    monkeypatch.setattr(variants, "backing_separator", lambda: "roformer")
    dlg = dialog()
    dlg.song.setText(str(dialog.folder / "song.flac"))
    dlg._name_video()
    dlg.no_singer.setChecked(True)
    assert dlg.dest.text().endswith("song (sing along).mp4")  # does not replace the video with the singer
    dlg.no_singer.setChecked(False)
    assert dlg.dest.text().endswith("song (lyrics).mp4")
    dlg.dest.setText("mine.mp4")
    dlg.no_singer.setChecked(True)
    assert dlg.dest.text() == "mine.mp4"
    start(app, dlg, dialog.folder)
    assert not dialog.asked[-1].singer
    dlg.close()


def test_best_quality_is_offered_where_english_is_shown(app, dialog, monkeypatch):
    from types import SimpleNamespace

    from kotowanko.services import vote
    from kotowanko.translate import server
    models = [SimpleNamespace(kind="vote", id="best", label="Best quality", voters=["a", "b", "c"])]
    monkeypatch.setattr(server, "list_models", lambda *a: models)
    monkeypatch.setattr(vote, "voters", lambda m: (["a", "b", "c"], []))
    dlg = dialog()
    assert dlg.english.isVisible() and dlg.translator.count() == 2
    dlg.translator.setCurrentIndex(1)
    dlg.translator.activated.emit(1)
    assert "3 translators" in dlg.translator_note.text()
    start(app, dlg, dialog.folder)
    assert dialog.asked[-1].translator == "best"
    dlg.show_boxes["en"].setChecked(False)
    assert not dlg.english.isVisible()
    start(app, dlg, dialog.folder)
    assert dialog.asked[-1].translator is None
    dlg.close()
    again = dialog()
    assert again.translator.currentData()[0] == "best"  # remembered
    again.close()


def test_youtube_links(app, dialog, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from kotowanko.services import transcribe, youtube
    warned, opened = [], []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: warned.append(a[2]))
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: warned.append(a[2]))
    dlg = dialog()
    dlg.open_in_editor = lambda song, project: opened.append((song, project))
    dlg.song.setText(str(dialog.folder / "song.flac"))
    assert dlg.subtitles.isHidden()
    assert dlg.dest.text().endswith("song (lyrics).mp4")  # typed or dropped names count too
    dlg.song.setText("https://www.youtube.com/playlist?list=PL123")
    assert dlg.dest.text() == "" and "Kotowanko" in dlg.dest.placeholderText()
    dlg._start()
    assert not dialog.asked and "one YouTube video" in warned.pop()
    link = "https://youtu.be/abcDEF-_123"
    dlg.song.setText(link)
    dlg._fix()
    assert "Make the video once first" in warned.pop()
    dlg._start()
    while dlg.job is not None:
        app.processEvents()
        dlg.thread and dlg.thread.wait(10)
    req = dialog.asked[-1]
    assert (req.audio, req.background, req.dest) == (link, None, None) and not warned
    assert dlg.subtitles.isVisible() and req.subtitles
    dlg.subtitles.setChecked(False)
    got = youtube.folder() / "Rain [abcDEF-_123].mkv"
    got.parent.mkdir(parents=True)
    got.write_bytes(b"x")
    given = {"matched": 0.9, "estimated_lines": 1, "fine_timed": 2, "fine_timing_error": "", "unlisted": [
        {"start": 61.0, "end": 70.0, "heard": "ららら"}]}
    dlg._done(SimpleNamespace(aligned=given, uncertain=0, language="ja", lines=2, dest=got.with_name("Rain (lyrics) 2.mp4"),
                              elapsed_s=1, detail="fine", background="", timing_error="", song_file=got,
                              background_file=got, lyrics_note="The lyrics are from the subtitles."))
    said = dlg.status.text()
    assert "fine. The lyrics are from the subtitles. The subtitles: 90%" in said and "not in the subtitles (heard" in said
    assert dlg.song.text() == str(got) and dlg.dest.text().endswith("Rain (lyrics) 2.mp4") and not dlg.background.text()
    project = transcribe.default_project_path(got)
    project.parent.mkdir(parents=True)
    project.write_bytes(b"x")
    assert dlg.subtitles.isVisible()  # for the fetched file too
    dlg.song.setText(link)  # the same link again: its lyrics can be fixed without fetching anything
    dlg._fix()
    assert opened == [(got, project)]


def test_a_link_behind_the_song(app, dialog, monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: pytest.fail("asked something"))
    dlg = dialog()
    dlg.song.setText(str(dialog.folder / "song.flac"))
    dlg.background.setText("youtu.be/abcDEF-_123")
    dlg._start()
    while dlg.job is not None:
        app.processEvents()
        dlg.thread and dlg.thread.wait(10)
    assert dialog.asked[-1].background == "youtu.be/abcDEF-_123"
    assert dialog.asked[-1].dest == dialog.folder / "song (lyrics).mp4"
    dlg.close()
