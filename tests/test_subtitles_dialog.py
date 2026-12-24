"""Make subtitles asks what to make: the window's choices are what the queue gets."""
import os
import threading
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["KOTOWANKO_NO_MPV"] = "1"

pytest.importorskip("PySide6")

from PySide6.QtCore import QSettings  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog  # noqa: E402

from kotowanko.gui import home_page, jobs, subtitles_dialog  # noqa: E402
from kotowanko.gui.subtitles_dialog import SubtitlesDialog  # noqa: E402
from kotowanko.services import pipeline, queue  # noqa: E402
from kotowanko.services import translate as trsvc  # noqa: E402
from kotowanko.translate import server  # noqa: E402
from kotowanko.translate.server import TranslatorModel, add_model  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def ask(app, tmp_path, monkeypatch):
    """Two episodes, three local translators that can vote, and Claude installed."""
    monkeypatch.setattr(subtitles_dialog, "available", lambda: {"claude": "/bin/claude", "codex": None})
    for vid in ("a", "b", "c"):
        add_model(TranslatorModel(vid, "endpoint", "json-batch", url="http://127.0.0.1:1", label=vid.upper()))
    add_model(TranslatorModel("best", "vote", "vote", voters=["a", "b", "c"], label="Best quality"))
    files = [tmp_path / f"Show - 0{n}.mkv" for n in (1, 2)]
    for f in files:
        f.write_bytes(f.name.encode())
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat)
    return lambda: SubtitlesDialog(files, settings), files


def pick(combo, text):
    combo.setCurrentIndex(next(i for i in range(combo.count()) if combo.itemText(i).startswith(text)))


def test_defaults_choices_and_what_is_remembered(ask):
    open_, files = ask
    d = open_()
    assert d.options() == {"languages": ("en",), "overwrite": False, "recognise": "if-needed", "model": None,
                           "retranslate": False, "review": "", "review_model": None}
    assert d.chosen_files() == files and d.start_btn.isEnabled()
    assert list(d.cast_rows) == ["Show"] and "not looked up" in d.cast_rows["Show"].text()
    d.lang_boxes["ja"].setChecked(True)
    pick(d.translator, "Best quality")
    pick(d.polish, "B")
    assert (d.options()["model"], d.options()["review"], d.options()["languages"]) == ("best", "local:b", ("en", "ja"))
    d._accept()
    again = open_()
    assert again.options() == d.options()
    for cb in again.lang_boxes.values():
        cb.setChecked(False)
    assert not again.start_btn.isEnabled()
    again.lang_boxes["ja"].setChecked(True)  # no English: nothing to translate or polish
    assert again.options() == {"languages": ("ja",), "overwrite": False, "recognise": "if-needed"}
    assert again.start_btn.isEnabled() and not again.translator.isEnabled()


def test_sending_lines_needs_the_tick_every_time(ask):
    open_, _ = ask
    d = open_()
    pick(d.polish, "Claude")
    assert "Anthropic" in d.polish_note.text() and not d.start_btn.isEnabled()
    d.consent.setChecked(True)
    assert d.start_btn.isEnabled() and d.options()["review"] == "claude" and d.options()["review_model"] == "opus"
    d._accept()
    d = open_()
    assert d.options()["review"] == "claude" and not d.consent.isChecked() and not d.start_btn.isEnabled()
    d.lang_boxes["en"].setChecked(False)
    d.lang_boxes["ja"].setChecked(True)
    assert d.start_btn.isEnabled() and "review" not in d.options()


def test_existing_files_are_left_out_unless_replaced(ask):
    open_, files = ask
    pipeline.subtitle_path(files[0], "en").write_text("mine")
    d = open_()
    assert d.form.isRowVisible(d.replace_row) and d.chosen_files() == files[1:] and "left out" in d.replace_note.text()
    pipeline.subtitle_path(files[1], "en").write_text("mine")
    d = open_()
    assert not d.chosen_files() and not d.start_btn.isEnabled()
    d.replace_cb.setChecked(True)
    assert d.chosen_files() == files and d.options()["overwrite"] and d.start_btn.isEnabled()
    d._accept()
    assert not open_().replace_cb.isChecked()  # asked every time


def test_a_better_translator_redoes_episodes_done_before(ask, monkeypatch):
    open_, files = ask
    monkeypatch.setattr(SubtitlesDialog, "_recognised", staticmethod(lambda f: f == files[0]))
    d = open_()
    assert not d.options()["retranslate"]
    pick(d.translator, "Best quality")
    assert d.options()["retranslate"] and d.options()["recognise"] == "if-needed"
    pick(d.translator, "Normal")
    assert not d.options()["retranslate"]
    pick(d.again, "Listen")
    d._again_chosen()
    pick(d.translator, "Best quality")  # your own choice stays
    assert d.options()["recognise"] == "always" and d.options()["retranslate"]


def test_too_few_translators_cannot_be_chosen(ask):
    open_, _ = ask
    add_model(TranslatorModel("best", "vote", "vote", voters=["a", "b", "gone"], label="Best quality"))
    d = open_()
    assert "only 2 of 3" in d.translator.itemText(1) and not d.translator.model().item(1).isEnabled()
    job = pipeline.SubtitleJob(Path("x.mkv"))
    with pytest.raises(RuntimeError, match="gone"):
        pipeline.preflight(job, "best")


def test_home_runs_what_was_chosen(ask, monkeypatch):
    open_, files = ask
    got = []
    monkeypatch.setattr(home_page.file_picker, "open_files", lambda *a: [str(f) for f in files])
    monkeypatch.setattr(SubtitlesDialog, "exec", lambda self: pick(self.translator, "Best") or QDialog.Accepted)
    monkeypatch.setattr(home_page.HomePage, "run", lambda self, *a: got.append(a))
    h = home_page.HomePage(lambda: None, lambda p: None, settings=open_().settings)
    h.choose_and_run()
    monkeypatch.setattr(SubtitlesDialog, "exec", lambda self: QDialog.Rejected)
    h.choose_and_run()
    assert [(f, o["model"]) for f, o in got] == [(files, "best")]


def test_the_batch_gets_translator_and_retranslate_and_retries_a_failure(ask, monkeypatch, tmp_path):
    _, files = ask
    seen, broken = [], [True]
    monkeypatch.setattr(pipeline, "preflight", lambda job, model=None: None)
    monkeypatch.setattr(pipeline, "recognise", lambda *a: None)
    monkeypatch.setattr(pipeline, "refine_names", lambda *a: False)

    def translate(req, progress, cancel, session):
        seen.append((session.model.id, req.force))
        raise RuntimeError("stop here")
    monkeypatch.setattr(trsvc, "translate_project", translate)
    opts = {"languages": ("en",), "model": "best", "retranslate": True, "second_listen": False, "consensus": False,
            "theme_songs": False}
    failures = []
    for _ in range(2):  # picking a failed file again tries again
        job = jobs.SubtitleBatchJob(files[:1], opts)
        job.file_failed.connect(lambda path, msg: failures.append(msg))
        job.run()
    assert seen == [("best", True)] * 2 and failures == ["stop here"] * 2
