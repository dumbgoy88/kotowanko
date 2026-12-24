"""The characters are asked about once per series before the first recognition, and then given to it (no network)."""
import os
import time

import pytest

from kotowanko import cli
from kotowanko.asr import presets
from kotowanko.services import cast_lookup as CL
from kotowanko.services import glossary as G
from kotowanko.services import pipeline
from kotowanko.services import transcribe as tsvc

from .conftest import needs_unidic
from .test_cast_lookup import CAST

SHOW = CL.Show(7, "Show", english="The Show", url="https://anilist.co/anime/7")


@pytest.fixture
def haas(monkeypatch):
    """Haas as the preset, whether or not its pack is installed here."""
    pid = next(p.id for p in presets.PRESETS.values() if p.engine == "haas")
    monkeypatch.setattr(presets, "default_preset", lambda *a, **k: pid)
    return pid


def cast_entry(source, role="MAIN", enabled=True):
    return G.Entry(source=source, target="X", kind="person", confidence="online", enabled=enabled, origin="online",
                   role=role)


@pytest.mark.parametrize("series, title", [("Show", "Show"), ("Show S2", "Show"), ("Show (2019)", "Show"),
                                           ("Show 2019 S2", "Show"), ("Show - Season 3", "Show"), ("2001", "2001"),
                                           ("ショー 第2期", "ショー"), ("S2", "S2")])
def test_search_title(series, title):
    assert CL.search_title(series) == title


def test_asked_until_answered():
    assert CL.should_ask("Show") and not CL.should_ask("") and not CL.should_ask("untitled")
    G.set_entry("Show", "ハル", "Haru")
    assert CL.should_ask("Show")  # your own names are no answer
    CL.decline("Show")
    assert not CL.should_ask("Show") and CL.should_ask("Other") and G.load("Show").get("ハル")
    CL.store_cast("Other", SHOW, [cast_entry("天王寺")], 1)
    assert not CL.should_ask("Other")


def test_series_to_ask(tmp_path, monkeypatch):
    def job(name, **kw):
        path = tmp_path / name
        path.write_bytes(b"x")
        return pipeline.SubtitleJob(media=path, project=tmp_path / f"{name}.koto", **kw)

    a1, a2, b = job("Show A - 01.mkv"), job("Show A - 02.mkv"), job("Show B - 01.mkv")
    assert pipeline.series_to_ask([a1, a2, b]) == ["Show A", "Show B"]
    assert pipeline.series_to_ask([job("Show C - 01.mkv", names="off"), job("Show C - 02.mkv", preset="lyrics")]) == []
    CL.decline("Show A")
    with monkeypatch.context() as m:
        m.setattr(pipeline, "_has_recognition", lambda project: project == b.project)
        assert pipeline.series_to_ask([a1, b]) == []  # answered; heard before
        b.recognise = "always"
        assert pipeline.series_to_ask([a1, b]) == ["Show B"]
    (tmp_path / "broken.koto").write_bytes(b"not a database")
    broken = pipeline.SubtitleJob(media=tmp_path / "Show D - 01.mkv", project=tmp_path / "broken.koto")
    assert pipeline.series_to_ask([broken]) == []  # the run reports it


def test_name_hints_follow_what_you_typed(haas):
    CL.store_cast("Show", SHOW, [cast_entry("天王寺"), cast_entry("テンノウジ"), cast_entry("ガク", role=""),
                                 cast_entry("桜木", enabled=False)], 3)
    assert pipeline.with_name_hints("ユウキ、天王寺", "Show", haas) == "ユウキ 天王寺 テンノウジ"
    assert pipeline.with_name_hints(None, "Other", haas) is None
    assert pipeline.with_name_hints("ユウキ", "Show", "lyrics") == "ユウキ"


def test_cli_tip_and_hints(haas, monkeypatch, tmp_path, capsys):
    media = tmp_path / "Show - 01.mkv"
    media.write_bytes(b"x")
    seen = []

    def transcribe(req, *a):
        seen.append(req.hotwords)
        raise RuntimeError("far enough")

    monkeypatch.setattr(tsvc, "transcribe", transcribe)
    monkeypatch.setattr(CL, "_post", lambda *a: pytest.fail("the network was used"))
    cmd = ["transcribe", str(media), "--preset", haas, "--hotwords", "ユウキ"]
    cli.main(cmd)
    assert 'names lookup --series "Show"' in capsys.readouterr().err and seen == ["ユウキ"]
    assert cli.main(["names", "lookup", "--series", "Show", "--never"]) == 0
    cli.main(cmd)
    assert "tip:" not in capsys.readouterr().err
    CL.store_cast("Show", SHOW, [cast_entry("天王寺")], 1)
    cli.main(cmd)
    cli.main([*cmd, "--names", "off"])
    assert seen == ["ユウキ", "ユウキ", "ユウキ 天王寺", "ユウキ"]


# --- the dialog ----------------------------------------------------------------------------------

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication, QDialog  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait(app, cond, seconds=10):
    end = time.monotonic() + seconds
    while not cond():
        assert time.monotonic() < end, "nothing happened"
        app.processEvents()
        time.sleep(0.005)


@pytest.fixture
def dialog(app):
    from kotowanko.gui.cast_dialog import CastDialog
    d = CastDialog("Show S2", first_time=True)
    d.show()
    yield d
    d.deleteLater()


@needs_unidic
def test_dialog_search_and_use(app, dialog, monkeypatch):
    asked = []
    monkeypatch.setattr(CL, "search", lambda title: asked.append(title) or [CL.Show(6, "Wrong"), SHOW])
    monkeypatch.setattr(CL, "characters", lambda show_id, max_pages=6: (SHOW, CAST) if show_id == 7 else None)
    assert dialog.title.text() == "Show" and not dialog.use_btn.isEnabled()
    dialog.search_btn.click()
    wait(app, lambda: not dialog.busy)
    assert asked == ["Show"] and dialog.list.count() == 2 and dialog.use_btn.isEnabled()
    dialog.list.setCurrentRow(1)
    dialog.use_btn.click()
    wait(app, lambda: not dialog.isVisible())
    assert dialog.result() == QDialog.Accepted and "The Show" in dialog.added
    assert G.load("Show S2").get("ハル").origin == "online" and not CL.should_ask("Show S2")


def test_no_is_remembered_and_sends_nothing(app, dialog, monkeypatch):
    monkeypatch.setattr(CL, "_post", lambda *a: pytest.fail("the network was used"))
    dialog.no_btn.click()
    assert not CL.should_ask("Show S2") and not G.load("Show S2").entries


def test_no_match_then_no(app, dialog, monkeypatch):
    monkeypatch.setattr(CL, "search", lambda title: [])
    dialog.search_btn.click()
    wait(app, lambda: not dialog.busy)
    assert "No match" in dialog.status.text() and not dialog.use_btn.isEnabled()
    dialog.reject()
    assert not CL.should_ask("Show S2")


def test_offline_is_not_a_no(app, dialog, monkeypatch):
    def search(title):
        raise CL.LookupError_("could not reach AniList: offline")
    monkeypatch.setattr(CL, "search", search)
    dialog.search_btn.click()
    wait(app, lambda: not dialog.busy)
    assert dialog.status.text() == "could not reach AniList: offline"
    dialog.no_btn.click()
    assert CL.should_ask("Show S2")  # asked again next time


def test_closed_while_fetching_saves_nothing(app, dialog, monkeypatch):
    import threading
    go, over = threading.Event(), threading.Event()

    def characters(show_id, max_pages=6):
        go.wait(10)
        over.set()
        return SHOW, []
    monkeypatch.setattr(CL, "search", lambda title: [SHOW])
    monkeypatch.setattr(CL, "characters", characters)
    dialog.search_btn.click()
    wait(app, lambda: not dialog.busy)
    dialog.use_btn.click()
    dialog.reject()
    go.set()
    wait(app, over.is_set)
    for _ in range(20):
        app.processEvents()
        time.sleep(0.005)
    assert not G.load("Show S2").online and not CL.should_ask("Show S2")


def test_recognise_asks_first_and_passes_the_names(app, haas, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from kotowanko.gui import cast_dialog, editor_recognition
    from kotowanko.gui.main_window import MainWindow
    from PySide6.QtCore import QSettings
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / "qs"))
    monkeypatch.setattr("PySide6.QtWidgets.QMessageBox.warning", lambda *a, **k: pytest.fail(str(a[2:])))
    asked = []

    def answer(self):
        asked.append(self.series)
        CL.store_cast(self.series, SHOW, [cast_entry("天王寺")], 1)
    monkeypatch.setattr(cast_dialog.CastDialog, "exec", answer)
    w = MainWindow()
    t = w.transcribe
    if t.preset_combo.findData(haas) < 0:
        t.preset_combo.addItem("Haas", haas)
    t.preset_combo.setCurrentIndex(t.preset_combo.findData(haas))
    t.info = SimpleNamespace(path=tmp_path / "Show - 01.mkv")
    reqs = []
    monkeypatch.setattr(t, "_run_job", lambda job, puppy: reqs.append(job.req))
    monkeypatch.setattr(editor_recognition, "TranscribeJob", lambda req: SimpleNamespace(req=req))
    t.start_transcription()
    t.start_transcription()
    assert asked == ["Show"] and [r.hotwords for r in reqs] == ["天王寺", "天王寺"]
    w.close()


def test_one_step_asks_once_for_all_episodes(app, haas, tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings

    from kotowanko.gui import cast_dialog, home_page
    asked = []
    monkeypatch.setattr(cast_dialog.CastDialog, "exec", lambda self: (asked.append(self.series), CL.decline(self.series)))

    class Stop(Exception):
        pass

    def job(*a):
        raise Stop
    monkeypatch.setattr(home_page, "SubtitleBatchJob", job)
    h = home_page.HomePage(lambda: None, lambda p: None, settings=QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat))
    files = [tmp_path / f"Show - 0{i}.mkv" for i in (1, 2, 3)]
    for _ in range(2):
        with pytest.raises(Stop):
            h.run(files, {"languages": ("en",)})
    assert asked == ["Show"]
