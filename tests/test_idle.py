"""Idle shutdown tests with synthetic translations and isolated Qt settings."""
import json
import threading
import time
from contextlib import closing
from types import SimpleNamespace

import pytest

from kotowanko import paths
from kotowanko.services import translate as svc
from kotowanko.services.importer import import_text
from kotowanko.translate import server
from kotowanko.translate.providers import Result


@pytest.mark.parametrize("cfg, expected", [
    ({}, 10800), ({"idle_hours": 1.5}, 5400), ({"idle_hours": 0}, None),
    ({"idle_hours": -1}, None), ({"idle_hours": "abc"}, 10800), ({"idle_hours": None}, 10800),
])
def test_idle_seconds(cfg, expected):
    assert paths.idle_seconds(cfg) == expected
    paths.save_config(cfg)
    assert paths.idle_seconds(paths.load_config()) == expected
    assert paths.idle_seconds() == expected


class FakeServer:
    def __init__(self, model, device):
        self.info = {}
        self.running = False
        self.stops = 0

    def start(self):
        self.running = True
        return SimpleNamespace(models=lambda: ["x"])

    def alive(self):
        return self.running

    def stop(self):
        self.running = False
        self.stops += 1


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setattr(svc, "ManagedServer", FakeServer)
    return server.TranslatorModel("fake", "gguf", "json-batch")


@pytest.fixture
def session(model):
    with closing(svc.TranslationSession(model, idle_timeout=60)) as s:
        yield s


def test_idle_unload_and_reload(model):
    paths.save_config({"idle_hours": 0.5})
    messages = []
    with closing(svc.TranslationSession(model, on_unload=messages.append)) as s:
        first = s.ensure()
        original = s.server
        start = s.last_used
        assert not s.unload_if_idle(now=start + 1799)
        assert s.loaded and not messages
        assert s.unload_if_idle(now=start + 1801)
        assert not s.unload_if_idle(now=start + 1802)
        assert original.stops == 1 and not s.loaded
        assert len(messages) == 1 and messages[0].strip()
        assert s.ensure() is not first
        assert s.server is not original and s.loaded


def test_busy_restarts_clock(session, monkeypatch):
    now = 0
    monkeypatch.setattr(svc, "time", SimpleNamespace(monotonic=lambda: now))
    session.ensure()
    session.begin()
    with session.using():
        now = 100
        assert not session.unload_if_idle()
    now = 200
    assert not session.unload_if_idle()
    session.end()
    assert not session.unload_if_idle(now=259)
    assert session.unload_if_idle(now=261)


@pytest.mark.parametrize("timeout", [None, 0])
def test_disabled_timeout(model, timeout):
    with closing(svc.TranslationSession(model, idle_timeout=timeout)) as s:
        s.ensure()
        assert not s.unload_if_idle(now=s.last_used + 1e6)
        assert s.loaded and s._watchdog is None


def test_close_stops_watchdog_and_server(session):
    session.ensure()
    thread, original = session._watchdog, session.server
    assert thread.is_alive()
    session.close()
    thread.join(2)
    assert not thread.is_alive()
    assert original.stops == 1 and not original.alive()


def test_watchdog_unloads(model):
    unloaded = threading.Event()
    with closing(svc.TranslationSession(model, idle_timeout=0.05,
                                        on_unload=lambda msg: unloaded.set())) as s:
        s.ensure()
        original = s.server
        assert unloaded.wait(3)
        assert original.stops == 1 and not s.loaded


def test_external_endpoint(monkeypatch):
    model = server.TranslatorModel("x", "endpoint", "json-batch")
    stopped = []
    endpoint = SimpleNamespace(models=lambda: ["x"], stop=lambda: stopped.append(True))
    monkeypatch.setattr(svc, "endpoint_for", lambda model: endpoint)
    with closing(svc.TranslationSession(model, idle_timeout=1)) as s:
        assert s.ensure() is endpoint
        assert s.server is None and s._watchdog is None
        assert not s.unload_if_idle(now=s.last_used + 10)
        assert s.endpoint is endpoint
    assert not stopped


@pytest.mark.parametrize("fail", [False, True])
def test_translate_project_busy(session, monkeypatch, fail):
    def translate(items, *args):
        assert session.loaded
        assert not session.unload_if_idle(now=session.last_used + 100)
        if fail:
            raise RuntimeError("fake translation failure")
        return [Result(item.id, "Hello", [], 1) for item in items]

    monkeypatch.setattr(svc, "make_translator", lambda *a, **kw: SimpleNamespace(translate=translate))
    req = svc.TranslateRequest(import_text("こんにちは").project)
    if fail:
        with pytest.raises(RuntimeError, match="fake translation failure"):
            svc.translate_project(req, session=session)
    else:
        assert svc.translate_project(req, session=session).translated == 1
    assert session.unload_if_idle(now=session.last_used + 100)


def test_child_survives_spawning_thread():
    children = []

    def launch():
        children.append(server._spawn(["sleep", "30"], preexec_fn=server._die_with_parent))

    thread = threading.Thread(target=launch)
    thread.start()
    thread.join()
    proc, = children
    try:
        time.sleep(0.5)
        assert proc.poll() is None
    finally:
        proc.kill()
        proc.wait()


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("KOTOWANKO_NO_MPV", "1")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture
def watcher(app):
    from kotowanko.gui.idle import IdleWatcher
    state = SimpleNamespace(now=0, busy=False, calls=[])
    idle = IdleWatcher(app, 10, lambda: state.busy, lambda: state.calls.append(state.now),
                       period_ms=600_000, clock=lambda: state.now)
    yield idle, state
    idle.timer.stop()
    app.removeEventFilter(idle)
    idle.deleteLater()


def test_idle_timer(watcher):
    idle, state = watcher
    state.now = 9
    assert not idle.check() and not state.calls and idle.timer.isActive()
    state.now = 11
    assert idle.check() and state.calls == [11]
    assert not idle.timer.isActive()


def test_idle_check_only_fires_once(watcher):
    idle, state = watcher
    state.now = 11
    idle.check()
    idle.check()
    assert state.calls == [11]


def test_busy_and_disabled_watcher(watcher):
    idle, state = watcher
    state.busy = True
    state.now = 20
    assert not idle.check() and idle.last_activity == 20
    state.busy = False
    state.now = 29
    assert not idle.check()
    idle.limit = None
    state.now = 1000
    assert not idle.check() and not state.calls


def test_input_resets_idle_clock(app, watcher):
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QKeyEvent, QMouseEvent
    from PySide6.QtWidgets import QWidget
    idle, state = watcher
    widget = QWidget()
    state.now = 8
    app.sendEvent(widget, QKeyEvent(QEvent.KeyPress, Qt.Key_A, Qt.NoModifier))
    assert idle.last_activity == 8
    state.now = 16
    app.sendEvent(widget, QMouseEvent(QEvent.MouseButtonPress, QPointF(), QPointF(),
                                      Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
    assert idle.last_activity == 16
    state.now = 25
    assert not idle.check() and not state.calls


@pytest.fixture
def gui(app, monkeypatch):
    from PySide6.QtCore import QSettings
    from kotowanko.gui import main_window
    # Explicit filenames avoid Qt's cached, process-wide XDG paths.
    filename = str(paths.config_dir() / "test.ini")
    monkeypatch.setattr(main_window, "QSettings", lambda *args: QSettings(filename, QSettings.IniFormat))
    return main_window


def test_idle_quit_and_restart(gui, app):
    paths.save_config({"idle_hours": 1.5})
    windows = []
    try:
        first = gui.MainWindow()
        windows.append(first)
        first.show()
        assert first.isVisible() and first.idle.limit == 5400
        assert not first._in_use()
        first._idle_quit()
        assert not first.isVisible()
        assert first.settings.value("closed_idle", False, type=bool)
        second = gui.MainWindow()
        windows.append(second)
        assert not second.settings.contains("closed_idle")
    finally:
        for window in windows:
            window.idle.timer.stop()
            app.removeEventFilter(window.idle)
            window.idle.deleteLater()
            if window.isVisible() or window is windows[-1]:
                window.close()
            window.deleteLater()


def test_save_idle_preserves_user_config(gui):
    user = {"cpu_threads": 4, "custom": {"keep": True}}
    paths.save_config(user)
    page = gui.SettingsPage(gui.QSettings())
    page.idle.setValue(2.5)
    page._save_idle()
    assert json.loads(paths.config_path().read_text()) == {**user, "idle_hours": 2.5}


@pytest.mark.parametrize("value", ["abc", None])
def test_settings_invalid_idle_hours(gui, value):
    paths.save_config({"idle_hours": value})
    page = gui.SettingsPage(gui.QSettings())
    assert page.idle.value() == 3
    page.idle.setValue(1)
    page._save_idle()
    assert paths.idle_seconds() == 3600
