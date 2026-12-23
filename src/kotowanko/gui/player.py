"""libmpv playback embedded through the OpenGL render API (works on Wayland)."""

from __future__ import annotations

import locale
import os
from fractions import Fraction

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QOpenGLContext
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

try:
    import mpv  # python-mpv (ctypes binding to the system libmpv)
except (ImportError, OSError):  # pragma: no cover - depends on system
    mpv = None


def mpv_available() -> bool:
    return mpv is not None and os.environ.get("KOTOWANKO_NO_MPV") != "1"


class _MpvGL(QOpenGLWidget):
    frame_ready = Signal()

    def __init__(self, player: mpv.MPV, parent=None):
        super().__init__(parent)
        self.player = player
        self.ctx = None
        self._proc = None
        self.frame_ready.connect(self.update, Qt.QueuedConnection)
        self.setMinimumSize(160, 90)

    def initializeGL(self) -> None:
        def get_proc(_ctx, name):
            glctx = QOpenGLContext.currentContext()
            return int(glctx.getProcAddress(name)) if glctx else 0
        self._proc = mpv.MpvGlGetProcAddressFn(get_proc)
        self.ctx = mpv.MpvRenderContext(self.player, "opengl",
                                        opengl_init_params={"get_proc_address": self._proc})
        self.ctx.update_cb = self.frame_ready.emit

    def paintGL(self) -> None:
        if self.ctx is None:
            return
        ratio = self.devicePixelRatioF()
        self.ctx.render(flip_y=True, opengl_fbo={"w": int(self.width() * ratio),
                                                  "h": int(self.height() * ratio),
                                                  "fbo": self.defaultFramebufferObject()})

    def release(self) -> None:
        if self.ctx is not None:
            self.makeCurrent()
            self.ctx.free()
            self.ctx = None
            self.doneCurrent()


class Player(QWidget):
    """Video+audio player with exact seeks, one-shot segment play and loops."""

    position_changed = Signal(float)
    playing_changed = Signal(bool)
    _pos_sig = Signal(float)
    _pause_sig = Signal(bool)

    def __init__(self, parent=None, video: bool = True):
        super().__init__(parent)
        self.path: str | None = None
        self._stop_at: float | None = None
        self._loop: tuple[float, float] | None = None
        self.preroll = 0.0
        self.postroll = 0.0
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.player = None
        self.view = None
        if not mpv_available():
            self.view = QLabel("Playback unavailable (libmpv not loaded)")
            self.view.setAlignment(Qt.AlignCenter)
            lay.addWidget(self.view)
            return
        locale.setlocale(locale.LC_NUMERIC, "C")  # libmpv requirement
        opts = dict(keep_open="yes", idle="yes", osc="no", input_default_bindings=False,
                    input_vo_keyboard=False, hr_seek="yes", pause=True, sub_auto="no", sid="no",
                    audio_pitch_correction="yes", ytdl=False, load_scripts=False,
                    config=False, terminal=False)
        if video:
            self.player = mpv.MPV(vo="libmpv", **opts)
            self.view = _MpvGL(self.player, self)
        else:
            self.player = mpv.MPV(vo="null", **opts)
            self.view = QLabel("♪ audio")
            self.view.setAlignment(Qt.AlignCenter)
        lay.addWidget(self.view)
        self._pos_sig.connect(self._on_pos, Qt.QueuedConnection)
        self._pause_sig.connect(self.playing_changed.emit, Qt.QueuedConnection)
        self.player.observe_property("time-pos", lambda _n, v: v is not None and self._pos_sig.emit(float(v)))
        self.player.observe_property("pause", lambda _n, v: self._pause_sig.emit(not v))

    @property
    def ok(self) -> bool:
        return self.player is not None

    @property
    def playing(self) -> bool:
        if not self.ok:
            return False
        try:
            return not self.player.pause
        except Exception:  # player shutting down
            return False

    def load(self, path: str, audio_type_index: int = 0) -> None:
        if not self.ok:
            return
        self.path = path
        self.player.command("loadfile", path, "replace")
        self.set_audio_track(audio_type_index)

    def unload(self) -> None:
        """Stop and forget the current file (a text project has nothing to play)."""
        if self.ok:
            self.path = self._stop_at = None
            self.stop_loop()
            self.player["pause"] = True
            self.player.command("stop")

    def show_subtitles(self, on: bool) -> None:
        """Embedded subtitles are off by default so they cannot bias the transcriber."""
        if self.ok:
            self.player["sid"] = "auto" if on else "no"

    def preview_subtitles(self, path: str | None) -> None:
        """Show an external subtitle file (rendered by libass, styles included); None removes it."""
        if not self.ok:
            return
        try:
            for track in list(self.player.track_list or []):
                if track.get("type") == "sub" and track.get("external") and str(track.get("title", "")).startswith(
                        "kotowanko-preview"):
                    self.player.command("sub-remove", track["id"])
            if path:
                self.player.command("sub-add", path, "select", "kotowanko-preview")
        except Exception:  # player busy or file unreadable: preview is optional
            pass

    def set_audio_track(self, type_index: int) -> None:
        if self.ok:
            self.player["aid"] = type_index + 1

    def position(self) -> float:
        if not self.ok:
            return 0.0
        try:
            return float(self.player.time_pos or 0.0)  # property, not option
        except (TypeError, AttributeError, RuntimeError):
            return 0.0

    def seek(self, seconds: float | Fraction) -> None:
        if self.ok:
            self.player.command("seek", f"{float(seconds):.6f}", "absolute+exact")

    def toggle(self) -> None:
        if self.ok:
            self._stop_at = None
            self.player["pause"] = not self.player["pause"]

    def pause(self) -> None:
        if self.ok:
            self.player["pause"] = True

    def play_range(self, start: float | Fraction, end: float | Fraction, loop: bool = False) -> None:
        if not self.ok:
            return
        s = max(0.0, float(start) - self.preroll)
        e = float(end) + self.postroll
        self.player["ab-loop-a"] = "no"
        self.player["ab-loop-b"] = "no"
        self._loop = None
        if loop:
            self._loop = (s, e)
            self._stop_at = None
            self.player["ab-loop-a"] = s
            self.player["ab-loop-b"] = e
        else:
            self._stop_at = e
        self.seek(s)
        self.player["pause"] = False

    def stop_loop(self) -> None:
        if self.ok:
            self._loop = None
            self.player["ab-loop-a"] = "no"
            self.player["ab-loop-b"] = "no"

    @property
    def looping(self) -> bool:
        return self._loop is not None

    def set_speed(self, speed: float) -> None:
        if self.ok:
            self.player["speed"] = speed

    def frame_step(self, back: bool = False) -> None:
        if self.ok:
            self.player.command("frame-back-step" if back else "frame-step")

    def _on_pos(self, pos: float) -> None:
        if self._stop_at is not None and pos >= self._stop_at:
            self._stop_at = None
            self.player["pause"] = True
        self.position_changed.emit(pos)

    def shutdown(self) -> None:
        if not self.ok:
            return
        if isinstance(self.view, _MpvGL):
            self.view.release()
        self.player.terminate()
        self.player = None
