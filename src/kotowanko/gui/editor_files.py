"""Editor page: opening media and projects, relinking, saving, exports, video, karaoke video, Anki."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QMessageBox

from .. import paths
from ..media.probe import MediaError, fingerprint, probe
from ..project.store import Project, ProjectError
from ..services import export as export_svc
from ..services import transcribe as tsvc
from ..timebase import fmt_clock
from . import file_picker
from .jobs import MEDIA_FILTER
from .video_dialog import VideoDialog, VideoJob


class FilesMixin:
    """Methods of ``TranscribePage`` (editor_page.py); they use its widgets and state."""

    def dragEnterEvent(self, ev) -> None:
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()

    def dropEvent(self, ev) -> None:
        urls = [u.toLocalFile() for u in ev.mimeData().urls() if u.isLocalFile()]
        if urls:
            p = Path(urls[0])
            self.open_project(p) if p.suffix == ".koto" else self.open_media(p)

    def choose_media(self) -> None:
        if self._busy():
            return
        start = self.settings.value("last_dir", str(Path.home()))
        path = file_picker.open_file(self, "Open media", start, MEDIA_FILTER)
        if path:
            self.open_media(Path(path))

    def choose_project(self) -> None:
        if self._busy():
            return
        path = file_picker.open_file(self, "Open project", str(paths.projects_dir()),
                                     "Kotowanko project (*.koto)")
        if path:
            self.open_project(Path(path))

    def _busy(self) -> bool:
        """True (and says so) while a job runs: its result would land in the newly opened project."""
        if self.running:
            self.status.emit("Something is still running here. Cancel it or let it finish, then open another file.")
        return self.running

    def open_media(self, path: Path, project_path: Path | None = None) -> bool:
        if self._busy():
            return False
        self.commit_edit(advance=False)
        try:
            info = probe(path)
            if not info.audio_streams():
                raise MediaError("this file has no audio track")
        except MediaError as exc:
            self._error(str(exc))
            return False
        self.settings.setValue("last_dir", str(path.parent))
        self.info = info
        self.stream_combo.blockSignals(True)
        self.stream_combo.clear()
        for s in info.audio_streams():
            self.stream_combo.addItem(s.label(), s.index)
        default = info.default_audio()
        self.stream_combo.setCurrentIndex(self.stream_combo.findData(default.index))
        self.stream_combo.blockSignals(False)
        self.start_edit.setText("0:00")
        self.end_edit.setText(fmt_clock(info.duration) if info.duration else "")
        dur = fmt_clock(info.duration, ms=False) if info.duration else "?"
        self.media_label.setText(f"{info.path.name}  ·  {dur}")
        self.media_label.setToolTip(str(info.path))
        self.player.load(str(info.path), default.type_index)
        proj = project_path or tsvc.default_project_path(info.path)
        self._open_project_file(proj if proj.exists() else None, proj)
        self._update_enabled()
        self.status.emit(f"Opened {info.path.name}")
        return True

    def open_project(self, path: Path) -> bool:
        if self._busy():
            return False
        self.commit_edit(advance=False)
        try:
            proj = Project.open(path)
        except ProjectError as exc:
            self._error(str(exc))
            return False
        srcs = proj.sources()
        proj.close()
        if not srcs:
            self._error("this project has no media yet")
            return False
        src = srcs[0]
        import json as _json
        kind = (_json.loads(src["probe_json"] or "{}") or {}).get("kind")
        if kind in ("srt", "text"):
            self.open_text_project(path, Path(src["path"]).name)
            return True
        media = Path(src["path"])
        if not media.is_file():
            media = self._relink(path, src)
            if media is None:
                return False
        return self.open_media(media, path)

    def open_text_project(self, path: Path, name: str) -> None:
        """A project imported from subtitles/text: no media, editing and translation only."""
        self.info = None
        self.loop_btn.setChecked(False)
        self.player.unload()
        self.stream_combo.clear()
        self.media_label.setText(f"Text project · {name} (no media)")
        self.media_label.setToolTip(str(path))
        self._open_project_file(path, path)
        self._update_enabled()
        self.status.emit(f"Opened text project {path.name}")

    def _relink(self, project_path: Path, src) -> Path | None:
        QMessageBox.information(self, "Media moved",
                                f"The original media is missing:\n{src['path']}\n\nPlease locate it.")
        new = file_picker.open_file(self, "Locate original media", str(Path.home()), MEDIA_FILTER)
        if not new:
            return None
        try:
            with Project.open(project_path) as p:
                with p.tx():
                    p.relink_source(src["id"], Path(new), fingerprint(new))
        except ProjectError as exc:
            self._error(str(exc))
            return None
        return Path(new)

    def _open_project_file(self, existing: Path | None, target: Path) -> None:
        if self.project:
            self.project.close()
            self.project = None
        self._opened += 1
        self.project_path = target
        self.source_id = None
        self.exportbar_btn.setChecked(False)
        self.preview_btn.setChecked(False)
        self.timeline.clear_waveform()
        if self.info is not None and existing:  # without a project there is nothing to read yet: _on_done loads it
            self._load_waveform()
        if existing:
            self.project = Project.open(existing)
            for s in self.project.sources():
                if self.info and Path(s["path"]) == self.info.path:
                    self.source_id = s["id"]
            if self.source_id is None and self.project.sources():
                self.source_id = self.project.sources()[0]["id"]
        self.reload_segments()
        # media without lines yet: show how to recognise it; a text project has nothing to play
        self.setup_btn.setChecked(self.info is not None and not self.model.segs)
        self.video_pane.setVisible(self.info is not None)

    def _load_waveform(self) -> None:
        def wav(path=self.project_path):
            from ..services.diarize import source_audio
            with Project.open(path) as p:
                return source_audio(p)[1].path
        self.timeline.load_waveform(wav)

    def export(self, fmt: str) -> None:
        self.commit_edit(advance=False)
        if not self.project or not self.model.segs:
            return
        lang = self.export_lang.currentData()
        if ("+" in lang or lang == "karaoke") and fmt != "ass":
            fmt = "ass"  # bilingual tracks only exist in ASS
            self.export_fmt.setCurrentIndex(self.export_fmt.findData("ass"))
        name = export_svc.default_name(self.project, self.source_id, lang, fmt)
        start_dir = Path(self.settings.value("export_dir", str(self.info.path.parent if self.info else Path.home())))
        path = file_picker.save_file(self, f"Export {fmt.upper()}", str(start_dir / name),
                                     f"{fmt.upper()} (*.{fmt})")
        if not path:
            return
        dest = Path(path)
        if self.info and dest.resolve() == self.info.path:
            self._error("Refusing to overwrite the source media.")
            return
        try:
            # the native dialog already confirmed overwriting
            res = export_svc.export(self.project, fmt, dest, lang, self.source_id, overwrite=True)
        except (OSError, ProjectError) as exc:
            self._error(str(exc))
            return
        self.settings.setValue("export_dir", str(dest.parent))
        ok = "verified" if res.verified else "VERIFICATION FAILED"
        self.status.emit(f"Exported {dest.name}: {res.events} lines, {ok} — {res.detail}")
        if not res.verified:
            self._error(f"Export written but verification failed: {res.detail}")

    def _preview_toggled(self, on: bool) -> None:
        if not on or not self.project or not self.info:
            self.player.preview_subtitles(None)
            return
        import tempfile
        lang = self.export_lang.currentData()
        if not hasattr(self, "_preview_dir"):
            self._preview_dir = Path(tempfile.mkdtemp(prefix="kotowanko-preview-"))
        dest = self._preview_dir / f"preview.{lang.replace('+', '-')}.ass"
        try:
            export_svc.export(self.project, "ass", dest, lang, self.source_id, overwrite=True)
        except (OSError, ProjectError) as exc:
            self.preview_btn.setChecked(False)
            self._error(str(exc))
            return
        self.player.preview_subtitles(str(dest))
        self.status.emit("Previewing styled subtitles in the player (toggle Preview to hide).")

    def save_project(self) -> None:
        """Commit the line being edited (Japanese and English) and write everything durably to disk."""
        if not self.project:
            return
        self.commit_edit(advance=False)
        try:
            self.project.checkpoint()  # fold the write-ahead log into the project file
        except Exception as exc:  # noqa: BLE001 - shown, never swallowed
            self._error(f"Could not save: {exc}")
            return
        self.status.emit(f"Saved {self.project_path.name} — all changes are on disk.")
        self.puppy_state.emit("wag")
        self._nap_later(2500)

    def make_video(self) -> None:
        self.commit_edit(advance=False)
        if not self.project_path or not self.info or self.running:
            if not self.info:
                self._error("This project has no video file attached.")
            return
        dlg = VideoDialog(self.info.path, self.project_path, self)
        if dlg.exec() != VideoDialog.Accepted:
            return
        req = dlg.request()
        if req.dest.exists():
            r = QMessageBox.question(self, "Kotowanko", f"{req.dest.name} exists. Replace it?")
            if r != QMessageBox.Yes:
                return
        self._run_job(VideoJob(req), "study")

    def make_karaoke_video(self) -> None:
        """The lines as they are here, over a picture or a video, lighting up as they are sung (services/lyric_video.py)."""
        self.commit_edit(advance=False)
        if not self.project_path or not self.info or not self.model.segs or self.running:
            return
        from ..services.lyric_video import language_of_lines
        from .lyric_video_dialog import LyricVideoDialog
        lines = [s for s in self.model.segs if s.text_ja.strip()]
        self.player.pause()
        if self.tr_session is not None:
            self.tr_session.close()  # the video may need the GPU for its own models; it loads again when next used
        keep = self.current.id if self.current else None
        if self.project:  # the window writes to it: the timing it finds, and missing English
            self.project.close()
            self.project = None
        dlg = LyricVideoDialog(self, None, self.settings, (self.info.path, self.project_path, language_of_lines(lines)))
        dlg.exec()
        self.project = Project.open(self.project_path)
        self.current = None
        self.reload_segments(keep)
        if dlg.result:
            self.status.emit(f"✓ {dlg.result.dest.name}: {dlg.result.detail}")

    def _on_video_done(self, res) -> None:
        if self.project_path and self.project_path.exists():
            self.project = Project.open(self.project_path)
        self.reload_segments(self.current.id if self.current else None)
        self.status.emit(f"✓ {res.path.name}: {res.detail}")
        self.puppy_state.emit("wag")
        self._nap_later()

    def export_anki(self) -> None:
        self.commit_edit(advance=False)
        if not self.project_path:
            return
        from ..japanese import dictionary
        ok, why = dictionary.available()
        if not ok:
            self._error(f"The offline dictionary is not installed ({why}). Install it on the Models page.")
            return
        start = Path(self.settings.value("export_dir", str(Path.home()))) / f"{self.project_path.stem}.anki.tsv"
        path = file_picker.save_file(self, "Export Anki notes", str(start), "Tab-separated (*.tsv)")
        if not path:
            return
        from ..services.study import export_anki
        try:
            n = export_anki(self.project_path, Path(path), source_id=self.source_id, overwrite=True)
        except (OSError, ProjectError, ValueError) as exc:
            self._error(str(exc))
            return
        self.status.emit(f"Wrote {n} Anki notes to {Path(path).name} (import as tab-separated, HTML on).")
