"""Editor page: recognising the media, Try harder, second listen, lyrics and speakers."""

from __future__ import annotations

from PySide6.QtWidgets import QMessageBox

from ..asr import presets
from ..project.store import Project
from ..services import glossary as G
from ..services import transcribe as tsvc
from ..services.pipeline import with_name_hints
from ..timebase import parse_clock
from .cast_dialog import ask_cast
from .jobs import FunctionJob, TranscribeJob


class RecognitionMixin:
    """Methods of ``TranscribePage`` (editor_page.py); they use its widgets and state."""

    def start_transcription(self, allow_fewer: bool = False) -> None:
        if not self.info or self.running:
            return
        try:
            start = parse_clock(self.start_edit.text() or "0")
            end = parse_clock(self.end_edit.text()) if self.end_edit.text().strip() else None
        except (ValueError, ZeroDivisionError):
            self._error("Range times must look like 1:30, 0:01:30.250 or 90")
            return
        self.commit_edit(advance=False)
        preset = self.preset_combo.currentData()
        if not presets.is_song(preset) and not allow_fewer and self._song_preset():
            box = QMessageBox(QMessageBox.Question, "Kotowanko",
                              "This file was recognised as a song (Lyrics preset). Speech presets listen to the "
                              "whole mix and usually hear only a line or two of singing.\n\nUse the Lyrics preset?",
                              parent=self)
            lyr = box.addButton("Use Lyrics", QMessageBox.AcceptRole)
            box.addButton(f"Continue with {self.preset_combo.currentText()}", QMessageBox.DestructiveRole)
            box.addButton(QMessageBox.Cancel)
            box.exec()
            if box.clickedButton() is lyr:
                preset = self._song_preset()
                self.preset_combo.setCurrentIndex(self.preset_combo.findData(preset))
            elif box.buttonRole(box.clickedButton()) != QMessageBox.DestructiveRole:
                return
        series = (G.series_of_project(self.project) if self.project else None) or G.series_from_filename(self.info.path)
        if not presets.is_song(preset):
            ask_cast(self, [series])
        hints = self.prompt_edit.text().strip() or None
        names = presets.get(preset).engine in ("reazonspeech-k2", "haas")  # no prompt: hints become hotwords
        if names:
            hints = with_name_hints(hints, series, preset)
        req = tsvc.TranscribeRequest(
            media=self.info.path, project=self.project_path, stream_index=self.stream_combo.currentData(),
            start=start, end=end, preset=preset, allow_fewer=allow_fewer,
            initial_prompt=None if names else hints, hotwords=hints if names else None)
        self._run_job(TranscribeJob(req), "listen")

    def set_script(self, script: str) -> None:
        """Show the list's Japanese as written, in romaji or in hiragana (the lines are not changed)."""
        self.script = script
        opt = None
        if self.project is not None:
            try:
                from ..services import romanize as rz
                opt = rz.options_from(self.project)
            except Exception:
                opt = None
        self.model.set_script(script, opt)
        if self.current is not None:
            row = self.model.row_of(self.current.id)
            if row >= 0:
                self.table.selectRow(row)

    def _song_preset(self) -> str | None:
        """The Lyrics preset (Japanese or English) this file was recognised with, or None for speech."""
        try:
            runs = self.project.runs() if self.project is not None else []
            return next((r["preset"] for r in reversed(runs) if presets.is_song(r["preset"])), None)
        except Exception:
            return None

    def cancel_transcription(self) -> None:
        if self.job:
            self.job.cancel.set()
            self.stage_label.setText("cancelling…")

    def _on_progress(self, f: float, stage: str) -> None:
        self.progress.setValue(int(f * 1000))
        self.stage_label.setText(f"{stage} {f * 100:.0f}%")

    def _on_done(self, res: tsvc.TranscribeResult) -> None:
        self.project = Project.open(res.project)
        self.source_id = res.source_id
        self.reload_segments()
        self.setup_btn.setChecked(not self.model.segs)
        if self.timeline.peaks is None:  # first recognition: the project now exists to read the audio from
            self._load_waveform()
        if res.held_back:
            self._later(300, lambda: self._ask_replace(res.held_back))
            self.status.emit(f"Kept your {res.held_back['current']} lines: the new recognition heard only "
                             f"{res.held_back['new']}.")
            self.puppy_state.emit("warn")
            return
        if presets.is_song(self.preset_combo.currentData()):
            # second hearing, uncertain lines, repeats — queued right after the thread winds down
            self._later(300, self.analyze_lyrics)
        else:
            self._later(300, self.second_listen)
        b = res.backend
        dev = b.get("device", "?")
        note = "" if b.get("gpu") else " (CPU)"
        self.status.emit(f"{res.segments} lines, {res.flagged} flagged · {b.get('engine')} {dev}{note} · "
                         f"RTF {b.get('rtf')} · saved to {res.project.name}")
        self.puppy_state.emit("wag")
        self._nap_later()

    def _ask_replace(self, held: dict) -> None:
        answer = QMessageBox.question(
            self, "Kotowanko",
            f"{self.preset_combo.currentText()} heard only {held['new']} line(s) here, where the current version has "
            f"{held['current']}, so your lines were kept.\n\nThis usually means the preset doesn't suit this audio "
            "(a speech preset on a song, or the wrong audio track).\n\nReplace the lines anyway? (Ctrl+Z undoes it.)",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer == QMessageBox.Yes:
            self.start_transcription(allow_fewer=True)

    def _on_failed(self, msg: str, cancelled: bool) -> None:
        if self.project_path and self.project_path.exists():
            self.project = Project.open(self.project_path)
        self.reload_segments()
        if cancelled:
            self.status.emit("Cancelled; finished lines are kept.")
            self.puppy_state.emit("nap")
        else:
            self.puppy_state.emit("warn")
            self._error(msg)

    def _thread_cleanup(self) -> None:
        self.job_bar.hide()
        self.stage_label.setText("")
        if self.job:
            self.job.deleteLater()
        if self.thread:
            self.thread.deleteLater()
        self.job = None
        self.thread = None
        self._update_enabled()

    def try_harder(self) -> None:
        if not self.current or not self.project_path or self.running or not self.info:
            return
        self.commit_edit(advance=False)
        from ..services.escalate import escalate
        sid, path = self.current.id, self.project_path
        self._run_job(FunctionJob(lambda progress, cancel: escalate(path, sid, progress=progress, cancel=cancel),
                                  lambda r: (f"Tried {len(r.attempts)} ways: {r.candidates} distinct hearing(s) "
                                             "added as alternatives (keys 1–9). Nothing was replaced.")), "listen")

    def second_listen(self) -> None:
        """After a recognition: second listen, then the consensus recheck when its pack is installed (accuracy
        first: about a quarter of an hour an episode). Cancel keeps the second listen's lines."""
        if not self.project_path or self.running or not self.info:
            return
        from ..services import consensus, line_cuts
        from ..services import second_listen as SL
        from ..services.transcribe import Cancelled
        listen = SL.pending(self.project_path)
        recheck = consensus.pending(self.project_path) and consensus.available()[0]
        if not listen and not recheck:
            return
        path = self.project_path

        def work(progress, cancel):
            sl = SL.run(path, progress=lambda f, s: progress(f * (0.15 if recheck else 1), s), cancel=cancel) \
                if listen else None
            cr = consensus.run(path, progress=lambda f, s: progress(0.15 + 0.85 * f, f"recheck: {s}"), cancel=cancel) \
                if recheck else None
            try:
                cuts = line_cuts.run(path, progress=lambda f, s: progress(0.99, s), cancel=cancel)
            except Cancelled:
                raise
            except Exception:  # long lines are still lines
                cuts = None
            return sl, cr, cuts

        def done(r):
            sl, cr, cuts = r
            out = []
            if sl is not None:
                out.append(f"Second listen: added {sl.added} missed line(s), fixed {sl.replaced} thin line(s) "
                           f"({sl.english} English), ignored {sl.skipped_noise} noise.")
            if cr is not None:
                out.append(f"Recheck: {cr.changed} of {cr.lines} line(s) changed to the agreed version.")
            if cuts is not None and cuts.cut:
                out.append(f"Cut {cuts.cut} overlong line(s) into {cuts.lines}.")
            return " ".join(out) + " They are flagged: press N to review."
        self._run_job(FunctionJob(work, done), "listen")

    def recheck_all(self) -> None:
        if not self.project_path or self.running or not self.info:
            return
        from PySide6.QtWidgets import QMessageBox
        from ..services import consensus
        ok, why = consensus.available()
        if not ok:
            QMessageBox.information(self, "Kotowanko", f"Recheck all needs more: {why}.\n\nModels page → Data packs.")
            return
        ok, why = consensus.advisable(self.project_path)
        if not ok:
            QMessageBox.information(self, "Kotowanko", f"Recheck all is for ReazonSpeech: {why}.\n\nFor a single "
                                    "doubtful line, use Try harder (H).")
            return
        if QMessageBox.question(self, "Recheck all lines",
                                "The slower half of the lines (fewest sounds for their length) is heard again by two more recognisers (anime-whisper and Whisper "
                                "large-v3); where they agree with each other better than with the first hearing, "
                                "their version is used and the line is flagged.\n\nOn anime episodes this "
                                "fixed about one misheard sound in six. It takes about a quarter of an hour an "
                                "episode on the CPU. Start?") != QMessageBox.Yes:
            return
        self.commit_edit(advance=False)
        path = self.project_path
        self._run_job(FunctionJob(lambda progress, cancel: consensus.run(path, progress=progress, cancel=cancel),
                                  lambda r: (f"Recheck: {r.changed} of {r.lines} line(s) changed to the agreed "
                                             "version (flagged: press N to review; Ctrl+Z undoes).")), "listen")

    def analyze_lyrics(self) -> None:
        if not self.project_path or self.running:
            return
        path = self.project_path
        if self._song_preset() == "lyrics-en":
            from ..services import english_song
            self._run_job(FunctionJob(
                lambda progress, cancel: english_song.analyze(path, progress=progress, cancel=cancel),
                lambda r: (f"Lyrics: {r.timed} of {r.lines} line(s) timed syllable by syllable, {r.uncertain} likely "
                           f"misheard (flagged), {r.repeats} repeated passage(s). Export → Karaoke video… makes "
                           "the video.")), "listen")
            return
        from ..services.lyrics import analyze
        self._run_job(FunctionJob(lambda progress, cancel: analyze(path, progress=progress, cancel=cancel),
                                  lambda r: (f"Lyrics: {r.uncertain} of {r.lines} line(s) uncertain (flagged, left "
                                             f"as heard; alternatives on keys 1–9), {r.repeats} repeated passage(s). "
                                             + (f"The syllables could not be timed: {r.fine_timing_error}. "
                                                if r.fine_timing_error else "")
                                             + "Export → Karaoke video… makes the video.")), "listen")

    def label_speakers(self) -> None:
        if not self.project_path or self.running or not self.info:
            return
        self.commit_edit(advance=False)
        from ..services.diarize import diarize_project
        path = self.project_path
        self._run_job(FunctionJob(lambda progress, cancel: diarize_project(path, progress=progress, cancel=cancel),
                                  lambda r: (f"{r.speakers} speaker(s) found; {r.labelled} line(s) labelled "
                                             f"(heuristic, about 4 in 5 right on our test episode; Ctrl+Z undoes).")),
                      "listen")

    def _on_function_done(self, res) -> None:
        keep = self.current.id if self.current else None
        if self.project_path and self.project_path.exists():
            self.project = Project.open(self.project_path)
        self.current = None
        self.reload_segments(keep)
        self.status.emit(self._fn_describe(res) if getattr(self, "_fn_describe", None) else "Done.")
        self.puppy_state.emit("wag")
        self._nap_later()
