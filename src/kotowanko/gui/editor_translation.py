"""Editor page: translating (local or Claude/Codex), polishing, approving, names."""

from __future__ import annotations

import re

from PySide6.QtCore import QThread

from ..project.store import Project, ProjectError
from ..services import translate as trsvc
from ..translate.server import get_model
from .jobs import FunctionJob, TranslateJob
from .video_dialog import VideoJob

JAPANESE = re.compile(r"[\u3005-\u3007\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff\uff66-\uff9f]")  # half-width kana too


class TranslationMixin:
    """Methods of ``TranscribePage`` (editor_page.py); they use its widgets and state."""

    def polish_translation(self) -> None:
        if not self.project_path or self.running:
            return
        self.commit_edit(advance=False)
        from ..services import review as RV
        from .review_dialog import ReviewDialog
        selected = self.selected_ids()
        dlg = ReviewDialog(self, "polish", len(selected))
        if dlg.exec() != ReviewDialog.Accepted:
            return
        reviewer, model = dlg.choice()
        req = RV.ReviewRequest(project=self.project_path, reviewer=reviewer, model=model, target=self.target,
                               force=dlg.forced(), segment_ids=selected if dlg.only_selected() else None)
        if self.tr_session is not None and reviewer.startswith("local:"):
            self.tr_session.close()  # one model on the GPU at a time; the translator reloads when next used

        def done(r):
            return (f"Polished with {r.reviewer}: changed {r.changed} of {r.reviewed} line(s); "
                    f"{r.misheard} may be misheard (flagged: N). The first draft is kept on each changed line. "
                    f"· {r.elapsed_s} s")
        self._run_job(FunctionJob(lambda progress, cancel: RV.review_project(req, progress, cancel), done), "study")

    def selected_ids(self) -> list[str]:
        """Ids of the lines selected in the list (several with Shift/Ctrl+click), in list order."""
        rows = sorted({i.row() for i in self.table.selectionModel().selectedRows()})
        return [self.model.segs[r].id for r in rows if 0 <= r < len(self.model.segs)]

    def translate_hosted(self) -> None:
        """Translate the Japanese with the user's Claude or Codex CLI (asks, and names the service, first)."""
        if not self.project_path or not self.model.segs or self.running:
            return
        self.commit_edit(advance=False)
        from .review_dialog import ReviewDialog
        selected = self.selected_ids()
        dlg = ReviewDialog(self, "translate", len(selected))
        if dlg.exec() != ReviewDialog.Accepted:
            return
        name, alias = dlg.choice()
        model = get_model(name + (f":{alias}" if alias else ""))
        # its own session: the local translator (and its GPU memory) is left as it is
        session = trsvc.TranslationSession(model, idle_timeout=None)
        req = trsvc.TranslateRequest(project=self.project_path, target=self.target, model=model.id,
                                     segment_ids=selected if dlg.only_selected() else None,
                                     force=dlg.forced(), source_id=self.source_id)
        self._run_job(TranslateJob(req, session), "study")

    @staticmethod
    def vote_model():
        """The configured "several translators vote" entry, if there is one."""
        from ..translate.server import list_models
        try:
            return next((m for m in list_models() if m.kind == "vote"), None)
        except Exception:  # a broken config must not break the menu
            return None

    def translate_best(self) -> None:
        """Several local translators in turn; the version of each line they agree on is kept (services/vote.py)."""
        model = self.vote_model()
        if model is None or not self.project_path or not self.model.segs or self.running:
            return
        from PySide6.QtWidgets import QMessageBox

        from ..services.vote import MIN_VOTERS, voters
        self.commit_edit(advance=False)
        ready, missing = voters(model)
        if len(ready) < MIN_VOTERS:
            self._error(f"{model.label or model.id} needs at least {MIN_VOTERS} translators, {len(ready)} are ready.\n\n"
                        + "\n".join(missing))
            return
        chosen = self.selected_ids()
        chosen = chosen if len(chosen) > 1 else None
        what = f"the {len(chosen)} selected lines" if chosen else "every line"
        text = (f"Translate {what} again with {len(ready)} translators, one after the other, and keep the version "
                "they agree on?\n\n" + "\n".join(f"• {m.label or m.id}" for m in ready)
                + "\n\nThis takes several minutes for an episode. Approved and hand-edited lines stay as they are, and "
                "Ctrl+Z undoes it.")
        if missing:
            text += "\n\nNot taking part: " + "; ".join(missing)
        if QMessageBox.question(self, "Best quality", text) != QMessageBox.Yes:
            return
        if self.tr_session is not None:
            self.tr_session.close()  # its GPU memory is needed; it loads again when next used
        req = trsvc.TranslateRequest(project=self.project_path, target=self.target, model=model.id,
                                     segment_ids=chosen, force=True, source_id=self.source_id)
        self._run_job(TranslateJob(req, trsvc.TranslationSession(model, idle_timeout=None)), "study")

    def _romaji_for(self, seg) -> str:
        if seg is None or not ("romaji" in seg.locks or JAPANESE.search(seg.text_ja)):
            return ""  # an English line has no reading, unless someone locked one
        try:
            from ..services import romanize as rz
            opt = rz.options_from(self.project)
            text = rz.segment_romaji(seg, opt)
            mark = "🔒 " if "romaji" in seg.locks else ""
            return f"{mark}{text}"
        except Exception as exc:  # morphology missing: say so, keep editing usable
            return f"(romaji unavailable: {exc})"

    def start_translation(self, only_current: bool) -> None:
        if not self.project_path or not self.model.segs or self.running or (only_current and not self.current):
            return
        self.commit_edit(advance=False)
        try:
            model = get_model(None)
        except KeyError as exc:
            self._error(f"{exc}\n\nRegister one with `kotowanko models add-translator`.")
            return
        if self.tr_session is None or self.tr_session.model.id != model.id:
            if self.tr_session:
                self.tr_session.close()
            self.tr_session = trsvc.TranslationSession(model, on_unload=self._tr_unloaded.emit)
        ids = [self.current.id] if (only_current and self.current) else None
        req = trsvc.TranslateRequest(project=self.project_path, target=self.target, model=model.id,
                                     segment_ids=ids, force=only_current, source_id=self.source_id)
        self._run_job(TranslateJob(req, self.tr_session), "study")

    def _run_job(self, job, puppy: str) -> None:
        if self.project:
            self.project.close()
            self.project = None
        self.job = job
        self.thread = QThread(self)
        self.job.moveToThread(self.thread)
        self.thread.started.connect(self.job.run)
        self.job.progress.connect(self._on_progress)
        if isinstance(job, VideoJob):
            self.job.finished.connect(self._on_video_done)
        elif isinstance(job, FunctionJob):
            self._fn_describe = job.describe  # kept: thread cleanup may clear self.job first
            self.job.finished.connect(self._on_function_done)
        elif isinstance(job, TranslateJob):
            self.job.finished.connect(self._on_translated)
        else:
            self.job.finished.connect(self._on_done)
        self.job.failed.connect(self._on_failed)
        for sig in (self.job.finished, self.job.failed):
            sig.connect(self.thread.quit)
        self.thread.finished.connect(self._thread_cleanup)
        self.progress.setValue(0)
        self.job_bar.show()
        self.puppy_state.emit(puppy)
        self._update_enabled(running=True)
        self.thread.start()

    def _on_translated(self, res) -> None:
        keep = self.current.id if self.current else None
        self.project = Project.open(res.project)
        self.current = None
        self.reload_segments(keep)
        b = res.backend
        msg = (f"Translated {res.translated} line(s) with {res.model}"
               f"{' on ' + str(b.get('device')) if b.get('device') else ''}; "
               f"kept {res.skipped_protected} approved/manual; {len(res.flagged)} flagged · {res.elapsed_s} s")
        if b.get("notes"):
            msg += " · not taking part: " + "; ".join(b["notes"])
        self.status.emit(msg)
        self.puppy_state.emit("warn" if res.flagged else "wag")
        self._nap_later()

    def approve_translation(self) -> None:
        self.commit_edit(advance=False)
        if not self.current or not self.project:
            return
        try:
            seg = trsvc.approve_translation(self.project, self.current.id, self.target)
        except ProjectError as exc:
            self._error(str(exc))
            return
        self.current = seg
        self.model.replace(seg)
        self._load_editor(seg)

    def edit_names(self) -> None:
        if not self.project_path or self.running:
            return
        self.commit_edit(advance=False)
        from .names_dialog import NamesDialog
        NamesDialog(self.project_path, self).exec()

    def _on_tr_unloaded(self, msg: str) -> None:
        self.status.emit(msg)
        self._update_enabled()

    def unload_translator(self) -> None:
        if self.tr_session:
            self.tr_session.close()
            self.status.emit("Translation model unloaded; GPU memory freed.")
        self._update_enabled()
