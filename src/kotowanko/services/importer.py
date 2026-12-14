"""Import subtitles or plain text into a project without media."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path

from .. import paths
from ..formats.ass import parse_ass
from ..formats.srt import parse_srt
from ..media.probe import fingerprint
from ..project.store import Project, Segment, new_id
from ..text.encoding import Decoded, decode_bytes

SUBTITLE_EXT = {".srt", ".ass", ".ssa"}
TEXT_EXT = {".txt", ".text", ".md", ""}


@dataclass
class ImportResult:
    project: Path
    source_id: str
    segments: int
    encoding: str
    encoding_confidence: str
    timed: bool

    def to_json(self) -> dict:
        d = dict(self.__dict__)
        d["project"] = str(self.project)
        return d


def _project_for(path: Path | None, project: Path | None, title: str) -> Project:
    if project is None:
        stem = title
        project = paths.projects_dir() / f"{stem}.koto"
        n = 2
        while project.exists():
            project = paths.projects_dir() / f"{stem} ({n}).koto"
            n += 1
    return Project.open(project) if project.exists() else Project.create(project, title)


def _source(proj: Project, path: Path | None, kind: str, decoded: Decoded, text: str) -> str:
    probe = {"kind": kind, "encoding": decoded.encoding, "encoding_confidence": decoded.confidence}
    if path is not None:
        return proj.add_source(path, fingerprint(path), probe)
    # pasted text: store it under the project's data dir so the source stays reproducible
    store = paths.data_dir() / "pasted"
    store.mkdir(parents=True, exist_ok=True)
    import hashlib
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    p = store / f"pasted-{h}.txt"
    if not p.exists():
        p.write_text(text, encoding="utf-8")
    return proj.add_source(p, fingerprint(p), probe)


def import_file(path: Path, project: Path | None = None, encoding: str | None = None) -> ImportResult:
    path = Path(path).resolve()
    raw = path.read_bytes()
    decoded = decode_bytes(raw, encoding)
    title = path.stem.removesuffix(".ja").removesuffix(".jpn")
    if path.suffix.lower() in (".ass", ".ssa"):
        return _import_ass(decoded, raw, path, _project_for(path, project, title))
    if path.suffix.lower() == ".srt":
        return _import_srt(decoded, path, _project_for(path, project, title))
    return _import_text(decoded.text, decoded, path, _project_for(path, project, title))


def import_text(text: str, project: Path | None = None, title: str = "pasted") -> ImportResult:
    decoded = Decoded(text, "utf-8", "pasted", [])
    return _import_text(text, decoded, None, _project_for(None, project, title))


def _import_srt(decoded: Decoded, path: Path, proj: Project) -> ImportResult:
    try:
        events = parse_srt(decoded.text)
        with proj.edit("Import subtitles") as g:
            sid = _source(proj, path, "srt", decoded, decoded.text)
            for i, ev in enumerate(events):
                g.insert(Segment(id=new_id(), source_id=sid, stream_index=-1, start_ticks=ev.start_ms,
                                 end_ticks=max(ev.end_ms, ev.start_ms + 1), tb_num=1, tb_den=1000,
                                 text_ja=ev.text, seq=i, formatting={"imported_index": ev.index}))
        return ImportResult(proj.path, sid, len(events), decoded.encoding, decoded.confidence, True)
    finally:
        proj.close()


def _import_text(text: str, decoded: Decoded, path: Path | None, proj: Project) -> ImportResult:
    """One segment per non-empty line; blank lines become paragraph breaks."""
    try:
        lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        n = 0
        with proj.edit("Import text") as g:
            sid = _source(proj, path, "text", decoded, text)
            para_break = False
            for line in lines:
                if not line.strip():
                    para_break = n > 0
                    continue
                fmt = {"untimed": True}
                if para_break:
                    fmt["para_break_before"] = True
                g.insert(Segment(id=new_id(), source_id=sid, stream_index=-1, start_ticks=n, end_ticks=n + 1,
                                 tb_num=1, tb_den=1, text_ja=line.strip(), seq=n, formatting=fmt))
                n += 1
                para_break = False
        return ImportResult(proj.path, sid, n, decoded.encoding, decoded.confidence, False)
    finally:
        proj.close()


def _import_ass(decoded: Decoded, raw: bytes, path: Path, proj: Project) -> ImportResult:
    try:
        events = parse_ass(decoded.text).events
        with proj.edit("Import ASS subtitles") as g:
            sid = _source(proj, path, "ass", decoded, decoded.text)
            proj.set_meta(f"ass:{sid}", {"bytes": base64.b64encode(raw).decode("ascii"),
                                         "encoding": decoded.encoding})
            for i, ev in enumerate(events):
                if ev.kind == "Comment":
                    kind = "comment"
                elif not ev.is_dialogue:
                    kind = "sign"
                else:
                    kind = "karaoke" if ev.has_karaoke else "dialogue"
                fmt = {"ass_kind": kind, "line_no": ev.line_no, "style": ev.style, "name": ev.name,
                       "layer": ev.fields.get("Layer", ev.fields.get("Marked", "0")),
                       "ass_text": ev.text, "hidden": kind in ("sign", "comment")}
                g.insert(Segment(id=new_id(), source_id=sid, stream_index=-1, start_ticks=ev.start_cs,
                                 end_ticks=ev.end_cs, tb_num=1, tb_den=100, speaker=ev.name or None,
                                 text_ja=ev.visible_text, seq=i, formatting=fmt))
        return ImportResult(proj.path, sid, len(events), decoded.encoding, decoded.confidence, True)
    finally:
        proj.close()
