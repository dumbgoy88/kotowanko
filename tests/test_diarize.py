import hashlib
import io
import tarfile
from types import SimpleNamespace

import pytest

from kotowanko.project.store import Project
from kotowanko.services import diarize, installers, speech_models
from kotowanko.services.importer import import_file


def test_assign_sums_overlap_per_cluster_and_ignores_touching_edges():
    clusters = [(0, 2, 9), (2, 5, 1), (5, 7, 9)]
    assert diarize.assign([(0, 7), (1, 5), (7, 8), (3, 3)], clusters) == [9, 1, None, None]
    assert diarize.assign([(1, 2)], []) == [None]


def test_diarize_origin_manual_labels_rerun_and_undo(tmp_path, monkeypatch):
    src = tmp_path / "speakers.srt"
    src.write_text("".join(f"{i}\n00:00:0{i},000 --> 00:00:0{i+1},000\nLine {i}\n\n"
                           for i in range(1, 5)))
    result = import_file(src)
    with Project.open(result.project) as p:
        manual = p.segments()[2]
        with p.edit("Set speaker") as edit:
            before = manual.snapshot()
            manual.speaker = "Narrator"
            edit.update(manual, before)

    audio = SimpleNamespace(path=tmp_path / "audio.wav", origin=1)
    monkeypatch.setattr(diarize, "source_audio", lambda p, *args: (p.source(result.source_id), audio))
    monkeypatch.setattr(diarize, "tools_python", lambda: "fake")
    monkeypatch.setattr(speech_models, "model_paths", lambda pack: {"embedding": "e", "segmentation": "s"})
    clusters = [(0, 1, 42), (1, 2, 3), (2, 4, 42)]

    def worker(python, script, request, progress, cancel):
        assert request["mode"] == "diarize" and request["audio"] == str(audio.path)
        return {"segments": clusters}

    monkeypatch.setattr(diarize, "run_worker", worker)
    first = diarize.diarize_project(result.project)
    assert (first.speakers, first.labelled, first.kept_manual) == (2, 3, 1)
    with Project.open(result.project) as p:
        labels = [s.speaker for s in p.segments()]
        assert labels == ["Speaker 1", "Speaker 2", "Narrator", "Speaker 1"]
        assert [bool(s.formatting.get("speaker_auto")) for s in p.segments()] == [True, True, False, True]

    clusters[:] = [(0, 2, 7), (2, 3, 8)]
    diarize.diarize_project(result.project)
    with Project.open(result.project) as p:
        assert [s.speaker for s in p.segments()] == ["Speaker 1", "Speaker 1", "Narrator", None]
        p.undo()
        assert [s.speaker for s in p.segments()] == labels
        p.undo()
        assert [s.speaker for s in p.segments()] == [None, None, "Narrator", None]


@pytest.mark.parametrize("status", [206, 200])
def test_download_resumes_or_restarts(tmp_path, monkeypatch, status):
    dest = tmp_path / "model.onnx"
    part = tmp_path / "model.onnx.part"
    part.write_bytes(b"abc")
    asset = speech_models.Asset("tag", dest.name, 6, hashlib.sha256(b"abcdef").hexdigest())

    def urlopen(request, timeout):
        assert request.get_header("Range") == "bytes=3-"
        response = io.BytesIO(b"def" if status == 206 else b"abcdef")
        response.status = status
        return response

    monkeypatch.setattr(speech_models.urllib.request, "urlopen", urlopen)
    assert speech_models._download(asset, dest) == dest
    assert dest.read_bytes() == b"abcdef" and not part.exists()


@pytest.mark.parametrize("size,error", [(4, "expected 4"), (3, "checksum mismatch")])
def test_bad_download_never_published(tmp_path, monkeypatch, size, error):
    dest = tmp_path / "model.onnx"
    asset = speech_models.Asset("tag", dest.name, size, "0" * 64)
    monkeypatch.setattr(speech_models.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(b"abc"))
    with pytest.raises(OSError, match=error):
        speech_models._download(asset, dest)
    assert not dest.exists()
    part = tmp_path / "model.onnx.part"
    if size == 3:
        assert not part.exists()
    else:
        assert part.read_bytes() == b"abc"


@pytest.mark.parametrize("name,kind", [
    ("models/../bad", tarfile.REGTYPE), ("/absolute", tarfile.REGTYPE),
    ("models/link", tarfile.SYMTYPE), ("models/dir", tarfile.DIRTYPE),
])
def test_extract_rejects_unsafe_member(tmp_path, name, kind):
    archive = tmp_path / "models.tar.bz2"
    with tarfile.open(archive, "w:bz2") as tar:
        member = tarfile.TarInfo(name)
        member.type = kind
        tar.addfile(member)
    dest = tmp_path / "out.onnx"
    with pytest.raises(OSError, match="unexpected archive entry"):
        speech_models._extract_member(archive, name, dest)
    assert not dest.exists()


def test_pack_registry_and_missing_models():
    ids = {p.id for p in installers.packs()}
    assert {"unidic", "dictionary", "diarization", "enhancement", "separation"} <= ids
    for pack in ("diarization", "enhancement", "separation"):
        with pytest.raises(FileNotFoundError, match=pack):
            speech_models.model_paths(pack)
