import json
import signal
from types import SimpleNamespace

import pytest

from kotowanko import cli
from kotowanko.formats.srt import parse_srt
from kotowanko.project.store import Project, Segment, new_id
from kotowanko.timebase import TimeBase

from .conftest import make_offset_media, needs_ffmpeg

TEXT = "「元気？」🐾"


@pytest.fixture
def invoke(capsys):
    previous = signal.getsignal(signal.SIGINT)

    def run(*args, code=0):
        status = cli.main([*map(str, args), "--json"])
        out = capsys.readouterr()
        assert status == code, out
        return json.loads(out.out)

    yield run
    # In-process transcribe installs a cancellation handler.
    signal.signal(signal.SIGINT, previous)


@pytest.fixture
def project(tmp_path):
    path = tmp_path / "台本.koto"
    source = tmp_path / "clip.mkv"
    source.touch()
    tb = TimeBase(1, 16000)
    seg_id = new_id()
    with Project.create(path) as p, p.tx():
        sid = p.add_source(source, "fp", {})
        rid = p.start_run(source_id=sid, stream_index=1, range_start_ticks=0, range_end_ticks=None,
                          tb=tb, engine="e", model="m", preset="zoomies", settings={}, audio={})
        raw = p.add_raw_segment(rid, 0, 19744, 37520, tb, TEXT, [], {})
        p.insert_segment(Segment(id=seg_id, source_id=sid, stream_index=1, start_ticks=19744,
                                 end_ticks=37520, tb_num=tb.num, tb_den=tb.den, text_ja=TEXT,
                                 run_id=rid, raw_segment_id=raw))
        p.finish_run(rid, "done")
    return path, seg_id


def test_usage(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["probe"])
    assert exc.value.code == 2
    assert "usage:" in capsys.readouterr().err


def test_catalogs(invoke):
    assert "zoomies" in {p["id"] for p in invoke("presets")}
    listing = invoke("models", "list")
    assert isinstance(listing["models"], list)
    assert "faster-whisper" in {e["id"] for e in listing["engines"]}


@needs_ffmpeg
def test_probe_unicode_path(invoke, tmp_path):
    folder = tmp_path / "テスト dir"
    folder.mkdir()
    clip = make_offset_media(folder, "mkv")
    info = invoke("probe", clip)
    assert info["path"] == str(clip)
    assert [s["kind"] for s in info["streams"]] == ["video", "audio"]


@pytest.mark.parametrize("fmt", ["srt", "txt"])
def test_export_and_overwrite(invoke, project, tmp_path, fmt):
    path, _ = project
    dest = tmp_path / f"字幕.{fmt}"
    args = ("export", path, "--format", fmt, "--output", dest)
    result, = invoke(*args)
    assert result["verified"] and result["events"] == 1
    data = dest.read_text(encoding="utf-8")
    if fmt == "srt":
        event, = parse_srt(data)
        assert (event.start_ms, event.end_ms, event.text) == (1034, 3145, TEXT)  # viewer timing: 0.2 s lead-in, 0.8 s lead-out
    else:
        assert data == TEXT + "\n"

    dest.write_text("keep me", encoding="utf-8")
    assert invoke(*args, code=1)["type"] == "FileExistsError"
    assert dest.read_text(encoding="utf-8") == "keep me"
    assert invoke(*args, "--overwrite")[0]["verified"]
    assert dest.read_text(encoding="utf-8") == data


def test_export_neutralizes_pasted_timing_line(invoke, project, tmp_path):
    path, seg_id = project
    # A pasted timing line would be read back as a second cue; the exporter must defuse it.
    invoke("edit", path, "--segment", seg_id, "--text", "前\n00:00:01,500 --> 00:00:02,000\n後")
    result, = invoke("export", path, "--format", "srt", "--output-dir", tmp_path)
    assert result["verified"] and result["events"] == 1
    assert "U+200B" in result["detail"]


def test_export_verification_failure_detected(invoke, project, tmp_path, monkeypatch):
    path, _ = project
    from kotowanko.services import export as export_svc
    monkeypatch.setattr(export_svc, "write_srt", lambda rows: "")  # simulate a broken writer
    result, = invoke("export", path, "--format", "srt", "--output-dir", tmp_path, code=4)
    assert not result["verified"]


def test_edit_and_undo(invoke, project):
    path, seg_id = project
    invoke("edit", path, "--segment", seg_id, "--text", "現金")
    row, = invoke("segments", path)
    assert (row["id"], row["text"], row["review"]) == (seg_id, "現金", "edited")
    invoke("edit", path, "--undo")
    restored, = invoke("segments", path)
    assert (restored["id"], restored["text"], restored["review"]) == (seg_id, TEXT, "new")


def test_lyrics_unavailable(capsys):
    assert cli.main(["transcribe", "clip.mkv", "--mode", "lyrics"]) == 3
    assert "lyrics" in capsys.readouterr().err


@pytest.mark.parametrize("option", ["--preset", "--model"])
def test_missing_resource(invoke, option):
    error = invoke("transcribe", "clip.mkv", option, "no-such-resource", code=3)
    assert error["exit"] == 3 and "no-such-resource" in error["error"]


@needs_ffmpeg
def test_non_media_creates_no_project(invoke, tmp_path, monkeypatch):
    # Discovery precedes probing, even when the file cannot contain audio.
    monkeypatch.setattr(cli.engines, "find_model", lambda *a: SimpleNamespace(engine="test"))
    monkeypatch.setattr(cli.engines, "engine", lambda *a: SimpleNamespace(available=True))
    notes = tmp_path / "notes.txt"
    notes.write_text("hello", encoding="utf-8")
    path = tmp_path / "notes.koto"
    error = invoke("transcribe", notes, "--project", path, code=1)
    assert error["type"] == "MediaError" and notes.name in error["error"]
    assert not path.exists()


def test_missing_project_is_missing_resource(invoke, tmp_path):
    invoke("segments", tmp_path / "nope.koto", code=3)


def test_edit_requires_text(invoke, project):
    path, seg_id = project
    assert cli.main(["edit", str(path), "--segment", seg_id]) == 2


def test_sigint_handler_restored(invoke):
    import signal
    before = signal.getsignal(signal.SIGINT)
    invoke("transcribe", "clip.mkv", "--preset", "no-such-resource", code=3)
    assert signal.getsignal(signal.SIGINT) is before


def test_export_raw_timing(invoke, project, tmp_path):
    path, _ = project
    dest = tmp_path / "raw.srt"
    invoke("export", path, "--format", "srt", "--output", dest, "--raw-timing")
    event, = parse_srt(dest.read_text(encoding="utf-8"))
    assert (event.start_ms, event.end_ms) == (1234, 2345)
