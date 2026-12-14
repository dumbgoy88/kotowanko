import subprocess
from fractions import Fraction
from pathlib import Path

import pytest

from kotowanko.formats.ass import AssStyle, parse_ass, write_ass
from kotowanko.formats.srt import parse_srt
from kotowanko.media.probe import MediaError
from kotowanko.project.store import Project
from kotowanko.services import video
from kotowanko.services.importer import import_file

from .conftest import needs_ffmpeg


@pytest.fixture
def clip(tmp_path):
    src = tmp_path / "source"
    src.mkdir()
    media = src / "tiny clip.mkv"
    old = src / "old.srt"
    old.write_text("1\n00:00:00,200 --> 00:00:00,800\nOriginal\n")
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=d=4:r=15:s=320x180",
                    "-f", "lavfi", "-i", "sine=d=4", "-i", str(old), "-map", "0", "-map", "1",
                    "-map", "2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "flac",
                    "-c:s", "copy", "-metadata:s:s:0", "title=Original", "-disposition:s:0", "default",
                    str(media)], check=True)
    return media


@pytest.fixture
def subtitles(tmp_path):
    path = tmp_path / "test [1], it's.ass"
    path.write_text(write_ass([(Fraction(1), Fraction(3), "VISIBLE SUBTITLES", "Main")],
                              [AssStyle("Main", fontsize=120, bold=1)]))
    return path


@needs_ffmpeg
@pytest.mark.parametrize("keep", [True, False])
def test_mux_tracks_and_packets(clip, subtitles, tmp_path, keep):
    ja = tmp_path / "ja.srt"
    ja.write_text("1\n00:00:01,000 --> 00:00:02,000\n猫\n")
    tracks = [video.SubTrack(subtitles, "eng", "English", True), video.SubTrack(ja, "jpn", "Japanese")]
    dest = tmp_path / "output.mkv"
    result = video.mux(clip, tracks, dest, keep_existing=keep, deep=True)
    assert result.verified
    packets = video._packets(clip)
    assert len(packets) == 2 and min(packets.values()) > 0
    assert result.checks["packets"] == {"source": sum(packets.values()), "output": sum(packets.values())}
    subs = [s for s in video._streams(dest) if s["codec_type"] == "subtitle"]
    if keep:
        old = subs.pop(0)
        assert old["tags"]["title"] == "Original" and old["disposition"]["default"] == 0
    assert [(s["tags"]["language"], s["tags"]["title"], s["disposition"]["default"]) for s in subs] == [
        ("eng", "English", 1), ("jpn", "Japanese", 0)]


@needs_ffmpeg
def test_mux_refusals(clip, subtitles, tmp_path):
    tracks = [video.SubTrack(subtitles)]
    with pytest.raises(FileExistsError, match="source"):
        video.mux(clip, tracks, clip, overwrite=True)
    dest = tmp_path / "existing.mkv"
    dest.write_bytes(b"keep")
    with pytest.raises(FileExistsError, match="exists"):
        video.mux(clip, tracks, dest)
    assert dest.read_bytes() == b"keep"
    with pytest.raises(MediaError, match="Matroska"):
        video.mux(clip, tracks, tmp_path / "out.mp4")
    with pytest.raises(MediaError, match="only SRT"):
        video.mux(clip, [video.SubTrack(tmp_path / "lyrics.lrc")], tmp_path / "out.mkv")


@needs_ffmpeg
def test_mux_verification_failure_cleans_temp_file(clip, tmp_path):
    late = tmp_path / "late.srt"
    late.write_text("1\n00:00:06,000 --> 00:00:09,000\nLate\n")
    dest = tmp_path / "output" / "late.mkv"
    with pytest.raises(MediaError, match="verification: duration"):
        video.mux(clip, [video.SubTrack(late)], dest)
    assert not dest.exists()
    assert list(dest.parent.iterdir()) == []


@needs_ffmpeg
def test_burn_detects_visible_and_missing_subtitles(clip, subtitles, tmp_path):
    result = video.burn(clip, subtitles, tmp_path / "burn.mkv", encoder="libx264")
    assert result.verified and result.checks["encoder"] == "libx264"
    assert result.checks["frame_diff_with_subtitles"]
    control = tmp_path / "control.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(clip), "-sn", "-c:v", "libx264",
                    "-crf", "18", "-c:a", "copy", str(control)], check=True)
    ok, detail, checks = video._verify_burn(clip, control, "libx264", "all", [2.0])
    assert not ok and "not clearly visible" in detail
    assert checks["frame_diff_with_subtitles"]


def test_filter_path():
    assert video._filter_path(Path(r"a\b:c'd[e],f;g.ass")) == r"a\\b\:c\'d\[e\]\,f\;g.ass"


def test_render_node_prefers_most_vram(tmp_path, monkeypatch):
    for i, size in enumerate(["unknown", "128", "2048", "512"], 128):
        device = tmp_path / f"renderD{i}" / "device"
        device.mkdir(parents=True)
        (device / "mem_info_vram_total").write_text(size)
    glob = Path.glob
    monkeypatch.setattr(Path, "glob", lambda path, pattern: glob(
        tmp_path if path == Path("/sys/class/drm") else path, pattern))
    assert video.render_node() == "/dev/dri/renderD130"


def test_encoder_fallback(monkeypatch):
    monkeypatch.setattr(video, "vaapi_works", lambda encoder: False)
    assert video.pick_encoder("auto") == "libx264"


def test_export_tracks(tmp_path):
    src = tmp_path / "input.srt"
    src.write_text("1\n00:00:01,000 --> 00:00:02,000\n猫\n")
    project = import_file(src).project
    with Project.open(project) as p:
        seg, = p.segments()
        with p.edit("Translate") as edit:
            before = seg.snapshot()
            seg.translations = {"en": {"text": "Cat"}}
            edit.update(seg, before)
    srt, ass = video.export_tracks(project, ["ja", "en+ja"], "srt", tmp_path)
    assert srt.suffix == ".srt" and parse_srt(srt.read_text())[0].text == "猫"
    assert ass.name == "track1.en-ja.ass"
    assert {e.text for e in parse_ass(ass.read_text()).events} == {"Cat", "猫"}
