"""Lyrics video (ASS layout, render and check) and the re-recognition guard."""

import shutil
import subprocess
from fractions import Fraction
from types import SimpleNamespace

import pytest

from kotowanko.project.store import Project
from kotowanko.services import lyric_video as LV
from kotowanko.services import transcribe as tsvc
from kotowanko.services.importer import import_file
from kotowanko.timebase import TimeBase

ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


def srt(tmp_path, cues):
    body = "\n".join(f"{i}\n00:00:{a:06.3f} --> 00:00:{b:06.3f}\n{t}\n".replace(".", ",")
                     for i, (a, b, t) in enumerate(cues, 1))
    path = tmp_path / "song.srt"
    path.write_text(body, encoding="utf-8")
    return import_file(path, tmp_path / "song.koto").project


def english(path, texts, cont=()):
    with Project.open(path) as p, p.edit("EN") as g:
        for i, (seg, text) in enumerate(zip(p.segments(), texts)):
            before = seg.snapshot()
            seg.translations["en"] = dict(text=text, state="manual", stale=False, cont=i in cont)
            g.update(seg, before)


def test_ass_layout(tmp_path):
    path = srt(tmp_path, [(1.0, 3.0, "こんにちは"), (3.2, 5.0, "さようなら"), (5.0, 7.0, "また")])
    english(path, ["Hello", "Goodbye and", ""], cont={2})
    with Project.open(path) as p:
        text, shown = LV.lyric_ass(p, ("karaoke", "en"), (1920, 1080))
    dialogue = [line for line in text.splitlines() if line.startswith("Dialogue:")]
    # English first (lowest line), then the karaoke Japanese; the sentence spread over two lines shows once
    assert [d.split(",")[3] for d in dialogue] == ["English", "English", "Lyric", "Lyric", "Lyric"]
    assert "0:00:03.00,0:00:07.00,English" in dialogue[1]  # appears early (not over line 1), lasts to the end
    assert dialogue[2].split(",", 9)[9].startswith("{\\k50}{\\kf")  # half a second of lead-in, then the sweep
    assert dialogue[3].split(",", 9)[9].startswith("{\\k20}{\\kf")  # only 0.2 s free after the line before
    assert len(shown) == 5


def test_untrusted_lyrics_cannot_inject_tags(tmp_path):
    path = srt(tmp_path, [(1.0, 3.0, "あ{\\pos(0,0)}い")])
    english(path, ["{\\fs200}big"])
    with Project.open(path) as p:
        text, _ = LV.lyric_ass(p, ("karaoke", "en"), (1920, 1080))
    assert "\\pos" not in text and "\\fs200" not in text


@ffmpeg
def test_render_and_check(tmp_path):
    path = srt(tmp_path, [(1.0, 2.5, "こんにちは"), (4.0, 5.5, "さようなら")])
    english(path, ["Hello", "Goodbye"])
    song, pic = tmp_path / "song.flac", tmp_path / "pic.png"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=f=440:d=7", "-y", str(song)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=400x300", "-frames:v", "1", "-y",
                    str(pic)], check=True)
    before = song.read_bytes()
    res = LV.make_lyric_video(LV.LyricVideoRequest(song, pic, tmp_path / "out.mp4", project=path,
                                                   lines=("karaoke", "en"), size=(640, 360), fps=10))
    assert res.verified and not res.recognised and res.lines == 2
    assert res.checks["duration_s"][1] == pytest.approx(7, abs=0.3)
    assert res.checks["frame_diff_with_lyrics"]
    assert song.read_bytes() == before
    assert not list(tmp_path.glob(".out.kotowanko-tmp*"))
    with pytest.raises(FileExistsError):
        LV.make_lyric_video(LV.LyricVideoRequest(song, pic, tmp_path / "out.mp4", project=path))
    song_mkv = tmp_path / "song.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(song), "-c", "copy", "-y", str(song_mkv)], check=True)
    with pytest.raises(FileExistsError, match="refusing"):
        LV.make_lyric_video(LV.LyricVideoRequest(song_mkv, pic, song_mkv, project=path, overwrite=True))


def _store(path, raw_texts, allow_fewer):
    with Project.open(path) as p:
        seg = p.segments()[0]
        tb = TimeBase(seg.tb_num, seg.tb_den)
        run = p.start_run(source_id=seg.source_id, stream_index=seg.stream_index, range_start_ticks=0,
                          range_end_ticks=None, tb=tb, engine="fake", model="fake", preset="accurate",
                          settings={}, audio={})
        audio = SimpleNamespace(sample_rate=16000, num_samples=16000 * 60,
                                sample_to_seconds=lambda s: Fraction(s, 16000))
        events = [{"start": 1.0 + 2 * i, "end": 2.5 + 2 * i, "text": t} for i, t in enumerate(raw_texts)]
        out = tsvc._store_results(p, run, seg.source_id, seg.stream_index, tb, audio, events,
                                  {"subtitle_split": False}, Fraction(0), Fraction(60), allow_fewer=allow_fewer)
        return out, [s.text_ja for s in p.segments()]


def test_rerun_hearing_far_fewer_lines_keeps_current(tmp_path):
    path = srt(tmp_path, [(1.0 + i, 1.8 + i, f"歌詞{i}") for i in range(10)])
    out, texts = _store(path, ["今"], allow_fewer=False)
    assert out[4] == {"new": 1, "current": 10} and len(texts) == 10
    out, texts = _store(path, ["今"], allow_fewer=True)
    assert out[4] is None and texts == ["今"]


def test_rerun_with_similar_count_replaces(tmp_path):
    path = srt(tmp_path, [(1.0 + i, 1.8 + i, f"歌詞{i}") for i in range(10)])
    out, texts = _store(path, [f"新{i}" for i in range(8)], allow_fewer=False)
    assert out[4] is None and len(texts) == 8
