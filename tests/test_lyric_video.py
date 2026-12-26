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


def make_song(tmp_path, name="song.flac", cover=False, seconds=7):
    song, pic = tmp_path / name, tmp_path / "pic.png"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"sine=f=440:d={seconds}:r=44100", "-ac", "2", "-y",
                    str(song)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=400x300", "-frames:v", "1", "-y",
                    str(pic)], check=True)
    if cover:
        inside = tmp_path / f"with-cover{song.suffix}"
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(song), "-i", str(pic), "-map", "0:a", "-map", "1:v", "-c:a",
                        "copy", "-c:v", "png", "-disposition:v", "attached_pic", "-y", str(inside)], check=True)
        return inside, pic
    return song, pic


@ffmpeg
def test_the_songs_own_cover(tmp_path):
    song, _pic = make_song(tmp_path)
    assert LV.song_picture(song) is None  # "pic.png" beside it could be anything
    (tmp_path / "Cover.JPG").write_bytes(b"x")
    assert LV.song_picture(song).name == "Cover.JPG"
    (tmp_path / "song.png").write_bytes(b"x")
    assert LV.song_picture(song).name == "song.png"  # the song's own name first


@ffmpeg
def test_a_cover_inside_the_file_is_enough(tmp_path):
    path = srt(tmp_path, [(1.0, 2.5, "こんにちは"), (4.0, 5.5, "さようなら")])
    song, pic = make_song(tmp_path, cover=True)
    assert LV.song_picture(song) == song
    ask = dict(project=path, lines=("karaoke",), size=(640, 360), fps=10)
    res = LV.make_lyric_video(LV.LyricVideoRequest(song, None, tmp_path / "out.mp4", **ask))
    assert res.verified and res.lines == 2
    plain, _ = make_song(tmp_path, "plain.flac")
    with pytest.raises(LV.MediaError, match="choose a picture"):
        LV.make_lyric_video(LV.LyricVideoRequest(plain, None, tmp_path / "no.mp4", **ask))


@ffmpeg
def test_without_the_singer(tmp_path, monkeypatch):
    """The sound is the backing track, and only that; without a separation pack it says so before doing anything."""
    from kotowanko.services import variants
    path = srt(tmp_path, [(1.0, 2.5, "こんにちは"), (4.0, 5.5, "さようなら")])
    song, pic = make_song(tmp_path)
    req = LV.LyricVideoRequest(song, pic, tmp_path / "out.mp4", project=path, lines=("karaoke",), size=(640, 360),
                               fps=10, singer=False)
    with pytest.raises(RuntimeError, match="separation pack"):
        LV.make_lyric_video(req)
    monkeypatch.setattr(variants, "backing_separator", lambda: "roformer")

    def all_voice(wide, kind, progress=None, cancel=None):  # everything is the singer: silence is left
        return wide.path
    monkeypatch.setattr(variants, "_wide_vocals", all_voice)
    res = LV.make_lyric_video(req)
    assert res.verified
    loud = subprocess.run(["ffmpeg", "-i", str(res.dest), "-af", "volumedetect", "-vn", "-f", "null", "-"],
                          capture_output=True, text=True).stderr
    assert float(loud.split("max_volume:")[1].split()[0]) < -60


def test_who_translates_what(tmp_path, monkeypatch):
    from kotowanko.services import translate as TR
    from kotowanko.translate import server
    path = srt(tmp_path, [(1.0 + i, 1.8 + i, f"歌詞{i}") for i in range(6)])
    records = [dict(text="by one", state="machine", model="one"), dict(text="by the vote", state="machine", model="best"),
               dict(text="mine", state="manual", model=""), dict(text="", state="machine", model="one", cont=True),
               None, dict(text="old", state="machine", model="best", stale=True, problems=[])]
    with Project.open(path) as p, p.edit("EN") as g:
        ids = [s.id for s in p.segments()]
        for seg, rec in zip(p.segments(), records):
            before = seg.snapshot()
            if rec:
                seg.translations["en"] = {"stale": False, "problems": ["odd"], **rec}
            g.update(seg, before)
    asked = []
    monkeypatch.setattr(server, "get_model", lambda m: SimpleNamespace(id=m, kind="vote" if m == "best" else "gguf"))
    monkeypatch.setattr(TR, "translate_project",
                        lambda req, *a: (asked.append(req), SimpleNamespace(translated=len(req.segment_ids)))[1])
    # one translator only fills gaps, even where the better ones left a note on a line
    assert LV._translate(path, None, None, None) == 2 and asked[-1].segment_ids == [ids[4], ids[5]]
    assert not asked[-1].force
    # several that vote do again what one wrote
    assert LV._translate(path, "best", None, None) == 4 and asked[-1].force
    assert asked[-1].segment_ids == [ids[0], ids[3], ids[4], ids[5]]
