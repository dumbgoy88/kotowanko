"""What is behind the lyrics: a picture or a video, in step with the song. The test videos get brighter as they play, so
a frame tells its time."""

import shutil
import subprocess
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from kotowanko.media.probe import probe
from kotowanko.services import lyric_background as B
from kotowanko.services import lyric_video as LV
from kotowanko.services import theme_songs as T

from .test_lyric_video import make_song, srt
from .test_theme_songs import tones

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
FPS, PER_SECOND = 10, 5  # brightness steps a second


def ff(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


def sound(path, x):
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, T.SR, 0, "NONE", ""))
        w.writeframes((x / np.abs(x).max() * 12000).astype(np.int16).tobytes())
    return path


def clip(path, seconds, audio=None, size="320x180", extra=()):
    ff("-f", "lavfi", "-i", f"color=black:s={size}:r={FPS}:d={seconds},"
       f"geq=lum='30+N*{PER_SECOND / FPS}':cb=128:cr=128", *(["-i", audio] if audio else []), *extra,
       "-c:v", "libx264", "-c:a", "aac", path)
    return path


def time_on_screen(video, t):
    """The time in the clip that is shown ``t`` seconds into the video, from the unshaded upper part."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", str(video), "-frames:v", "1", "-vf",
                          "crop=iw/4:ih/8:iw*3/8:ih/4,format=yuv420p,extractplanes=y", "-f", "rawvideo", "-"],
                         capture_output=True, check=True).stdout
    return (np.frombuffer(raw, np.uint8).mean() - 30) / PER_SECOND


def make(tmp_path, song, background, **more):
    path = srt(tmp_path, [(1.0, 2.5, "こんにちは"), (4.0, 5.5, "さようなら")])
    return LV.make_lyric_video(LV.LyricVideoRequest(song, background, tmp_path / "out.mp4", project=path,
                                                    lines=("karaoke",), size=(320, 180), overwrite=True, **more))


def test_what_moves_and_what_does_not(tmp_path):
    song, pic = make_song(tmp_path)
    inside, _ = make_song(tmp_path, cover=True)
    video, gif, jpg = clip(tmp_path / "v.mp4", 2), tmp_path / "a.gif", tmp_path / "p.jpg"
    ff("-i", video, gif)
    ff("-i", pic, jpg)
    assert [bool(B.moving(probe(p))) for p in (song, pic, inside, jpg, video, gif)] == [False] * 4 + [True] * 2
    with pytest.raises(LV.MediaError, match="not a picture or a video"):
        B.open_background(song)


def test_the_song_in_the_video_decides_where_it_starts(tmp_path):
    song = tones(24, 1)
    clip(tmp_path / "mv.mp4", 34, sound(tmp_path / "mv.wav", np.concatenate([tones(9, 2), song])))
    res = make(tmp_path, sound(tmp_path / "song.wav", song), tmp_path / "mv.mp4")
    assert res.verified and "run together (the video from 0:0" in res.background and "repeats" not in res.background
    for t in (0.5, 11.0, 23.0):
        assert time_on_screen(res.dest, t) == pytest.approx(t + 9, abs=0.35)


def test_links_are_fetched_first(tmp_path, monkeypatch):
    """A link as the song is its own background, or stands behind a song; the name comes from its title."""
    from kotowanko import paths
    from kotowanko.services import transcribe, youtube
    mv, pic = "https://youtu.be/abcDEF-_123", "https://youtu.be/picPIC-_123"
    youtube.folder().mkdir(parents=True)
    path, asked = srt(tmp_path, [(1.0, 2.5, "こんにちは"), (4.0, 5.5, "さようなら")]), []

    def fetch(link, progress=None, cancel=None):
        asked.append(link)
        progress(1.0, "fetching")
        name = f"Rain [{youtube.video_id(link)}].mkv"
        return clip(youtube.folder() / name, 8, sound(tmp_path / "s.wav", tones(8, 1)))
    monkeypatch.setattr(youtube, "fetch", fetch)
    song, seen = sound(tmp_path / "song.wav", tones(8, 1)), []
    ask = dict(project=path, lines=("karaoke",), size=(320, 180))
    first = LV.make_lyric_video(LV.LyricVideoRequest(mv, None, None, **ask), lambda f, s: seen.append(f))
    assert first.verified and first.dest == paths.videos_dir() / "Kotowanko" / "Rain (lyrics).mp4"
    assert first.song_file == first.background_file == youtube.folder() / "Rain [abcDEF-_123].mkv"
    assert seen == sorted(seen) and seen[0] == 0.1 and seen[-1] == 1.0
    again = LV.make_lyric_video(LV.LyricVideoRequest(mv, None, None, **ask))
    assert again.dest.name == "Rain (lyrics) 2.mp4"  # the title was not known, so nothing could be asked
    behind = LV.make_lyric_video(LV.LyricVideoRequest(song, pic, tmp_path / "o.mp4", **ask))
    assert behind.song_file == song and behind.background_file.name == "Rain [picPIC-_123].mkv"
    assert asked == [mv, mv, pic]
    with pytest.raises(FileExistsError):  # a mistake is found before anything is fetched
        LV.make_lyric_video(LV.LyricVideoRequest(mv, None, tmp_path / "o.mp4", **ask))
    assert asked == [mv, mv, pic]


@pytest.mark.parametrize("fits", [True, False])
def test_the_uploaders_subtitles_are_the_lyrics_when_they_fit(tmp_path, monkeypatch, fits):
    from kotowanko.services import lyric_align, lyrics, transcribe, uploaded_lyrics, youtube
    done = []
    song = youtube.folder() / "Rain [abcDEF-_123].mkv"
    song.parent.mkdir(parents=True)
    clip(song, 8, sound(tmp_path / "s.wav", tones(8, 1)))
    subs = song.with_suffix(".ja.vtt")
    subs.write_text("WEBVTT")
    lines = [lyric_align.LyricLine("こんにちは", at=(1.0, 2.0))]

    def pick(project, files, language):
        assert (files, language) == ([subs], "ja")
        return uploaded_lyrics.Found(lines if fits else None, "a note")
    monkeypatch.setattr(transcribe, "transcribe",
                        lambda req, *a: srt(tmp_path, [(1.0, 2.5, "こんにちは"), (4.0, 5.5, "さようなら")]))
    monkeypatch.setattr(uploaded_lyrics, "pick", pick)
    monkeypatch.setattr(lyrics, "analyze", lambda project, second, progress, cancel, fine_timing: (
        done.append(("heard lines timed", fine_timing)), SimpleNamespace(uncertain=1, fine_timing_error=""))[1])
    monkeypatch.setattr(lyric_align, "align_lyrics", lambda project, text, *a: (done.append(("given", text)), SimpleNamespace(
        matched=1.0, guessed=0, refined=1, fine_timing_error="", unlisted=[]))[1])
    ask = dict(project=tmp_path / "song.koto", lines=("karaoke",), size=(320, 180))
    res = LV.make_lyric_video(LV.LyricVideoRequest(song, None, None, **ask))
    assert res.verified and res.lyrics_note == "a note" and bool(res.aligned) == fits
    assert done == ([("heard lines timed", False), ("given", lines)] if fits else [("heard lines timed", True)])
    (tmp_path / "song.koto").unlink()
    monkeypatch.setattr(uploaded_lyrics, "pick", lambda *a: pytest.fail("not asked for"))
    res = LV.make_lyric_video(LV.LyricVideoRequest(song, None, None, subtitles=False, **ask))
    assert not res.lyrics_note and not res.aligned
    res = LV.make_lyric_video(LV.LyricVideoRequest(song, None, None, **ask))  # lines that are there stay
    assert not res.lyrics_note


def test_a_video_that_starts_after_the_song_waits_for_it(tmp_path):
    song = tones(27, 1)
    clip(tmp_path / "mv.mp4", 25, sound(tmp_path / "mv.wav", song[2 * T.SR:]))
    res = make(tmp_path, sound(tmp_path / "song.wav", song), tmp_path / "mv.mp4")
    assert "run together." in res.background
    assert [time_on_screen(res.dest, t) for t in (1.0, 7.0, 22.0)] == pytest.approx([0, 5, 20], abs=0.35)


def test_a_short_part_of_the_song_repeats_in_step(tmp_path, monkeypatch):
    clip(tmp_path / "v.mp4", 22, sound(tmp_path / "v.wav", tones(22, 1)))
    monkeypatch.setattr(T, "find", lambda a, b: -38.0)  # it is the end of a song of one minute
    bg = B.open_background(tmp_path / "v.mp4")
    B.fit_to_song(bg, probe(sound(tmp_path / "song.wav", tones(60, 3))), 60.0)
    assert bg.repeat and bg.start == pytest.approx(6, abs=0.1)  # 6 + 38 = twice round


def test_an_unrelated_short_video_repeats(tmp_path):
    song, _ = make_song(tmp_path, seconds=11)
    res = make(tmp_path, song, clip(tmp_path / "v.mp4", 4))
    assert res.background == "The video is shorter than the song, so it repeats."
    assert res.checks["duration_s"][1] == pytest.approx(11, abs=0.2)
    assert [time_on_screen(res.dest, t) for t in (1.0, 5.0, 10.0)] == pytest.approx([1, 1, 2], abs=0.35)


def test_a_music_video_is_its_own_background(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "find", lambda a, b: pytest.fail("nothing to look for"))
    chapters = tmp_path / "chapters.txt"
    chapters.write_text(";FFMETADATA1\n[CHAPTER]\nTIMEBASE=1/1\nSTART=0\nEND=3\ntitle=Part\n")
    song = clip(tmp_path / "mv.mkv", 7, sound(tmp_path / "s.wav", tones(7, 1)),
                extra=("-i", chapters, "-map_metadata", "2"))
    (tmp_path / "cover.jpg").write_bytes(b"x")  # its own picture comes first
    assert LV.song_picture(song) == song and probe(song).chapters
    before = song.read_bytes()
    res = make(tmp_path, song, None)
    assert res.verified and res.background == "" and not probe(res.dest).chapters
    assert [time_on_screen(res.dest, t) for t in (0.5, 3.0, 6.5)] == pytest.approx([0.5, 3, 6.5], abs=0.3)
    assert song.read_bytes() == before


def test_the_frame_rate_is_the_videos_own():
    def fps(rate):
        return B.Background(None, None, {"avg_frame_rate": rate}).fps
    assert [str(fps(r)) for r in ("24000/1001", "25/1", "2997/100", "60/1", "10/1", "0/0", "144/1")] == [
        "24000/1001", "25", "30000/1001", "60", "30", "30", "60"]


@pytest.mark.parametrize("size,extra,shown", [
    ("320x240", (), (4, 3)), ("180x320", (), (9, 16)), ("320x176", (), (320, 176)), ("321x181", (), (321, 181)),
    ("180x120", ("-vf", "setsar=32/27"), (16, 9))])
def test_any_shape_fits(tmp_path, size, extra, shown):
    odd = size == "321x181"
    video = clip(tmp_path / "v.mkv", 1, size=size, extra=(*extra, *(("-pix_fmt", "yuv444p") if odd else ())))
    bg = B.open_background(video)
    w, h = B._shown_size(bg.video)
    assert w / h == pytest.approx(shown[0] / shown[1], rel=0.02)
    out = tmp_path / "o.mp4"
    ff(*B.video_input(bg), "-filter_complex", B.video_filter(bg, (640, 360), bg.fps) + "[v]", "-map", "[v]", "-t", "1",
       out)
    s = next(s for s in probe(out).raw["streams"])
    assert (s["width"], s["height"], s.get("sample_aspect_ratio")) == (640, 360, "1:1")


def test_a_phones_video_lies_on_its_side():
    turned = {"width": 1920, "height": 1080, "side_data_list": [{"rotation": -90}]}
    assert B._shown_size(turned) == (1080, 1920)


@pytest.mark.parametrize("name", ["red.png", "red.mp4"])
def test_colours_stay(tmp_path, name):
    ff("-f", "lavfi", "-i", "color=0xC83232:s=1280x720:r=10:d=8", *(
        ["-frames:v", "1"] if name.endswith("png") else ["-vf", "scale=out_color_matrix=bt709", "-pix_fmt", "yuv420p"]),
       tmp_path / name)
    song, _ = make_song(tmp_path)
    res = make(tmp_path, song, tmp_path / name)

    def colour(path, *at):  # as a player shows HD video
        return list(subprocess.run(["ffmpeg", "-v", "error", *at, "-i", str(path), "-frames:v", "1", "-vf",
                                    "crop=2:2:100:40,scale=in_color_matrix=bt709,format=rgb24", "-f", "rawvideo", "-"],
                                   capture_output=True, check=True).stdout[:3])
    assert colour(res.dest, "-ss", "3") == pytest.approx(colour(tmp_path / name), abs=3)
    assert next(s for s in probe(res.dest).raw["streams"])["color_space"] == "bt709"
