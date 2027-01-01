"""Songs and backgrounds from YouTube links. No test connects to anything: yt-dlp is a small stand-in."""
import json
import os
import stat
import threading
import time
from pathlib import Path

import pytest

from kotowanko import paths
from kotowanko.media.extract import Cancelled
from kotowanko.media.probe import MediaError
from kotowanko.services import youtube as Y

ID = "abcDEF-_123"


@pytest.fixture
def ytdlp(tmp_path, monkeypatch):
    """A yt-dlp that notes what it was asked and does what ``body`` says."""
    def install(body: str) -> Path:
        tool, asked = tmp_path / "yt-dlp", tmp_path / "asked.json"
        tool.write_text(f"#!/usr/bin/env python3\nimport json, sys, time\nfrom pathlib import Path\n"
                        f"json.dump(sys.argv[1:], open({str(asked)!r}, 'w'))\n"
                        f"into = Path(sys.argv[sys.argv.index('-P') + 1])\n" + body)
        tool.chmod(tool.stat().st_mode | stat.S_IXUSR)
        monkeypatch.setattr(Y, "find_cli", lambda name: str(tool))
        return asked
    return install


@pytest.mark.parametrize("link", [
    f"https://www.youtube.com/watch?v={ID}", f"https://www.youtube.com/watch?list=PL123&v={ID}&index=4&t=12s",
    f"https://youtu.be/{ID}?si=whoSharedIt", f"youtu.be/{ID}", f"  https://music.youtube.com/watch?v={ID}&feature=share ",
    f"https://m.youtube.com/watch?v={ID}", f"https://www.youtube.com/shorts/{ID}", f"youtube.com/live/{ID}?x=1"])
def test_links_to_one_video(link):
    assert Y.is_link(link) and Y.video_id(link) == ID


@pytest.mark.parametrize("link", [
    "https://www.youtube.com/playlist?list=PL123", "https://www.youtube.com/@someone", "https://youtu.be/", "https://",
    f"https://example.com/watch?v={ID}", f"https://youtube.com.example.com/watch?v={ID}", "https://[bad/watch",
    "https://www.youtube.com/watch?v=--exec", "https://www.youtube.com/watch?v=short"])
def test_other_links_are_refused(link):
    assert Y.is_link(link) and Y.video_id(link) is None
    with pytest.raises(MediaError, match="one YouTube video"):
        Y.fetch(link)


def test_files_are_not_links():
    assert not any(Y.is_link(x) for x in (None, "", "/music/song.flac", Path("/music/https/song.flac"), "youtube song.mp3"))


def test_a_video_is_fetched_once(ytdlp):
    asked = ytdlp(f"""
print('[youtube] {ID}: Downloading webpage')
for line in ('vtt downloading NA NA 5 9', 'vtt finished NA NA 9 9', 'mp4 downloading NA NA 50 200',
             'mp4 downloading NA NA 100 200', 'mp4 finished NA NA 200 200', 'webm downloading 1 4 9 NA', 'webm finished 4 4 9 NA'):
    print('@', line, flush=True)
(into / '雨の駅 [{ID}].mkv').write_bytes(b'video')
(into / '雨の駅 [{ID}].ja.vtt').write_text('WEBVTT')
""")
    seen = []
    got = Y.fetch(f"https://youtu.be/{ID}?si=whoSharedIt", lambda f, s: seen.append(round(f, 3)))
    assert got == paths.videos_dir() / "Kotowanko" / f"雨の駅 [{ID}].mkv" and got.read_bytes() == b"video"
    assert Y.title(got) == "雨の駅" and Y.title(Path(f"/elsewhere/a [{ID}].mkv")) == f"a [{ID}]"
    assert seen == [0.0, 0.225, 0.45, 0.9, 0.925, 1.0]
    args = json.loads(asked.read_text())
    assert args[-2:] == ["--", f"https://www.youtube.com/watch?v={ID}"]  # nothing about who shared it
    assert "--ignore-config" in args and not any("cookies" in a for a in args)
    assert sorted(os.listdir(got.parent)) == [f"雨の駅 [{ID}].ja.vtt", got.name]  # no leftovers
    assert Y.subtitles(got, "ja") == [got.with_suffix(".ja.vtt")] and Y.subtitles(got, "en") == []
    asked.unlink()
    assert Y.fetch(f"https://www.youtube.com/watch?v={ID}") == got and not asked.exists()


@pytest.mark.parametrize("said, shown", [
    (f"ERROR: [youtube] {ID}: This video is unavailable", "YouTube: This video is unavailable"),
    (f"ERROR: [youtube] {ID}: Sign in to confirm your age. Use --cookies-from-browser or --cookies for the "
     "authentication. See  https://example.com", "YouTube: Sign in to confirm your age."),
    (f"ERROR: [youtube] {ID}: Something odd; please report this issue on  https://example.com",
     "YouTube: Something odd (if other links fail too, yt-dlp needs an update)")])
def test_why_it_failed_is_said(ytdlp, said, shown):
    ytdlp(f"(into / 'half [{ID}].f616.mp4.part').write_bytes(b'x')\n"
          f"print('WARNING: something', file=sys.stderr)\nprint({said!r}, file=sys.stderr)\nsys.exit(1)")
    with pytest.raises(MediaError) as e:
        Y.fetch(f"https://youtu.be/{ID}")
    assert str(e.value) == shown and not os.listdir(Y.folder())


def test_no_video_and_no_program(ytdlp, monkeypatch):
    ytdlp("")  # what it does for a live stream: nothing, without an error
    with pytest.raises(MediaError, match="live stream"):
        Y.fetch(f"https://youtu.be/{ID}")
    monkeypatch.setattr(Y, "find_cli", lambda name: None)
    with pytest.raises(MediaError, match="needs yt-dlp"):
        Y.fetch(f"https://youtu.be/{ID}")


def test_cancelling_stops_it_even_when_it_is_silent(ytdlp):
    ytdlp(f"(into / 'half [{ID}].f616.mp4.part').write_bytes(b'x')\nprint('@ mp4 downloading NA NA 1 9', flush=True)\n"
          "time.sleep(60)")
    cancel = threading.Event()
    threading.Timer(0.5, cancel.set).start()
    t0 = time.monotonic()
    with pytest.raises(Cancelled):
        Y.fetch(f"https://youtu.be/{ID}", cancel=cancel)
    assert time.monotonic() - t0 < 10 and not os.listdir(Y.folder())


def test_the_videos_folder(tmp_path, monkeypatch):
    listed = tmp_path / "xdg_config_home" / "user-dirs.dirs"
    listed.write_text('XDG_MUSIC_DIR="$HOME/Musik"\nXDG_VIDEOS_DIR="$HOME/Filme"\n')
    assert paths.videos_dir() == Path.home() / "Filme"
    listed.write_text('XDG_VIDEOS_DIR="$HOME/"\n')  # how "none" is written
    assert paths.videos_dir() == Path.home() / "Videos"
    listed.unlink()
    assert paths.videos_dir() == Path.home() / "Videos"
