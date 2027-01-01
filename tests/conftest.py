import shutil
import subprocess
from pathlib import Path

import pytest


REAL_UNIDIC = Path.home() / ".local/share/kotowanko/dicts/unidic-3.1.0"


@pytest.fixture(autouse=True)
def isolated_xdg(tmp_path, monkeypatch):
    """Never touch the user's real config/cache/data during tests.

    The (read-only) UniDic dictionary is the one exception: it is 775 MiB and
    only ever read, so tests reuse it via KOTOWANKO_UNIDIC_DIR when installed.
    """
    for var in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME"):
        monkeypatch.setenv(var, str(tmp_path / var.lower()))
    config = tmp_path / "xdg_config_home"  # where the Videos folder is
    config.mkdir()
    (config / "user-dirs.dirs").write_text(f'XDG_VIDEOS_DIR="{tmp_path / "videos"}"\n')
    if (REAL_UNIDIC / "sys.dic").is_file() and "KOTOWANKO_UNIDIC_DIR" not in __import__("os").environ:
        monkeypatch.setenv("KOTOWANKO_UNIDIC_DIR", str(REAL_UNIDIC))
    yield


needs_unidic = pytest.mark.skipif(not (REAL_UNIDIC / "sys.dic").is_file(), reason="UniDic not installed")


needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")

BEEPS = (1.0, 2.5, 4.0)
AEVAL = ("aevalsrc='if(between(t\\,1\\,1.2)+between(t\\,2.5\\,2.7)+between(t\\,4\\,4.2)"
         "\\,sin(2*PI*1000*t)\\,0)':s=48000:d=6")


def make_offset_media(dest: Path, container: str, audio_offset: float = 0.5) -> Path:
    """Synthetic clip: video + audio delayed by ``audio_offset``; beeps at BEEPS+offset."""
    vcodec = {"mkv": "libx264", "mp4": "libx264", "ts": "mpeg2video"}[container]
    acodec = {"mkv": "flac", "mp4": "aac", "ts": "mp2"}[container]
    out = dest / f"offset clip.{container}"  # space in path on purpose
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=d=7:r=25:s=160x120",
                    "-itsoffset", str(audio_offset), "-f", "lavfi", "-i", AEVAL.replace("\\,", ","),
                    "-map", "0", "-map", "1", "-c:v", vcodec, "-c:a", acodec, str(out)], check=True)
    return out
