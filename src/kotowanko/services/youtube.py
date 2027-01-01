"""A song, or the background of its video, from a YouTube link.

The video is fetched once, with its sound, by the yt-dlp installed on the computer, into ``Videos/Kotowanko``, and is an
ordinary file from then on. Subtitles its uploader wrote (never YouTube's automatic ones) are kept beside it: they are often the
real lyrics (``uploaded_lyrics`` decides). This runs only for a link the user gave, and YouTube sees nothing but the video's id: the rest
of the link (who shared it, which playlist it came from) is dropped, and no browser login is used.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import threading
from collections import deque
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, urlsplit

from .. import paths
from ..asr.runner import _kill
from ..media.extract import Cancelled
from ..media.probe import MediaError
from ..translate.hosted import find_cli

ProgressFn = Callable[[float, str], None]
NOT_ONE = "that is not a link to one YouTube video: open the video and copy its address"
MISSING = "a YouTube link needs yt-dlp (Arch: sudo pacman -S yt-dlp; elsewhere: uv tool install \"yt-dlp[default]\")"
# the best there is up to the height of the video made here, and no HDR: its colours would come out pale
FORMAT = ["-f", "bv*+ba/b", "-S", "res:1080,+hdr"]
# the languages a song can be in, with their variants: ja, ja-JP, or ja-<id> for a track with a name. Without the subtitles
# the video is still worth having, hence the last one
SUBTITLES = ["--write-subs", "--sub-langs", "ja,ja-.*,en,en-.*", "--sub-format", "vtt", "--ignore-errors"]
_PROGRESS = ("download:@ %(info.ext)s %(progress.status)s %(progress.fragment_index)s %(progress.fragment_count)s "
             "%(progress.downloaded_bytes)s %(progress.total_bytes)s")
_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "www.youtube-nocookie.com"}


def is_link(text) -> bool:
    """A web address, not a file."""
    return bool(re.match(r"https?://|((www|m|music)\.)?youtube\.com/|youtu\.be/", str(text or "").strip(), re.I))


def video_id(link: str) -> str | None:
    """Which video a link is to; None: a playlist, a channel, another site."""
    link = link.strip()
    try:
        url = urlsplit(link if "://" in link else "https://" + link)
        host = (url.hostname or "").lower()
    except ValueError:
        return None
    parts = [p for p in url.path.split("/") if p]
    if host in ("youtu.be", "www.youtu.be"):
        found = parts[0] if parts else ""
    elif host in _HOSTS and parts[:1] == ["watch"]:
        found = (parse_qs(url.query).get("v") or [""])[0]
    elif host in _HOSTS and len(parts) > 1 and parts[0] in ("shorts", "live", "embed", "v"):
        found = parts[1]
    else:
        return None
    return found if re.fullmatch(r"[A-Za-z0-9_-]{11}", found) else None


def folder() -> Path:
    return paths.videos_dir() / "Kotowanko"


def title(file: Path) -> str:
    """The name of a song without the id of the video it came from."""
    return re.sub(r" \[[A-Za-z0-9_-]{11}\]$", "", file.stem) if file.parent == folder() else file.stem


def downloaded(link: str) -> Path | None:
    """The file of a link fetched before."""
    vid = video_id(link)
    if vid is None or not folder().is_dir():
        return None
    return next((f for f in sorted(folder().iterdir()) if f.stem.endswith(f" [{vid}]") and f.is_file()), None)


def subtitles(file: Path, language: str) -> list[Path]:
    """The subtitles in a language that came with a fetched video: [] for any other file."""
    if file.parent != folder():
        return []
    return sorted(f for f in folder().iterdir() if f.suffix == ".vtt" and f.name.startswith(file.stem + ".")
                  and f.name[len(file.stem) + 1:-4].split("-")[0] == language)


def fetch(link: str, progress: ProgressFn | None = None, cancel: threading.Event | None = None) -> Path:
    """The video of a link as a file, with its title as the name. Fetched only once."""
    vid = video_id(link)
    if vid is None:
        raise MediaError(NOT_ONE)
    if have := downloaded(link):
        return have
    tool = find_cli("yt-dlp")
    if tool is None:
        raise MediaError(MISSING)
    folder().mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".kotowanko-tmp-", dir=folder()))  # half a download never looks like a song
    try:
        _run([tool, "--ignore-config", "--no-playlist", "--match-filters", "!is_live", "--newline", "--color", "never",
              "--progress", "--progress-template", _PROGRESS, *FORMAT, *SUBTITLES, "--merge-output-format", "mkv",
              "-P", str(work), "-o", "%(title).150B [%(id)s].%(ext)s",
              "--", f"https://www.youtube.com/watch?v={vid}"], progress or (lambda f, s: None), cancel)
        got = next((f for f in work.iterdir() if f.stem.endswith(f" [{vid}]")), None)
        if got is None:
            raise MediaError("YouTube gave no video for that link (is it a live stream?)")
        for extra in work.glob("*.vtt"):
            extra.rename(folder() / extra.name)
        return got.rename(folder() / got.name)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _run(cmd: list[str], progress: ProgressFn, cancel: threading.Event | None) -> None:
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            encoding="utf-8", errors="replace", start_new_session=True)
    said: deque[str] = deque(maxlen=40)
    over = threading.Event()

    def watch():  # yt-dlp may be silent for long (a slow server), so the output alone is not enough to stop it
        while not over.wait(0.2):
            if cancel is not None and cancel.is_set():
                _kill(proc)
                return
    helpers = [threading.Thread(target=lambda: said.extend(proc.stderr), daemon=True),
               threading.Thread(target=watch, daemon=True)]
    for t in helpers:
        t.start()
    stage, reached, files = "fetching the video from YouTube", 0.0, 0
    progress(0.0, stage)
    try:
        for line in proc.stdout:
            if not line.startswith("@ "):
                continue
            kind, status, *numbers = line.split()[1:]
            if kind == "vtt":
                continue
            if status == "finished":
                files += 1
                done = 0.0
            else:
                part, parts, have, size = (float(x) if x.replace(".", "", 1).isdigit() else 0.0 for x in numbers)
                done = part / parts if parts else have / size if size else 0.0
            # the picture comes first and is nearly all of it, then the sound
            reached = max(reached, min(1.0, done * 0.9 if not files else 0.9 + done * 0.1 if files == 1 else 1.0))
            progress(reached, stage)
        proc.wait()
    finally:
        over.set()
        _kill(proc)
        for t in helpers:
            t.join(timeout=2)
    if cancel is not None and cancel.is_set():
        raise Cancelled()
    if proc.returncode != 0:
        raise MediaError("YouTube: " + _reason(list(said)))


def _reason(said: list[str]) -> str:
    """yt-dlp's own words, without its options, which nobody can set here."""
    text = next((s for s in reversed(said) if s.startswith("ERROR:")), said[-1] if said else "yt-dlp stopped")
    text = re.sub(r"^ERROR:\s*(\[[^\]]+\]\s*)?([A-Za-z0-9_-]{11}:\s*)?", "", text.strip())
    text = re.split(r"\s*(?:Use --|See  ?https?://|; please report|\(caused by)", text)[0].strip()[:300]
    known = re.search(r"unavailable|private|sign in|country|members|copyright|removed|resolve|connection", text, re.I)
    return text if known else f"{text} (if other links fail too, yt-dlp needs an update)"
