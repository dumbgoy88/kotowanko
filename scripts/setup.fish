#!/usr/bin/env fish
# Kotowanko setup for CachyOS/fish. Idempotent; never touches system Python.
set -l root (realpath (dirname (status filename))/..)
cd $root; or exit 1
if not command -q uv
    echo "uv is required: https://docs.astral.sh/uv/ (pacman -S uv)"; exit 1
end
for tool in ffmpeg ffprobe
    command -q $tool; or begin; echo "missing $tool (pacman -S ffmpeg)"; exit 1; end
end
test -e /usr/lib/libmpv.so.2; or echo "warning: libmpv not found (pacman -S mpv); playback disabled"
test -d .venv; or uv venv --python /usr/bin/python3 .venv
uv pip install --python .venv/bin/python -e '.[dev]' numpy
.venv/bin/kotowanko models get-unidic   # prints size/license; add --yes yourself to download
# Optional: desktop launcher (only with --desktop)
if contains -- --desktop $argv
    set -l apps $HOME/.local/share/applications
    mkdir -p $apps
    sed "s|@LAUNCHER@|$root/scripts/kotowanko-gui|" packaging/kotowanko.desktop > $apps/kotowanko.desktop
    set -l icons $HOME/.local/share/icons/hicolor/scalable/apps
    mkdir -p $icons
    cp packaging/kotowanko.svg $icons/kotowanko.svg
    echo "installed $apps/kotowanko.desktop and its icon"
end
echo "done. Try: $root/scripts/kotowanko doctor"
