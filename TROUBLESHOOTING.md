# Troubleshooting

**`doctor` says "GPU offload: NO".** This is expected right now. faster-whisper/CTranslate2
and sherpa-onnx have no AMD GPU backend in their PyPI builds, so recognition runs on the CPU
(large-v3 at about 0.13× real time on the 7950X3D). See MODEL_RESEARCH.md for the GPU plan.

**Japanese input does not work in the editor.** No input method is installed. Install one
with `sudo pacman -S fcitx5-im fcitx5-mozc`, enable Fcitx 5 under System Settings → Keyboard
→ Virtual Keyboard, then log out and back in. Qt picks it up through the Wayland text-input protocol.

**No video, only "Playback unavailable".** libmpv failed to load. Check
`ls /usr/lib/libmpv.so.2` and `pacman -S mpv`. Setting `KOTOWANKO_NO_MPV=1` disables playback on purpose.

**Embedded subtitles do not show.** This is intentional: they are off by default so they
cannot bias your transcription.

**"interpreter not found" for an engine.** Edit `~/.config/kotowanko/config.json` →
`workers.<engine>.python` so it points at a venv that has that engine installed.

**Moved media.** Opening a project whose media moved asks you to locate the file. The file
is accepted only if its content fingerprint matches.

**Disk space.** Extracted 16 kHz audio is cached in `~/.cache/kotowanko/audio` (about 115 MB per hour).
It is safe to delete.

**A line kept its old text after a re-run.** Re-running a range replaces only untouched
lines. Lines you edited or approved are kept, and the new overlapping lines are flagged `overlaps_manual`.
