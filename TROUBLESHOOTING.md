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

**The translation model won't start: "runtime not imported".** Run
`kotowanko models import-runtime <Koharu install>/bin --name llama.cpp-plamo`. Kotowanko keeps a private copy
(about 65 MB) in `~/.local/share/kotowanko/runtime/`, because builds stored on the NTFS drive can't be run directly:

- **No exec bits.** The drive is mounted with the in-kernel `ntfs3` driver with `fmask=0113`.
- **Broken library symlinks.** ntfs-3g "IntxLNK" stubs appear as 50-byte files, so `libllama-common.so.0`
  reports "file too short".

The same breakage affects `<another local launcher script>` until that drive is mounted with ntfs-3g again.
Kotowanko never changes your mounts.

**Kotowanko closed by itself / the translator reloads.** That is the idle shutdown: 3 h without use
unloads the model and closes the GUI. Change it in Settings → Resources or with `"idle_hours"` in
`~/.config/kotowanko/config.json`, where 0 disables it. The status bar mentions it on the next start.

**A name is spelled wrong or inconsistently.** Open **Names…** in the editor, or run
`kotowanko names list FILE`, and fix it with `kotowanko names set ガク Gaku --input FILE`. Then run
"Translate missing" with retranslation, or `kotowanko translate P --force`. A wrong *Japanese* name (a mishearing)
must be corrected in the Japanese line first.

**`unknown tokenizer: 'plamo3'`.** The upstream llama.cpp build doesn't support PLaMo 3, but Koharu's fork does.

**A translation shows ⟳ (stale).** You changed the Japanese after it was translated. "Translate missing"
redoes stale machine lines. Approved and manual translations stay as they are and keep the ⟳ marker for your review.

**A translation shows ⚑.** Validation found a problem: blank output, untranslated output, a repetition loop,
leaked control tokens or lost formatting tags. The text is kept for you to fix. Nothing is silently replaced.
