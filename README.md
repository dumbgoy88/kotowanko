# ことわんこ！ · Kotowanko 🐾

Make English subtitles from Japanese video or audio on Linux, even if you don't
speak Japanese. Once the [local models are installed](docs/INSTALL.md), pick an
episode or a whole season and let Kotowanko transcribe, translate and save SRT
files. You can review the results later.

![Home with the Make subtitles panel](docs/screenshots/home.png)

## First subtitles

**[Install on Linux](docs/INSTALL.md)** · [Build an AppImage or Flatpak](docs/PACKAGING.md)

You'll need FFmpeg, mpv/libmpv, Japanese fonts and separate recognition and
translation environments. Recognition uses the CPU. A GPU is recommended for
translation. Allow space for the weights below, Python environments and audio
cache. For RAM planning, measured worker peaks were 0.96 GiB for ReazonSpeech
and 3.05 GiB for Whisper large-v3, plus the desktop and other processes.
The tested PLaMo setup used about 5.2 GiB of additional VRAM.
See [benchmarks](BENCHMARKS.md) and [model notes](MODEL_RESEARCH.md).

**Desktop** — Run `./scripts/kotowanko-gui` from the checkout. On **Home**,
click **Make subtitles…**, select your files, leave **English** checked and click **Start**.
For `Episode 01.mkv` you get `Episode 01.en.srt` beside the video. The video
stays untouched. Files that already exist are left alone unless you tick
**Replace them**.

**Terminal** — With the app environment activated, try one of these commands.
Use `--output-dir` for read-only media folders.

```fish
kotowanko subtitle "Episode 01.mkv" --output-dir ~/Subtitles
kotowanko batch ~/Videos/Season01 --translate en --languages en,ja,romaji --output-dir ~/Subtitles
kotowanko names list "Episode 01.mkv"
kotowanko names set ハル Haru --input "Episode 01.mkv"
```

Reruns reuse saved projects and fill missing or stale machine translations.
Manual and approved translations are protected. Use `--overwrite` to replace
existing subtitle files.

## Review and learn

- **Transcribe** a track or time range, seek to a line, loop it or step through
  frames. Compare edits with the original recognition and check heuristic flags.
  SQLite projects save edits and undo history across restarts.
- **Translate Text** accepts pasted Japanese, TXT and SRT, including legacy
  Japanese encodings. You can use PLaMo or a local OpenAI-compatible server.
- **Read along** in hiragana, katakana or romaji with selectable systems and
  long-vowel styles. Export UTF-8 SRT or TXT with automatic read-back checks.
- **Names…** keeps a glossary for each series. Your spellings take priority.
  Established names can also guide ReazonSpeech.
- **Display timing** gives recognised lines extra reading time at SRT export.
  Stored times stay intact. Imported subtitles keep their timing by default.
- **Idle shutdown** unloads the managed translator after three hours of disuse.
  The GUI also closes after three idle hours. Jobs and playback count as use.
  Change **Settings → Resources** to zero to disable it.

[More on names, timing, shortcuts and storage](docs/USAGE.md)

### Sample project

Handwritten Japanese imported from SRT with manual English translations and
UniDic readings. No recognition was run. The offscreen editor has no video.

![Sample project in the editor with Japanese, English and romaji](docs/screenshots/editor.png)

| Series names | Settings in dark mode |
| --- | --- |
| ![Sample glossary](docs/screenshots/names.png) | ![Settings](docs/screenshots/settings.png) |

[Reproduce these screenshots](scripts/make_screenshots.py)

## Models and privacy

| Component | Installed size | License |
| --- | --- | --- |
| Haas-ja v1.5 · the most accurate here, default once installed | 0.63 GiB | Apache-2.0 |
| ReazonSpeech k2 v2 · recognition without Haas-ja | 0.57 GiB | Apache-2.0 |
| Whisper via faster-whisper · small / large-v3 | 0.45 / 2.88 GiB | MIT |
| Silero VAD · included with faster-whisper | under 3 MB | MIT |
| PLaMo-3-translate 8B Q4_K_M | 4.92 GiB | PLaMo Community License · non-commercial use permitted, check terms |
| UniDic 3.1.0 · readings and names | 775 MiB | Distributor offers BSD, LGPL or GPL |

After setup, the local workflow runs fully offline, except for two optional things. A YouTube link you give for a
karaoke video is fetched from YouTube. And before a series is first recognised, Kotowanko asks once whether to look up its
characters. AniList gets the title you confirm or the show ID you select. Audio, video and subtitles
stay local. The [CLI lookup](docs/USAGE.md) sends the requested title immediately.
Setup downloads, including the explicit UniDic installer, need internet access.
Configuring a trusted non-local translator would send text to that server.
See [Network surface](ARCHITECTURE.md#network-surface).

## Status

Milestones 1–8 of the roadmap are implemented:

- recognition with ReazonSpeech/Whisper, local translation (PLaMo) and the series name glossary;
- an editor with a waveform timeline, an offline dictionary and furigana;
- ASS/VTT/LRC output, muxing and burn-in;
- diarization, "try harder" escalation and lyrics mode;
- karaoke videos from a song and a picture or video, for Japanese songs (with romaji and English) and English ones;
- a resumable queue and an AppImage build.

Open items are a built Flatpak, a real degraded-TV test of "try harder", and polish. See the
[roadmap](ROADMAP.md) for each acceptance case.

## License

Kotowanko is [MIT-licensed](LICENSE). The models and the dictionary have their own licenses (see the
table above). PLaMo-3-translate uses the PLaMo Community License. Non-commercial use is free. Commercial use
requires registering with PFN, and a separate agreement above ¥1 billion annual revenue. Read its terms first.

## Project

[Troubleshooting](TROUBLESHOOTING.md) · [Architecture](ARCHITECTURE.md) ·
[Roadmap](ROADMAP.md) · [Progress](PROGRESS.md) · [Changelog](CHANGELOG.md) ·
[Contributor instructions](AGENTS.md)
