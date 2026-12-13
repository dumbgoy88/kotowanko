# ことわんこ！ · Kotowanko 🐾

*聞いて、書いて、しっぽを振る。 — Listen, write, and wag your tail.*

A Linux-only desktop workstation for Japanese transcription, review and subtitle
export. Recognition runs locally, and nothing leaves the machine.

**Status: milestone 1 done; milestone 2 mostly done** (local translation, encodings, romaji/readings).
See [PROGRESS.md](PROGRESS.md) and [ROADMAP.md](ROADMAP.md). The dictionary, ASS output, muxing and
burn-in are **not implemented yet** and are hidden in the UI.

## What works today

- Open a video or audio file (drag and drop or a native dialog), pick the audio track
  and time range, and run a local recognizer:
  - Whisper large-v3 and small via faster-whisper (CTranslate2, CPU int8).
  - ReazonSpeech k2 v2 via sherpa-onnx, segmented with Silero VAD.
- Timed Japanese lines with heuristic review flags: loops, silence hallucinations,
  suspect stock phrases, density, language shift and weak words.
- Click a line to seek, double-click to play it, loop, adjust pre/post-roll and speed,
  and step frames. Embedded libmpv playback works on Wayland.
- Correct a line (Ctrl+Enter saves and advances) or approve/defer it. Undo/redo
  survives restarts, and the immutable raw recognition is shown beside every edit.
- Autosave: every edit is a SQLite transaction, so a crash loses at most the edit in flight.
- Export UTF-8 SRT and TXT. Each export is read back and checked automatically.
- Local translation with PLaMo-3-translate on your GPU, or any local OpenAI-compatible server.
  Approved and manual lines are never overwritten, and problems are flagged ⚑.
- Romaji in modified or traditional Hepburn, Kunrei or Nihon-shiki, with macron, circumflex,
  kana-faithful or ASCII long vowels. Also hiragana and katakana. Uses UniDic 3.1.
- Pasted text and TXT/SRT in UTF-8, UTF-16, CP932/Shift-JIS, EUC-JP or ISO-2022-JP.
- The CLI uses the same services as the GUI: `doctor`, `models list|translators|add-translator|
  import-runtime|get-unidic`, `presets`, `probe`, `transcribe`, `translate`, `romanize`, `export`,
  `segments`, `edit`.

## The easy way

In the GUI's Home page, click **🎬 Make subtitles…**, pick one or more episodes, and you get
`Episode.en.srt` next to each video. mpv, VLC, Plex and Jellyfin load these automatically.
On the command line:

```fish
./scripts/kotowanko subtitle "Episode 01.mkv"                    # → Episode 01.en.srt
./scripts/kotowanko subtitle *.mkv --languages en,ja,romaji
./scripts/kotowanko batch ~/Videos/Season01 --translate en
```

Running it again on the same episode reuses the project. Lines you corrected are kept, and only
missing or stale translations are redone. Pass `--overwrite` to replace existing files.

## Quick start (fish)

```fish
cd ~/Projects/translationsuite
./scripts/setup.fish            # project venv only; add --desktop for a menu entry
./scripts/kotowanko doctor      # tools, GPU, engines, and a small real inference
./scripts/kotowanko-gui         # GUI
./scripts/kotowanko transcribe episode.mkv --language ja --preset accurate \
    --start 3:00 --end 5:00 --export srt --export txt --output-dir ~/subs
./scripts/kotowanko export ~/.local/share/kotowanko/projects/episode.koto --format srt
./scripts/kotowanko translate episode.ja.srt --target en --provider local --export srt
./scripts/kotowanko romanize episode.ja.srt --system hepburn          # → episode.romaji.srt
./scripts/kotowanko romanize --text 昨日、学校に行かなかった。          # → Kinō, gakkō ni ikanakatta.
```

Exit codes are 0 for ok, 1 for an error, 2 for usage, 3 for a missing resource,
4 for a failed verification and 130 for a cancelled run. Every command accepts `--json`.

## Requirements

CachyOS/Arch with `ffmpeg`, `mpv` (libmpv), `uv` and Noto CJK fonts. Recognition
reuses existing Python environments, configured in `~/.config/kotowanko/config.json`:

```json
{"workers": {"faster-whisper": {"python": "~/.venvs/whisper/bin/python"},
             "reazonspeech-k2": {"python": "~/.venvs/reazonspeech/bin/python"}}}
```

Weights are discovered in `~/.cache/huggingface/hub` and in any `model_dirs` you configure.
Kotowanko never downloads models on its own.

## Data locations

| What | Where |
|---|---|
| Projects (`*.koto`, SQLite) | `~/.local/share/kotowanko/projects/` |
| Extracted audio cache | `~/.cache/kotowanko/audio/` (safe to delete) |
| Config | `~/.config/kotowanko/config.json` |

Source media is only ever read. Exports refuse to overwrite files without an explicit choice.

## Names stay consistent

Kotowanko finds character and other names in every episode of a series and gives them to the translator,
so ハル is "Haru" in episode 1 and in episode 9. This needs no setup.

- **How names are found:** dictionary name tags, names followed by an honorific (〜くん, 〜さん, 社長…) and repetition
  across episodes. Each found name gets a heuristic confidence label.
- **Where the English spelling comes from:** how the translator already wrote the name in context, or for names written in
  katakana, a subtitle-style romanisation (Tennoji, Yuki, no macrons).
- **Episode order:** batches recognise all episodes first, so episode 1 already benefits from names found in episode 7.
- **Recognition hints:** well-established names are also given to ReazonSpeech as hotwords. In tests this fixed
  misheard names such as 岳 → ガク, and left words like 中学 and 大学 alone. Hotwords need stronger evidence than
  translation hints: your own entries, high confidence, or seen in at least two episodes. When an episode is
  first recognised before a name is known, it is recognised once more, about 50 s of CPU time. Episodes you have
  already edited are never re-recognised automatically.
- **Fixing a spelling:** use **Names…** in the editor, or the command line:

```fish
./scripts/kotowanko names list "Episode 01.mkv"
./scripts/kotowanko names set ガク Gaku --input "Episode 01.mkv"     # yours is never overwritten
./scripts/kotowanko names off 桐 --input "Episode 01.mkv"
```

**Official cast list (optional, online).** In **Names…**, click **Look up cast online…**, or on the command line:

```fish
./scripts/kotowanko names lookup "Episode 01.mkv"                       # search; sends only the title
./scripts/kotowanko names lookup "Episode 01.mkv" --anilist-id 169315    # import that show's cast
```

This asks [AniList](https://anilist.co) for the official cast of an anime. It's the only time Kotowanko
contacts the internet, and only when you start it. Only the title you confirm is sent. The cast lookup:

- adds full names in Japanese order, given names, the katakana spellings that speech recognition writes, and
  nicknames (ガク → Gaku, 桐姫 → Kirihime);
- switches off names that are also ordinary words (桜, cherry blossom) until you switch them on;
- gives main and supporting characters to recognition as hotwords;
- never changes your own entries.

Live-action shows are not on AniList.

**Kanji names without English** can be romanised from the dictionary reading. This is a per-series switch
(*Romanise kanji names…* in **Names…**, or `names build --romanize-kanji on`). It is off by default because
readings are guesses: 岳 can be Gaku or Takeshi. If the translator already rendered a name's lines and never used
the guessed reading, that guess stays off.

Lists live in `~/.local/share/kotowanko/glossaries/`, one per series. The series name comes from the file name
(`[Group] Show - 01 (1080p).mkv` gives "Show"). Change it with `kotowanko names series PROJECT NAME`.

## Idle shutdown

Nothing Kotowanko starts stays in memory unused. After **3 hours** without use (`"idle_hours"` in
`config.json`, or Settings → Resources; 0 = never):

- the translation model is unloaded, which frees about 5 GiB of VRAM. The next translation loads it again in about 3 s;
- the GUI closes. Keyboard or mouse input, a running job and playback in the built-in player all count
  as use. A running job always blocks the shutdown. Edits are saved as you make them, so nothing is lost.

Recognition workers already exit as soon as their job ends. Players you open with **Play** are separate programs
that you close yourself.

## Documentation

[ARCHITECTURE](ARCHITECTURE.md) · [ROADMAP](ROADMAP.md) · [PROGRESS](PROGRESS.md) ·
[MODEL_RESEARCH](MODEL_RESEARCH.md) · [BENCHMARKS](BENCHMARKS.md) ·
[TROUBLESHOOTING](TROUBLESHOOTING.md) · [CHANGELOG](CHANGELOG.md) · [AGENTS](AGENTS.md)
