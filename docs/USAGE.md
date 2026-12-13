# Working with subtitles

## Review an episode

Click a line to seek or double-click to play. Set pre-roll, post-roll, loop
and speed for difficult passages. **Ctrl+Enter** saves and advances in the
Japanese editor. Editing Japanese marks existing readings and translations
stale. Check manual and approved lines yourself when you see ⟳. A ⚑ on a
translation means validation found a possible problem.

```fish
kotowanko transcribe clip.mkv --language ja --preset accurate --start 3:00 --end 5:00 --export srt --export txt --output-dir ~/Subtitles
kotowanko translate clip.ja.srt --target en --export srt
kotowanko romanize --text '昨日、学校に行かなかった。' --system hepburn
```

Text input supports UTF-8, UTF-16, CP932/Shift-JIS, EUC-JP and ISO-2022-JP.
Romaji options include modified and traditional Hepburn, Kunrei and Nihon-shiki,
with macrons, circumflexes, kana-faithful or ASCII long vowels.

## Series names

The series normally comes from the filename. For example, `[Group] Show - 01
(1080p).mkv` becomes “Show”. Use **Names… → Change series…** to correct it.
In automatic mode a translated batch recognises episodes before translation,
so names found later can help earlier dialogue.

Dictionary tags, honorifics, titles and repetition provide heuristic evidence.
Spellings can come from existing translations or kana romanisation. ReazonSpeech
uses stronger evidence for recognition hints, including user entries, high
confidence or appearances in multiple episodes. New hints can cause another
recognition pass on untouched projects. Projects with user edits are protected
from that automatic pass.

```fish
kotowanko names series Show.koto "Show"
kotowanko names build Show.koto --romanize-kanji on
kotowanko names off 桐 --input Show.koto
kotowanko translate Show.koto --force
```

Guessed kanji readings are off by default because names have multiple readings.
A guess contradicted by previous translations can stay disabled. Correct a
misheard name in Japanese first. For a spelling change, fix the glossary and
use `--force` to refresh machine translations.

**Optional anime cast search** uses AniList. The GUI asks you to confirm the
title. The CLI sends `--title` or the inferred series immediately. Replace
`ID` below with a search result to fetch that cast.

```fish
kotowanko names lookup --series "Show" --title "Show"
kotowanko names lookup --series "Show" --anilist-id ID
```

Review imported Japanese names, readings and nicknames. Common words can be
disabled until you enable them. Main and supporting characters can guide
recognition. Your own entries survive imports.

## Export and storage

SRT export joins translation continuations. For machine timing it aims for a
0.2 s lead-in, 0.3 s lead-out, 1 s minimum duration and 0.04 s gap where space
permits. It never shortens a line below its spoken end. To skip this padding,
use `kotowanko export Show.koto --format srt --languages en --raw-timing`.
Untimed text projects export to TXT. Use separate output directories for
episodes with the same filename.

Projects, glossaries, dictionaries and imported runtimes live under
`$XDG_DATA_HOME/kotowanko` (normally `~/.local/share/kotowanko`). Back up
`projects/` and `glossaries/` with the app closed. The extracted audio cache
at `~/.cache/kotowanko/audio` can be deleted when idle. Settings use
`~/.config/kotowanko`. Recognition workers exit after their jobs. External
players opened with **Play** remain under your control.

Use `--help` for command options and `--json` on subcommands for scripts.
Exit codes are 0 success, 1 error, 2 usage, 3 missing resource, 4 verification
failure and 130 cancellation.
