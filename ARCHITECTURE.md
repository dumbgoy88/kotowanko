# Architecture

```
GUI (PySide6)            CLI (argparse, --json, exit codes)
      \                        /
       services/ (transcribe, export)   ← single implementation of each workflow
         |        |          |
      media/    asr/      project/store.py (SQLite *.koto)
   probe,extract engines,     raw_segments (immutable) · segments · runs · history
                 runner,flags,presets
                    |
         workers/*.py  — run in existing venvs as isolated processes (JSON lines)
         fw_worker.py  (~/.venvs/whisper: faster-whisper/CTranslate2, Silero VAD)
         reazon_worker.py (~/.venvs/reazonspeech: sherpa-onnx ReazonSpeech k2)
         karaoke_align_worker.py ($XDG_DATA_HOME/kotowanko/runtime/karaoke-timing: CPU torch + transformers,
                                  optional pack; syllable timing of pasted lyrics)
```

## Pasted lyrics
`services/lyric_align.py` turns the lyrics and every recognition run of the song into kana and aligns
them (Needleman–Wunsch), which decides where each line is sung; lines that barely matched are flagged
`lyric_timing_guess` and spread between their neighbours. With the `karaoke-timing` pack,
`services/karaoke_timing.py` then spells each kana sound in romaji and the worker force-aligns all the
lines in one CTC pass over the separated vocals (the model hears up to 6 minutes at once). Heard lines take
the new syllable times unless their start moved more than 1.5 s or the letters scored too low; guessed lines
are sent too (so their sounds are not matched to a neighbour) but keep their estimate. Any failure keeps the
kana alignment's timing.

## Time model
- Each stored time is an integer tick count with an explicit time base (`tb_num/tb_den`).
- Recognized segments use `segment_timebase(stream_tb, 16000)`, the lcm of the stream base
  and the ASR sample rate. That is 1/16000 for Matroska, 1/720000 for MPEG-TS and 1/7056000 for 44.1 kHz audio,
  so both stream ticks and sample positions are exact.
- **Presentation timeline** means seconds since the container's `start_time`, which is
  what mpv `time-pos` and subtitle files use.
- Extraction maps sample `n` to `origin + n/16000`. FFmpeg runs with `-copyts`, an explicit
  `asetpts=PTS-(format_start+range_start)/TB` rebase and
  `aresample=async=1:first_pts=0` to pad or trim, then `atrim` to the range end.
  Without `-copyts`, MPEG-TS silently lost a 0.49 s audio offset (found and fixed during development).
  This is verified on MKV/MP4/TS fixtures with nonzero offsets
  (`tests/test_extract.py`) and on real media against an independent full decode (0.19 ms).
- Rounding happens only in format writers: milliseconds for SRT, centiseconds for ASS (planned).

## Data integrity
- `raw_segments` stores what the model said, including words, scores and settings.
  UPDATE and DELETE are rejected by triggers.
- `segments` are the editable lines. Each has a stable UUID and `parent_ids` that are kept
  across split and merge, plus review state, flags (each marked heuristic or not), locks,
  reading overrides, romaji and translations.
- Each edit is one transaction and one history group with before/after snapshots.
  Undo/redo is stored in the database, and a new edit discards the redo branch.
- Editing Japanese marks romaji and translations **stale** and never rewrites them.
- Re-running recognition over a range soft-deletes only *untouched* machine lines.
  Edited or approved lines are kept, and new overlapping lines are flagged `overlaps_manual`.
- An extraction is cached by source fingerprint, stream, range, filter chain and format version.
  The VAD cache key also includes the VAD parameters.

## Workers
`asr/runner.py` starts `python worker.py` with the request on stdin. The worker writes JSON
events (`info`, `progress`, `segment`, `vad`, `done` or `error`) to a duplicated stdout fd,
while library prints go to stderr. Workers run in their own session at nice 5 with bounded
thread env vars. Cancellation sends SIGTERM and then SIGKILL to the process group. `done`
carries the backend actually used (device, compute type), RTF and rusage (CPU, peak RSS).

## Names
`japanese/names.py` finds name candidates in Japanese lines. The evidence is UniDic proper-noun tags, honorifics and titles,
unknown words and repetition at token boundaries. It labels each candidate with a heuristic confidence. `services/glossary.py`
keeps one JSON glossary per series (`$XDG_DATA_HOME/kotowanko/glossaries/`) and rebuilds the auto entries from every
project of that series. The English for an entry comes from the user, from the translator's majority spelling matched
to the reading, or from romanising a kana-written name. Translation passes only the enabled entries found in each line.
PLaMo gets them through its PFML3 `glossary` element, and json-batch models through the system prompt.

### Network surface
Installers download their data only when the user runs them, and print the sources, sizes and licenses
first. These are `kotowanko models get-unidic`, `kotowanko dict install` (EDRDG JMdict/KANJIDIC2/JMnedict)
and the model installers. Apart from them, two modules contact the internet. `services/youtube.py` runs the installed
`yt-dlp` for a YouTube link the user gave as a song or background. YouTube gets the video's id, without the rest of the
link; yt-dlp's own settings are ignored and no browser cookies are used. `services/cast_lookup.py` talks
to `graphql.anilist.co` and runs only when the user presses Search in the lookup dialog (offered once per series before its first recognition, or from **Names… → Look up cast online**), or
from `kotowanko names lookup`. The request contains only the
show title the user confirmed, or the AniList id they picked. Responses are untrusted: names are cleaned
and length-limited, and are only ever stored as glossary entries with `origin: "online"`. The user can
review and switch them off, and their own entries always win. The lookup also stores the show's synopsis
and genres (HTML stripped, 1,200 characters at most) as context for the review pass.

The review pass (`services/review.py`) and the hosted translator (model ids `claude[:model]` and `codex[:model]`,
`translate/hosted.py`, never a default) are the only features that can hand dialogue to a hosted model, and
only when the user starts it and names Claude or Codex. It never calls an API itself: it runs the user's
installed CLI (`claude -p --tools "" --strict-mcp-config --setting-sources "" --no-session-persistence`, or
`codex exec --sandbox read-only --ephemeral`) in an empty temporary folder, with the lines as JSON on stdin and
a JSON schema for the answer. The prompt marks all media text as data. Answers are validated (known ids,
non-empty, the usual line checks) before anything is written, and every change keeps the previous English as
`review.draft`. A local instruction model on the managed llama-server is the offline alternative.

## GUI
`gui/main_window.py` is the window and page stack; each page has its own module (`editor_page.py` with
its action mixins, `home_page.py`, `translate_text_page.py`, `models_page.py`, `settings_page.py`). Unfinished
pages stay hidden. Recognition runs in a `QThread` that calls the same service as the CLI, and
the worker process is separate again. The managed llama-server is started from one long-lived
spawner thread with PR_SET_PDEATHSIG. It dies with Kotowanko and survives between jobs. A watchdog
unloads it after `idle_hours` unused, and the GUI's `IdleWatcher` closes the app after the same idle time.
Playback uses the libmpv OpenGL render API
(`gui/player.py`), which works under Wayland. Single-key review shortcuts live on the segment table only,
so they never fire while typing or composing with an IME.
