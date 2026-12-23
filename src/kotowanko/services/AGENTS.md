# Services

Shared by the GUI and the CLI: put new behaviour here first. Which component owns which file:

| Component | Files | Note |
|---|---|---|
| Recognition | `transcribe`, `pipeline`, `escalate`, `second_listen`, `consensus`, `line_cuts`, `crosscheck`, `diarize`, `variants`, `speech_models`, `resegment` | `asr/AGENTS.md` |
| Translation | `translate`, `review`, `glossary`, `cast_lookup`, `theme_songs` | `translate/AGENTS.md`; below |
| Songs | `lyrics`, `lyric_align`, `karaoke_timing`, `lyric_video` | below |
| Import/export | `importer`, `export`, `video` (mux, burn-in), `queue` (batch), `study` (Anki), `romanize` | below |
| Packs | `installers` (lists every optional pack; each shows source, size, license before installing) | — |

## Songs
- `lyrics.analyze`: lyrics preset (Spleeter vocals → ReazonSpeech) plus a second hearing (Whisper); where they
  roughly agree, Whisper's words with ReazonSpeech's timing; disagreements flagged, never forced; lone fillers
  heard over music dropped.
- `lyric_align`: pasted lyrics are used as written; kana alignment (Needleman–Wunsch) against every run
  decides where each line is sung; barely-matched lines are flagged `lyric_timing_guess` and spread out.
- `karaoke_timing` (optional pack, non-commercial model): one CTC pass over the whole song refines syllables
  of heard lines; guessed lines are sent too (they absorb their sounds) but keep their estimate. A line moves
  at most 1.5 s unless the aligner is sure (score ≥ −1.2): our placement can be wrong by 10 s after a bridge.
- Sheets from lyrics sites are messy: labels, recommendation lists, watermarks replacing lines, whole parts
  missing. Heard singing no lyric lines up with (≥ 8 sounds, ≥ 4 s) is reported (`AlignResult.unlisted`) and
  lines are kept out of it; never invent the missing words.
- The user's test song and its lyrics never go into Git; test lyrics are invented. Timing is scored against
  vocal onsets with `scratch/song/onset_score.py` (no ground truth exists; label it as such).

## Opening/ending songs
- `theme_songs.mark` (one-step subtitles, before translating): audio shared with ≥ 2 of up to 4 sibling episodes
  (same `series_from_filename`, same folder) for ≥ 20 s marks lines `formatting.theme_song`. Translate and review
  skip them, export shows ♪ when no English exists, machine English on them is dropped when marked (yours kept).
  Own Philips fingerprint (numpy + ffmpeg, cached in the cache dir); `fpcalc` put an ending 11 s early.
- Never caught dialogue on 8 episodes (BENCHMARKS.md). A recap shared with one episode is not marked.

## Import/export
- Times are integer ticks; round only in the format writers (`formats/`). Exports are read back and verified.
- Never write next to or over source media; the queue publishes atomically and resumes without duplicates.

## Tests
`test_lyric_align`, `test_karaoke_timing`, `test_lyric_video`, `test_importer`, `test_formats_out`, `test_srt`,
`test_video`, `test_queue`, `test_study`, `test_romanize_service`, `test_theme_songs`, `test_cli*`.
