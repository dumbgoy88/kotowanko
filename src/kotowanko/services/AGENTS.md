# Services

Shared by the GUI and the CLI: put new behaviour here first. Which component owns which file:

| Component | Files | Note |
|---|---|---|
| Recognition | `transcribe`, `pipeline`, `escalate`, `second_listen`, `consensus`, `line_cuts`, `crosscheck`, `diarize`, `variants`, `speech_models`, `resegment` | `asr/AGENTS.md` |
| Translation | `translate`, `review`, `glossary`, `cast_lookup`, `theme_songs` | `translate/AGENTS.md`; below |
| Songs | `lyrics`, `lyric_align`, `karaoke_timing`, `lyric_video`, `lyric_background`, `youtube`, `uploaded_lyrics`, `english_song` (text rules: `english/song_text.py`) | below |
| Import/export | `importer`, `export`, `video` (mux, burn-in), `queue` (batch), `study` (Anki), `romanize` | below |
| Packs | `installers` (lists every optional pack; each shows source, size, license before installing) | — |

## Songs
- **Japanese songs**: `presets.get("lyrics")` is Whisper large-v3 on RoFormer's vocals, singing found by loudness, when both
  are installed (else the older Spleeter + ReazonSpeech). `lyrics.analyze` then has Haas (or ReazonSpeech) hear the same
  vocals: disagreements are flagged, never forced; `_compare` adds lines only the second one has; Whisper's lines over
  music (`_is_invented`) and a passage it got stuck in (`_is_stuck`) are dropped. Voting per line did not help.
- Compare two hearings by time as well as words (`_line_up`, `NEAR`): by words alone a verse that comes back was taken for
  its repeat and 23 lines were added twice. An added line the aligner cannot find in the singing is dropped (`heard_once`).
  Test songs must repeat: openings of 1½ minutes hardly do (`scratch/jasong/comp.py` joins them A B A).
- `lyrics.retime`: heard and corrected lines get syllable times from the aligner; `formatting["timed_text"]` says what was
  timed, so only changed lines are done again (all lines still go to the aligner).
- `lyric_align`: pasted lyrics are used as written; kana alignment (Needleman–Wunsch) against every run gives a first
  place; barely-matched lines are flagged `lyric_timing_guess` and spread out.
- `karaoke_timing.listen` (optional packs, non-commercial models): one CTC pass over the whole song places every line, for
  both languages, with a wildcard between lines for singing the lyrics lack. Trust it over the recogniser when its line
  score reaches `SURE`; below that our own place is kept.
- `variants.backing_track`: the song minus RoFormer's voices. The separated voices are cached next to the audio, so
  recognising a song and taking its singer out separate only once.
- `lyric_background`: a picture or a video behind the lyrics. `theme_songs.find` places the song in the video by fingerprint
  (18 shows: exact to 6 ms, never found in another show; `scratch/bgvid/pos.py`). The song is tried at four offsets within a
  fingerprint step: half a step apart two copies of one recording may not match at all. A video is endless (repeated, or
  its last picture held), so the filter is cut to the song's length *before* it splits: an output with only a few frames
  never reaches its own `-t` and FFmpeg runs forever.
- `youtube`: a link becomes a file in `Videos/Kotowanko` before anything else happens, fetched once (found again by the id
  in its name). `is_link` says "not a file", `video_id` says "one YouTube video"; a link must stay text, `Path` breaks it.
  yt-dlp's size estimate starts at 100%, so progress counts pieces or real sizes only. Tests use a stand-in, never YouTube.
- `uploaded_lyrics`: subtitles from a video's uploader as lyrics, compared cue by cue with what was heard. Exact sounds only:
  the aligner counts same-vowel sounds, which any text has. 16 real sets of lyrics matched 66–99%, translations and other
  songs' lyrics at most 29% (`scratch/ytsubs/judge.py`). Coverage is checked too: one video's subtitles were only the spoken
  lines. A line nobody sang (voice silent during its cue) goes; one the recogniser merely missed stays. VTuber songs often
  have animated subtitles (1,500 cues for 59 lines): places on the screen are read apart, one cue per syllable is joined.
- Sheets from lyrics sites are messy: labels, recommendation lists, watermarks replacing lines, whole parts
  missing. Heard singing no lyric lines up with (≥ 8 sounds, ≥ 4 s) is reported (`AlignResult.unlisted`) and
  lines are kept out of it; never invent the missing words.
- **English songs** (`english_song`, preset `lyrics-en`): an English line lives in `text_ja` with `formatting.lang = "en"`.
  Whisper hears the words, its own aligner (pack `karaoke-timing-en`) times the syllables of recognised, pasted and
  corrected lines alike, always over the whole song: it finds lines Whisper missed, so where Whisper heard a line only
  decides flags. Its line score is a good judge (≥ −2.5: 96% of the words within 0.3 s; below: 73%). A wildcard
  between the lines takes singing the sheet lacks, and long ones are reported (`unlisted`).
- Japanese songs are measured on fansub karaoke with hand-timed syllables (69 songs; `scratch/jasong/`, not in Git:
  `pipe.py` runs the path, `pscore.py` scores words and times, `place.py` the aligner alone).
- English songs are measured on JamendoLyrics (20 songs, hand-timed words; `scratch/ensong/full.py`, not in Git):
  vocals by RoFormer, not Spleeter; singing found by the loudness of the vocals (`transcribe.loud_regions`), not by a
  voice detector, which hides verses; HeartTranscriptor heard worse than Whisper large-v3; line ends from the aligner's last letter (the loudness of the voice was worse).
- `char_times` has one time per character; in English the space after a word carries the time the word ends, and
  `romaji_body` finds the same times for the letters of any romaji, `karaoke_body` lights up whole syllables (a tag inside a word breaks its kerning, one per letter would show).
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
`test_lyric_align`, `test_karaoke_timing`, `test_lyric_video`, `test_lyric_background`, `test_youtube`, `test_uploaded_lyrics`, `test_english_song`, `test_japanese_song`, `test_importer`, `test_formats_out`, `test_srt`,
`test_video`, `test_queue`, `test_study`, `test_romanize_service`, `test_theme_songs`, `test_cli*`.
