# Progress

Current state only; keep this file short. Replace what changed, don't append a diary: finished sessions go
to [docs/history/PROGRESS-LOG.md](docs/history/PROGRESS-LOG.md) (newest first), lessons that still apply go to
the component's note (see the component table in [AGENTS.md](AGENTS.md)), numbers go to BENCHMARKS.md.

## State (2027-01-01)
- Milestones 1–8 done except a built Flatpak (manifest written, SDK not installed). ROADMAP.md has the table.
- Recognition reference: Japanese caption tracks of streaming releases in the user's library (8 episodes,
  `scratch/audit/jaref/`, not in Git): kana CER and missed caption cues. Fansub on-screen chrF + blank share
  (`scratch/tq/`) stays the viewer-side check. Numbers in BENCHMARKS.md.
- Missing dialogue: second listen also sweeps undetected audio (heard on vocals and mix, both must agree):
  missed caption cues 580 → 458 of 2,582. 5.1 audio is recognised from the centre channel. `kotowanko
  diagnose P --at T` explains a missing line from what second listen recorded.
- Names: automatic entries 31% → 43% right (one count per episode, junk dropped, doubtful kinds off);
  hotwords only from yours, the looked-up cast, or high entries in 2+ episodes, and never allowed to delete
  speech (decoded with and without them).
- Looked-up cast (AniList): offered once per series before its first recognition (`cast_dialog.py`), and Haas now uses it
  (`services/heard_names.py`): on three name-heavy episodes a character named in the human subtitles is named in ours
  83% of the time with the trained weights (70% without them, 53% without the cast). The editor and `transcribe` pass
  the series' names too.
- Consensus recognition after ReazonSpeech (automatic with its pack; **More → Recheck all…** / `kotowanko consensus`)
  lowers misheard sounds on all eight caption episodes (458 → 411 missed cues), about half an hour an episode.
- **Haas-ja is the default recogniser** (pack installed here), 1-2 minutes an episode. Since 2026-12-24 it needs a clearer
  lead to write nothing (`silence_cost`), and this machine uses weights trained further on anime (`haas_weights`): 12.1% kana
  CER, 233 missed cues (13.4%, 315 before that day), English on-screen 37.0 → 38.3, 40.3 with Best quality.
  ReazonSpeech + second listen + recheck (18.4%, 375) stays as the fallback.
- **Best quality…** (`services/vote.py`, a translator of kind `vote`): PLaMo 8B, PLaMo 8B with the trained add-on,
  Index-Translate 35B and Gemma 4 26B translate in turn, the version they agree on is kept. Better than PLaMo 8B on 8 of
  8 held-out episodes, blind reading 15 to 7, six to eight minutes an episode. Training on twice the material changed nothing.
- **English karaoke videos** (`services/english_song.py`, `english/song_text.py`): Lyrics video… asks what is sung. Whisper on
  RoFormer vocals (on the graphics card) for the words, Echora's aligner for the syllables, two rows that take turns.
  94% of the words within 0.3 s on 20 public songs with hand-timed words (BENCHMARKS.md). The English timing pack is
  installed here.
- **Japanese songs** (`services/lyrics.py`): Whisper on RoFormer's vocals with Haas as second opinion, every syllable timed by
  the aligner: 49 → 15% of the sounds wrong on 20 anime songs not used to choose, 34 → 89% of the syllables within 0.3 s.
- **Export → Karaoke video…** uses the editor's lines; the video can leave the singer out and have the vote translate.
- **A video as the background** (`services/lyric_background.py`): lined up with the song by fingerprint when the song is in
  it, repeated when too short; a music video opened as the song is its own background.
- **YouTube links** (`services/youtube.py`) as the song or the background of a lyrics video, by the installed yt-dlp into
  `Videos/Kotowanko`. Its uploader's subtitles are the lyrics when they match the singing (`services/uploaded_lyrics.py`).
- Branch `quality-phase1` holds this work, not merged; pushed. Full suite: `.venv/bin/python -m pytest -q`, passing.

## The user's machine (decisions in force)
- Translator: PLaMo-3-translate-8B (default, local). `best` (the vote) is set up beside it; its models are in
  the data folder under `models/translators/`. Claude/Codex only when the user picks them, per run.
- Haas weights trained on anime: `models/haas-ja-anime` in the data folder, on in the settings; back with `kotowanko models
  haas-weights --original` (settings before: `config.json.before-trained-haas`). More training hours gave nothing; what is
  left to hear is names without a cast, background voices and overlaps.
- A name said where English would say "you" stays a name (the user: fine as it was said). Don't turn it into "you".
- Installed optional packs: diarization, enhancement, Spleeter, RoFormer (used for songs),
  karaoke-timing (on: times every Japanese line), karaoke-timing-en (English songs; brought the GPU separation).
- The user's Kaze wo Nuke project: second listen and translation done; **not** sent to any hosted service
  (user: "not yet"). Don't polish or translate it with Claude/Codex unless they ask.
- The user's test songs live outside the repo, read-only; their names and lyrics never go into Git. Scratch
  copies and scorers are in `scratch/song/` and `scratch/song2/` (`score.py vocals.wav x.koto`, `diag.py`
  prints the aligner's proposal per line, `shift.py` tries constant shifts).

## Open tasks
1. `quality-phase1` is not merged. The audit report (outside Git) lists what remains, ranked.
2. Next: a word or two stretched over long pauses; for ReazonSpeech, faster consensus (several lines per Whisper
   window).
   Japanese Wikipedia readings: not needed (AniList's romanised names already give the readings).
3. Wordplay notes: called-out puns and twisted idioms are now marked (`wordplay` flags, `kotowanko notes`) and
   reach the review pass; two right notes on eight episodes. Not yet shown to the viewer (an ASS note line or
   a companion file: the user's call). Invented puns (スパイ/酸っぱい) need a model reading the scene.
4. Put the on-screen score into `kotowanko evaluate`. Done: the editor defaults to vocals-first ReazonSpeech
   and the consensus recheck runs on its own when installed (the user: accuracy over everything).
   `hallucination_silence_threshold`: measured, no clear effect.
5. Flatpak build (needs the Freedesktop 25.08 SDK); "Try harder" on a real degraded TV capture.
