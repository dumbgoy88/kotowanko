# Progress

Current state only; keep this file short. Replace what changed, don't append a diary: finished sessions go
to [docs/history/PROGRESS-LOG.md](docs/history/PROGRESS-LOG.md) (newest first), lessons that still apply go to
the component's note (see the component table in [AGENTS.md](AGENTS.md)), numbers go to BENCHMARKS.md.

## State (2026-12-22)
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
- Looked-up cast (AniList) now pays off end to end: wrong name uses 61 → 36 on three name-heavy episodes,
  on-screen score unchanged. Consensus recognition (automatic with its pack; **More → Recheck all…** / `kotowanko consensus`) lowers
  misheard sounds on all eight caption episodes (458 → 411 missed cues), about half an hour an episode.
- With the TEN and anime-whisper packs: 375 missed cues, 18.4% kana CER. Only 30 cues of five kana or more have
  nothing at all; the gap to human subtitles is now wording and mishearing, not missing lines (BENCHMARKS.md).
- Branch `quality-phase1` holds this work, pushed, not merged. Full suite: `.venv/bin/python -m pytest -q`, passing.

## The user's machine (decisions in force)
- Translator: PLaMo-3-translate-8B (default, local). Claude/Codex only when the user picks them, per run.
- Installed optional packs: diarization, enhancement, Spleeter, RoFormer (kept by the user, opt-in in config),
  karaoke-timing (on: refines pasted lyrics).
- The user's Kaze wo Nuke project: second listen and translation done; **not** sent to any hosted service
  (user: "not yet"). Don't polish or translate it with Claude/Codex unless they ask.
- The user's test songs live outside the repo, read-only; their names and lyrics never go into Git. Scratch
  copies and scorers are in `scratch/song/` and `scratch/song2/` (`score.py vocals.wav x.koto`, `diag.py`
  prints the aligner's proposal per line, `shift.py` tries constant shifts).

## Open tasks
1. `quality-phase1` is pushed (not merged). The audit report (outside Git) lists what remains, ranked.
2. Measured (BENCHMARKS.md): on screen, better words and better cuts would each bring about +3; punctuation and
   joining lines do not help. Next: words of half-heard lines (30–90% right: 45% of the gain from perfect
   Japanese); a word or two stretched over 8–18 s of pause (still shown that long, flagged `density`);
   faster consensus (several lines per Whisper
   window); suggest looking up the cast when a series has none (it is what fixes misheard leads).
   Japanese Wikipedia readings: not needed (AniList's romanised names already give the readings).
3. Wordplay notes: called-out puns and twisted idioms are now marked (`wordplay` flags, `kotowanko notes`) and
   reach the review pass; two right notes on eight episodes. Not yet shown to the viewer (an ASS note line or
   a companion file: the user's call). Invented puns (スパイ/酸っぱい) need a model reading the scene.
4. Put the on-screen score into `kotowanko evaluate`. Done: the editor defaults to vocals-first ReazonSpeech
   and the consensus recheck runs on its own when installed (the user: accuracy over everything).
   `hallucination_silence_threshold`: measured, no clear effect.
5. Flatpak build (needs the Freedesktop 25.08 SDK); "Try harder" on a real degraded TV capture.
