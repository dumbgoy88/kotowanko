# Progress

Current state only; keep this file short. Replace what changed, don't append a diary: finished sessions go
to [docs/history/PROGRESS-LOG.md](docs/history/PROGRESS-LOG.md) (newest first), lessons that still apply go to
the component's note (see the component table in [AGENTS.md](AGENTS.md)), numbers go to BENCHMARKS.md.

## State (2026-12-19)
- Milestones 1–8 done except a built Flatpak (manifest written, SDK not installed). ROADMAP.md has the table.
- Songs checked on two real songs (numbers in BENCHMARKS.md); no constant timing shift is applied (measured).
- Episode translation quality (the user's priority): judged on 8 anime episodes from the user's library with
  English subtitle tracks (never the dub), on-screen chrF + blank share (`scratch/tq/`: `manifest.tsv` lists
  the files, not in Git; `onscreen.py`, `blanks.py`, `side.py`). Biggest loss found: dialogue never recognised
  under music; vocals-first ReazonSpeech shipped (BENCHMARKS.md "Anime: music before voice detection").
- Opening/ending songs found from audio shared with sibling episodes (♪, not translated); hiragana nouns get
  their usual kanji in the local translator's input (BENCHMARKS.md "Anime: opening/ending songs and kana nouns").
  First real use on a children's anime DVD series (user's library; files copied to MKV outside the repo).
- Second listen hears the vocals when recognition did and every uncovered stretch (the user found missed
  sentences on the children's DVD; BENCHMARKS.md "Anime: second listen on the vocals").
- Full suite: `.venv/bin/python -m pytest -q`, all passing.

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
1. Wordplay notes for the viewer (user's idea). Dictionary prototype `scratch/tq/wordplay.py`: pun call-outs
   (ダジャレ… → homophone, 私服/至福), twisted idioms (目に入れても…), half-idiom nicknames (人畜さん); 4 notes on 6
   episodes, all right, ~3 of 8 wordplay moments in the densest episode. The rest (invented puns like
   スパイ/酸っぱい, kanji-shape jokes, coinages) needs a model reading the scene: no capable local one is
   installed (the user deleted Qwen3-30B; Cydonia-24B / Rocinante-16B are roleplay tunes, untested).
2. Put the on-screen score into `kotowanko evaluate`; reconsider the editor default (Whisper "accurate" scored
   28.4 vs 30.9 for vocals-first ReazonSpeech, but its word confidence drives review flags) — ask the user.
3. Still-missed dialogue (16% on one romcom after the second-listen fix); character names heard as ordinary words (a surname split into 3 nouns).
   Misheard words still become confident English (お面 for 汚名 → "mask"); a spoken pun is lost (ドア/ドアホ).
   Idea: paste a series' opening/ending lyrics once and reuse them in every episode (now that songs are found).
4. A local reviewer that actually helps (Qwen3-30B-A3B gave nothing; a larger dense model won't fit 16 GB).
5. Flatpak build (needs the Freedesktop 25.08 SDK); "Try harder" on a real degraded TV capture; GUI polish.
