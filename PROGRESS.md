# Progress

Current state only; keep this file short. Replace what changed, don't append a diary: finished sessions go
to [docs/history/PROGRESS-LOG.md](docs/history/PROGRESS-LOG.md) (newest first), lessons that still apply go to
the component's note (see the component table in [AGENTS.md](AGENTS.md)), numbers go to BENCHMARKS.md.

## State (2026-12-16)
- Milestones 1–8 done except a built Flatpak (manifest written, SDK not installed). ROADMAP.md has the table.
- Last pushed: `0e50216` (fine karaoke timing). Since then (local): agent docs per component; `gui/main_window.py`
  and `cli.py` split into one module per page / command area (no behaviour change).
- Full suite: `.venv/bin/python -m pytest -q`, all passing.

## The user's machine (decisions in force)
- Translator: PLaMo-3-translate-8B (default, local). Claude/Codex only when the user picks them, per run.
- Installed optional packs: diarization, enhancement, Spleeter, RoFormer (kept by the user, opt-in in config),
  karaoke-timing (on: refines pasted lyrics).
- The user's Kaze wo Nuke project: second listen and translation done; **not** sent to any hosted service
  (user: "not yet"). Don't polish or translate it with Claude/Codex unless they ask.
- The user's test song lives outside the repo, read-only; its name and lyrics never go into Git. Scratch
  copies and scorers are in `scratch/song/` (`onset_score.py` scores timing against vocal onsets).

## Open tasks
1. Songs: confirm the karaoke timing and the (unapplied) +0.2 s line-start shift on a second song with a
   lyric sheet — the user is bringing one.
2. A local reviewer that actually helps (Qwen3-30B-A3B gave nothing; a larger dense model won't fit 16 GB).
3. Flatpak build (needs the Freedesktop 25.08 SDK); "Try harder" on a real degraded TV capture; GUI polish.
