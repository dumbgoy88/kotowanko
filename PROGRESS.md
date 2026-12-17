# Progress

Current state only; keep this file short. Replace what changed, don't append a diary: finished sessions go
to [docs/history/PROGRESS-LOG.md](docs/history/PROGRESS-LOG.md) (newest first), lessons that still apply go to
the component's note (see the component table in [AGENTS.md](AGENTS.md)), numbers go to BENCHMARKS.md.

## State (2026-12-16)
- Milestones 1–8 done except a built Flatpak (manifest written, SDK not installed). ROADMAP.md has the table.
- Songs checked on two real songs (numbers in BENCHMARKS.md); no constant timing shift is applied (measured).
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
1. A local reviewer that actually helps (Qwen3-30B-A3B gave nothing; a larger dense model won't fit 16 GB).
2. Flatpak build (needs the Freedesktop 25.08 SDK); "Try harder" on a real degraded TV capture; GUI polish.
