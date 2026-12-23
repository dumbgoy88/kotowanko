# CLAUDE.md

Read and follow [AGENTS.md](AGENTS.md): it is the shared instruction file for Claude and Codex.
Current state and the open tasks are in [PROGRESS.md](PROGRESS.md). Component notes load from
`src/kotowanko/<component>/CLAUDE.md` when you work there; past sessions are in `docs/history/` (read only
when needed).

Claude-specific notes:
- Delegate repetitive testing, benchmarking and bulk verification to Codex (T3 `delegate_task`,
  provider `codex`) with a self-contained brief and strict file ownership. Review its diffs
  and fix small findings yourself.
- The user's shell is fish. Give fish-compatible commands.
- Repo-local git identity is set. Commit focused changes. The remote is the public repo
  `github.com/dumbgoy88/kotowanko`. Push only when the user asks, and never commit local paths,
  media names or personal data, because the repo is public.
- Start a nested KWin only in its own D-Bus session: `dbus-run-session -- kwin_wayland --virtual ...`.
  On the real session bus, its exit disables the desktop's own shortcuts (Alt+Tab, Meta keys).
