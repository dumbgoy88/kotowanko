# Project store

`store.py`: the SQLite `.koto` project (sources, runs, immutable `raw_segments`, editable `segments`,
`history`). Details in ARCHITECTURE.md ("Data integrity", "Time model").

## Rules
- `raw_segments` is append-only (UPDATE/DELETE rejected by triggers): what a model said is never rewritten.
- Every user-visible change is one `with proj.edit("Label") as g:` group (`g.insert` / `g.update(seg, before)`),
  so Ctrl+Z undoes it as one step; the history survives reopening. A new edit drops the redo branch.
- Editing Japanese marks romaji and translations stale; never rewrite derived fields silently.
- Re-recognising soft-deletes only untouched machine lines; edited, approved or locked lines stay.
- Schema changes need a migration and must open older projects; the user has real projects in
  `~/.local/share/kotowanko/projects` — work on copies.

## Tests
`test_store` (immutability, undo/redo across reopen, crash mid-transaction, split/merge, locks, stale marking).
