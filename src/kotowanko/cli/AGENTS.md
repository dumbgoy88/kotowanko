# CLI

`__init__.py` (`main`: runs the command, maps exceptions to exit codes), `parser.py` (every command and its
options, in `--help` order), `common.py` (exit codes, `_print` for human/`--json` output, progress, Ctrl+C),
and the commands by area: `recognition.py`, `output.py` (export, mux, burn, romanize), `songs.py`,
`translation.py`, `batch.py` (subtitle, batch, queue), `data.py` (packs, UniDic, dictionaries).

## Rules
- Every GUI feature has a command, and both call the same service; commands only parse, call, print.
- A new command: its `cmd_*` function in the area module, its block in `parser.py`.
- `--json` output for everything; exit codes 0 ok · 1 error · 2 usage · 3 missing resource · 4 verification
  failed · 130 cancelled. Downloads need `--yes` after showing source, size and license.
- Relative imports here are one level deeper than in `kotowanko/` (`from ..services import …`).

## Tests
`test_cli`, `test_cli_translate`, `test_cli_romanize`; run commands with `.venv/bin/kotowanko …` or
`python -m kotowanko.cli` (the AppImage needs `--cli` first).
