# Progress

## Session 1 — 2026-12-13 (Claude lead, Codex tests/benchmarks)

### Milestone 1: done and verified
On real media (`<media>/[Group] Trillion Game - 01 …mkv`, read-only), the
full workflow was exercised: open → pick track 1 (jpn AAC) and range 03:00–05:00 → recognize with
Whisper large-v3 (Accurate) → 24 timed lines → click and replay one (libmpv on Wayland: seek landed
on the right line, auto-stopped at end + post-roll) → correct 元金 → 現金 → close, reopen →
export UTF-8 SRT and TXT → read back and verified (24 events, identical ms times).

Sync evidence: synthetic MKV/MP4/TS offset fixtures within 0.1 ms; real extraction vs independent decode
0.19 ms; segment starts vs English fansub cues median +120 ms (lead-in). See BENCHMARKS.md.

### Last working commands
```fish
.venv/bin/python -m pytest -q                         # 49 passed, 1 skipped (realmodel opt-in)
KOTOWANKO_REALMODEL=1 .venv/bin/python -m pytest tests/test_realmodel.py   # 1 passed
.venv/bin/kotowanko doctor                            # OK; all 3 models infer on CPU
.venv/bin/kotowanko transcribe "<ep01.mkv>" --preset accurate --start 3:00 --end 5:00 \
    --project scratch/tg/ep01.koto --export srt --export txt --output-dir scratch/tg
./scripts/kotowanko-gui scratch/tg/ep01.koto
```

### Tested
Unit: timebase, SRT/TXT, store (immutability, undo/redo across reopen, crash mid-transaction,
split/merge, locks, stale marking, portable copy), extraction mapping (3 containers × 3 range starts),
flags. CLI (Codex): exit codes, `--json`, Unicode paths with spaces, export overwrite rules, edit/undo.
GUI offscreen: open, IME-safe shortcuts, Ctrl+Enter save and advance, J/A keys, undo, export.
GUI on Wayland: mpv rendering and segment playback (manual script `scratch/gui_mpv.py`).

### Known gaps and failures
- All recognition is CPU-only. There is no AMD GPU backend for CT2 or sherpa-onnx (see MODEL_RESEARCH.md).
- No IME is installed system-wide (fcitx5-mozc), so Japanese typing in the editor is untested.
- large-v3 produces lines of about 10 s. No subtitle-oriented segmentation yet.
- Five-second passage escalation works only by running a short range (existing edits are preserved).
  There is no candidate comparison UI yet.
- Bugs found by Codex (missing project exit code, `edit` without `--text`, SIGINT handler leak,
  zero-length event at range end) and the SRT timing-arrow injection are fixed and have tests.

### Exact next task (milestone 2, part 1)
1. `kotowanko/text/encoding.py`: detect UTF-8 (with or without BOM), UTF-16, CP932/Shift-JIS, EUC-JP and
   ISO-2022-JP with manual override and a preview. Tests use generated fixtures in each encoding.
2. `kotowanko/romaji/`: modified Hepburn (macrons), traditional Hepburn, Kunrei and Nihon-shiki, with
   particles は/へ/を and small っ/ん. Regression case: 昨日、学校に行かなかった。 → `Kinō, gakkō ni ikanakatta.`
   Morphology backend: evaluate SudachiPy and pykakasi (ask before installing dictionaries).
3. Translation adapter for a local OpenAI-compatible server. The first target is the existing
   `<local llama.cpp build>/llama-server` with PLaMo-3-translate (check its license),
   using structured ID-keyed batches and validation (missing, duplicate, invented or reordered IDs,
   protected tokens).
4. Delegate the encoding/romaji fixture tests and translation-validation fuzzing to Codex.

### Relevant paths
- Code `src/kotowanko/`, tests `tests/`, scratch (ignored) `scratch/`
- Benchmarks raw: `scratch/bench/results.json`
- Existing venvs reused: `~/.venvs/whisper`, `~/.venvs/reazonspeech`
- Weights: `~/.cache/huggingface/hub/models--{Systran--faster-whisper-large-v3,Systran--faster-whisper-small,reazon-research--reazonspeech-k2-v2}`
