# Progress

## Session 1c — 2026-12-13: accuracy work and one-step subtitles

**User goal:** a non-Japanese speaker enjoys Japanese media with good translations and minimal effort.

### Measuring accuracy (new)
`kotowanko evaluate P --reference MEDIA` scores a project's English against the media's embedded
official English track. It uses chrF in 30 s windows, verified identical to sacrebleu, and sync
metrics. Scores compare variants, and one reference is never "the" answer.

Episode 1 (full, Whisper large-v3 then PLaMo), each variant built from one recognition run:

| Variant | chrF | Start offset (median) | On-screen recall/precision |
|---|---|---|---|
| raw recogniser lines | 40.67 | −170 ms | 93% / 70% |
| subtitle split + VAD | 40.61 | +80 ms | 90% / 74% |
| split + VAD + sentence units (default) | 40.62 | −100 ms | 91% / 71% |

Segmentation fixes readability and sync without changing the words. The remaining gap comes from
recognition errors and translator context, which Codex is sweeping now (`scratch/eval2/RESULTS.md`).

### One step
- `kotowanko subtitle MEDIA…` and `kotowanko batch FOLDER --translate en` produce verified SRTs next to each video.
- The Home page has a **Make subtitles** panel for multiple files, with Play and Open in editor.
- Preflight checks fail fast when the dictionary, model or runtime is missing.

### Robustness fixes found this session
- An orphaned llama-server after the parent was killed: fixed with PR_SET_PDEATHSIG and verified with SIGKILL.
- Avoid `pkill -f`/`pgrep -f` patterns in agent shells: they match the shell itself. Use PIDs or `pgrep -x`.

---

## Session 1b — 2026-12-13: local translation (milestone 2, part 1)

### Done and verified on this machine
- PLaMo-3-translate-8B, the default translator, runs on Vulkan0 (RX 9070 XT) through a managed loopback llama-server,
  using a private copy of the Koharu llama.cpp fork: load 2.6 s, +5.2 GiB VRAM, about 0.18 s per line.
  It unloads after each CLI run, and the GUI has an "Unload translator" button.
- The real project's 24 Trillion Game lines were translated, exported to English SRT and verified.
  A manual English edit survived a second "Translate missing" run.
- A CP932 TXT (path with spaces and Japanese characters) was auto-detected, translated and exported to TXT with paragraphs kept.
- Pasted text goes through the Translate Text page into a text project, then translation (offscreen GUI script `scratch/gui_translate.py`).

### Commands
```fish
kotowanko models import-runtime <Koharu install>/bin --name llama.cpp-plamo   # once
kotowanko models add-translator plamo-3-translate --gguf <models dir>/plamo-3-translate-8b/plamo-3-translate-8b-Q4_K_M.gguf --format plamo --default
kotowanko translate project.koto --target en --export srt
kotowanko translate notes.txt --encoding cp932 --export txt     # encoding optional
echo 昨日、学校に行かなかった。 | kotowanko translate - --export txt --output-dir ~/out
```

### Known limits
- PLaMo doesn't accept style, honorific or glossary instructions. Those options apply only to
  `json-batch` instruct models, and no such model is installed or tested yet.
- Inline formatting tags round-trip only through ⟦n⟧ placeholders. PLaMo sometimes drops or moves them,
  and validation flags this (⚑).
- No glossary UI, translation memory, romaji or ASS import yet.

### Readings and romaji (done)
- The user chose fugashi with full UniDic 3.1 (502 MiB download), stored at `~/.local/share/kotowanko/dicts/unidic-3.1.0`.
- The regression case passes: 昨日、学校に行かなかった。 → `Kinō, gakkō ni ikanakatta.` (`tests/test_romaji_core.py`).
- The real project's 24 lines were romanized to SRT and verified. Hiragana TXT export also works.
- Codex is sweeping edge cases: `tests/test_romaji_systems.py` and `scratch/romaji/suspect.md`.

### Exact next task
1. A series glossary and translation memory in the project DB, fed into the JSON-batch prompts and used as
   PLaMo history examples.
2. ASS import with dialogue/command separation (shared with milestone 6).
3. A reading-override UI: click a word in the editor, edit its kana (this becomes the dictionary panel in milestone 4).

---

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
