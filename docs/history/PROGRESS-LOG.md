# Session log (history)

Past sessions, newest first. Not read by default: the current state is in [PROGRESS.md](../../PROGRESS.md) and
the lessons that still apply are in the component notes (`src/kotowanko/*/AGENTS.md`). Measurements are in
[BENCHMARKS.md](../../BENCHMARKS.md).

## 2026-12-21: translation-quality audit and its first fixes
- Audit of missing dialogue, names and translation quality (report kept outside Git: it names the user's media).
  Japanese caption tracks in the library became the recognition reference; findings in BENCHMARKS.md
  ("Anime against Japanese captions").
- Shipped on branch `quality-phase1` (not pushed): the sweep of undetected audio in second listen, the centre
  channel for 5.1, `kotowanko diagnose`, name-list hygiene, guarded name hotwords, cast-import fixes, character
  gender for the review pass, chunked voice separation (a film had OOM-killed the session), second listen kept
  to the recognised range, and small fixes (gap ownership, Spanish-as-English, identical PLaMo retry,
  continuation rows). The duplicate-check "fix" (B3) was measured harmful and reverted.

## Session 3, end — 2026-12-15/16: karaoke timing and agent docs
- yohane tried (user: "TRY it"), then built in as the optional `karaoke-timing` pack: one CTC pass over the
  whole song (the model needs long context), unheard lines included so their sounds are absorbed. Syllables
  85 → 40 ms, line starts 140 → 30 ms from vocal onsets on the user's song (BENCHMARKS.md). Pushed `0e50216`.
- An unattributed commit `415a49b` (an early snapshot of this work) was pushed by something other than this
  session while work was in progress; it held only code. Told the user.
- Agent docs reorganised (user's request, to save context): this log moved out of PROGRESS.md; per-component
  `AGENTS.md` notes (with a `CLAUDE.md` importing each) in `src/kotowanko/*/`.

## Session 3 — 2026-12-15: translation quality (user: "is there a way to improve the translation even further?")
- Idiom hints to PLaMo were measured and rejected: chrF within noise and PLaMo copies glosses verbatim.
  They now go to the review pass as notes (`japanese/idioms.py`).
- Review pass (`services/review.py`) with the user's Claude Code / Codex CLIs or a local model. Results in
  BENCHMARKS.md: Claude Opus +4 chrF on both episodes, Sonnet +1.3, Codex +0.6.
- Second listen run on the user's real Kaze wo Nuke project at their request (backup in
  `~/.local/share/kotowanko/backups/`), then translated.
- Approved download: Qwen3-30B-A3B-Instruct-2507 Q4_K_M (17.3 GiB, Apache-2.0) as a local reviewer candidate.

- Qwen3-30B-A3B tested as a local reviewer (`--fit-memory`): no gain (chrF 43.12/40.96 vs 43.07/41.01), one
  meaning reversed. Registered as `qwen3-30b-a3b`; the user decides whether to keep the 17.3 GiB file.

- The user had the Qwen3 model deleted and unregistered (no gain). Commits up to 39e6da3 pushed at their request.
- Hosted translator (user: "implement the ability to send lines or the whole Japanese raw to codex or Claude
  cli"): `translate/hosted.py` holds the CLI runners (moved from review.py); `claude[:model]`/`codex[:model]`
  are translator ids; 60-line batches, 3 in parallel, Japanese-only context for lines being redone.
  GUI **Claude/Codex…** with whole episode / selected lines; the segment list is multi-select now.
  Trillion Game ep01: Opus alone chrF 46.72 in 45 s (PLaMo 43.07, PLaMo + Opus polish 47.14).

- Session 3, later (user: romaji "with a button", "take an image plus audio, and make a lyrics video", app icon,
  and a bug report): `services/lyric_video.py` + `gui/lyric_video_dialog.py` + `lyric-video` CLI; romaji
  buttons and list mode; app icon installed by `gui/app.py`. Bug: on the user's song project, re-recognising
  with Accurate replaced 46 lyric lines by 4 (Whisper on the full mix heard one phrase); the guard in
  `transcribe._store_results` (`allow_fewer`) now holds such runs back. The user's lines are recoverable with
  Ctrl+Z ×5 in that project (told the user; the project was not touched).

- Pasted lyrics (`services/lyric_align.py`) and filler removal, tested on a song the user supplied (local file,
  not named in the repo). Whisper beat ReazonSpeech on that song's text (12% vs 20% kana error).

### Exact next task
1. Songs: done — Whisper writes the lines (19.8% → 12.8%); RoFormer opt-in (kept, user's choice); karaoke
   aligner built in as the optional `karaoke-timing` pack (installed on the user's machine; syllables 85 → 40 ms
   from onsets). The +0.2 s line shift was not applied (fine timing fixes line starts where installed).
   Needs a second song with a lyric sheet to confirm on.
2. Polish or translate the user's real Kaze wo Nuke project with Claude only if they say so (the user said
   "not yet").
2. A local reviewer that actually helps is still open: a larger dense model would not fit 16 GB.


## Session 2 — 2026-12-14: milestones 2–8 finished (user: "finish milestones")
- Claude did milestones 3, 5, 6 and 7, plus the GUI for 4 and 8. Codex did 4 (dictionary backend), 2 (ASS
  translation, memory, terms) and 8 (queue) in separate checkouts, and wrote the tests. Claude reviewed and fixed
  their findings: LRC injection, ASS tag fail-closed, no-hardlink publishing, part-of-speech lookup.
- Approved downloads:
  - EDRDG dictionaries (25 MB, CC BY-SA 4.0);
  - sherpa-onnx packs: diarization (35 MB, MIT/Apache-2.0), enhancement (10.8 MB, MIT/Apache-2.0), Spleeter (35 MB, MIT).
- Measured:
  - diarization threshold 0.9 against the official speaker names on ep01 (purity 0.79, consistency 0.74);
  - burn-in with VAAPI HEVC about 4× faster than x264;
  - mux packet counts identical;
  - the season queue interruption test passed on ep05–07.
- Remaining:
  - a built Flatpak (SDK not installed);
  - "try harder" on a real degraded TV capture;
  - a forced aligner if the recogniser token times prove too coarse;
  - GUI polish.

### Exact next task
1. Rebuild the AppImage (`./packaging/appimage/build.sh`) so the demo build has the new features.
2. Try "Try harder" and lyrics mode on more material, and tune the variant set by what actually wins.

## 2026-12-13 — milestone 2 styled subtitles and series memory

- Added ASS/SSA import and preserving export in `services/importer.py` and
  `services/export.py`, plus memory and terms in `services/translate.py` and
  `services/glossary.py` under `src/kotowanko/`. Hidden events are available
  through `Project.segments(include_hidden=True)`.
- Last command `PYTHONPATH=src KOTOWANKO_REALMODEL=0 .venv/bin/python -m pytest -o addopts='' -q -rs`
  used the main checkout's venv. 425 passed, no failures, one opt-in real
  model test skipped. Synthetic ASS/SSA and loopback fake LLM only for M2.
- Next task is integration review of the CLI workflow in `docs/USAGE.md`
  and styled playback acceptance with libass for milestone 6.

## 2026-12-13 — milestone 8 persistent subtitle queue

- Added `src/kotowanko/services/queue.py`, queue CLI and resumable `batch`.
  `tests/test_queue.py` uses fake pipeline steps for both crash points,
  partial publication, cancellation, retries, lock contention and CLI results.
- Last command `PYTHONPATH=src .venv/bin/python -m pytest -o addopts="" -q -rs`
  using the parent checkout's venv passed 426 tests with no failures.
  The opt-in real model test was skipped. No real-season acceptance run.
- Next task is to connect the GUI Make subtitles panel to `Queue.add` and
  `Queue.run` in a worker thread, then check an interrupted season end to end.

## 2026-12-13 — milestone 4 offline dictionary backend

- Installed the three approved EDRDG files with `kotowanko dict install`.
  SQLite quick_check passed on the 243,818,496-byte XDG index in
  `kotowanko/dicts/jmdict/`. Checked 会っ → 会う, 食べた → 食べる, 高かった → 高い,
  計算高い, 死角, お年玉, 学 and both 祁答院 readings.
- The first Anki test exposed a kana lemma replacing a written proper name.
  Export now keeps the written name. Fixture resume, rollback, glossary
  disagreement, CLI and study tests passed. No outstanding test failures.
- Last suite command `PYTHONPATH=src .venv/bin/python -m pytest -o addopts="" -q -rs`
  using the parent checkout's venv passed 412 tests. The opt-in real model test was skipped.
- Next task is the GUI dictionary panel using `src/kotowanko/japanese/dictionary.py`
  and `src/kotowanko/services/study.py`. Update the network descriptions in
  ARCHITECTURE.md and AGENTS.md for explicit dictionary installation.

## 2026-12-13 — newcomer documentation and Linux packaging

- Reworked README.md and added docs/INSTALL.md, docs/USAGE.md and docs/PACKAGING.md.
  Regenerate docs/screenshots/ with `.venv/bin/python scripts/make_screenshots.py`.
  The offscreen sample is imported SRT with manual translations and isolated settings.
- `./packaging/appimage/build.sh` produced the ignored dist/Kotowanko-x86_64.AppImage
  (129,890,808 bytes). Version, CLI doctor with and without inference, sample romanisation
  and a five-second offscreen launch passed. Doctor used a synthetic tone on all three
  installed models. Hardware playback and fresh distribution installs were not tested.
- Flatpak JSON, source references, wheel hashes, desktop entry, desktop ID and XML syntax
  checked. No SDK or flatpak-builder installed, so no build. AppStream validation failed
  on missing metadata license. No license selected. The project lacks a LICENSE file
  despite the MIT field in pyproject.toml.
- Last suite command `.venv/bin/python -m pytest -o addopts="" -q` passed 402, skipped 1.
- Next task is to confirm project and metadata licenses, then validate the metainfo again
  and build packaging/flatpak/io.github.dumbgoy88.Kotowanko.json on a Freedesktop 25.08
  SDK host. Check sandbox worker execution, codecs and the managed translation runtime.

## Session 1e — 2026-12-13: automatic series name glossary (user request)
- Ministral-3-14B was deleted at the user's request: 9.6 GB weights and the config entry. PLaMo-31B was declined
  because the reported gain is too small.
- PLaMo now gets direct PFML3 prompts (`glossary` and `context` elements); the parity with the chat template is checked.
- Name glossary:
  - Code: `japanese/names.py`, `services/glossary.py`, the `kotowanko names` commands and the GUI **Names…** dialog.
  - Behaviour: translation refreshes it automatically (`--names auto`). Batches recognise all episodes first.
  - Measured on ep01–02: names matched 19/20 → 20/20, chrF +0.1 on both episodes (BENCHMARKS.md).
- Codex is writing tests: `tests/test_names.py`, `tests/test_glossary.py` and `tests/test_plamo_prompt.py`.

### Online cast lookup and kanji toggle (user approved, same session)
- The lookup is user-started, sends only the title, and is the only network code (`services/cast_lookup.py`).
- Trillion Game result: 55 names, 46 used as hotwords. Ep01 recovered 「うるせぇな桐姫」, matching the
  official "Shut up, Kirihime.", and no false insertions were found in the diff.
- The kanji romanisation toggle is saved per series and off by default.
- Next: publish `github.com/dumbgoy88/kotowanko`, public, after scrubbing local paths from the history. Codex
  is handling README, install instructions, screenshots and AppImage/Flatpak packaging.

### Recognition hotwords (done, same session)
- Series names now bias ReazonSpeech through sherpa-onnx hotwords. The details and measurements are in BENCHMARKS.md.
- Code: `pipeline.series_hotwords`, `pipeline.refine_names`, and `hotwords` in `reazon_worker`.
- Codex is writing `tests/test_hotwords.py`.

### Exact next task (old list, item 1 done)
1. Use the glossary on the recognition side as well. ReazonSpeech (sherpa-onnx transducer) supports hotwords with
   modified beam search, so feeding the series names back could fix misheard names (岳/学 for ガク).
2. Use English speaker names from an embedded English track, when one exists, as spelling evidence.
3. Run episodes 03–07 through the full pipeline to measure the glossary across a whole season.

## Session 1d — 2026-12-13: measured defaults and idle shutdown

### Decisions from measurements (details in BENCHMARKS.md)
- **One-step subtitles use ReazonSpeech** (`presets.SUBTITLE_PRESET`). Over episodes 01–02 it had a slightly higher chrF
  (41.54 vs 41.23), far more starts within 0.5 s (75% vs 48%), better on-screen precision (89% vs 75%) and
  6× faster recognition. Of 10 reviewed disagreements, 7 favoured ReazonSpeech. The editor keeps Whisper "accurate"
  because its per-word confidence drives the review flags.
- **0.2 s display lead-in** at export: ReazonSpeech starts are typically late, and the lead-in raised starts
  within 0.5 s from 72% to 80% on ep01 and from 77% to 78% on ep02. Whisper is unaffected.
- **Cross-segment sentence units:** kept but neutral (chrF 42.77 vs 42.73 on ep01, 40.00 vs 40.35 on ep02).
  They fix the split "Our game is / It's started." case.
- **Crosscheck fusion stays experimental:** an offline R+W/W+R fusion made few, mostly noisy replacements,
  and Whisper is confidently wrong exactly where ReazonSpeech wins.
- Context of 6 vs 20 lines differs by ~0.1 chrF. 20 is the default.

### Idle shutdown (user request)
- `TranslationSession` unloads a managed model after `idle_hours` (default 3) without a translation, using a watchdog
  thread that never unloads mid-job and reloads on the next request.
- GUI `IdleWatcher` (`gui/idle.py`) closes the app after the same time with no input, job or playback.
  It dismisses a forgotten dialog first and leaves a note for the next start.
- Fix: llama-server is now spawned from one long-lived thread (`server._spawn`), so PR_SET_PDEATHSIG no
  longer kills it when a GUI job thread ends. Verified on hardware: the server outlives the job thread, unloads
  after the idle limit (VRAM back by ~5 GiB) and still dies on SIGKILL of the parent.

### Second translator evaluated (user approved the download)
Ministral-3-14B-Instruct-2512 Q5_K_M (Apache-2.0, 9.6 GB, sha256 verified) is registered as `ministral-3-14b`
but is not the default. It scored clearly below PLaMo-8B on ep01–02 and was 6× slower (BENCHMARKS.md). The
json-batch path that general instruct models use was improved along the way:
- earlier lines are sent with their English;
- the prompt describes the speech-recognition subtitle task;
- output is constrained to JSON;
- temperature is 0;
- markdown emphasis is stripped.

### Exact next task
1. Series glossary and translation memory (names first; the ASS Name field gives speaker names), used as
   PLaMo history examples.
2. ASS import with dialogue/sign separation.
3. Stronger translation via a second local instruct model, but only after the user confirms the download
   (source, license, size, memory).

---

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
