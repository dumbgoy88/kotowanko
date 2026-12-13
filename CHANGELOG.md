# Changelog

## Unreleased (milestone 2, part 1)
- Local translation through a managed loopback llama-server (PLaMo-3-translate default) or any local
  OpenAI-compatible endpoint. ID-keyed JSON batches with validation and smaller-batch retries for instruct
  models. Formatting-tag protection. Approved, manual and locked translations are never overwritten,
  and stale tracking is kept.
- Japanese encoding detection (UTF-8/BOM, UTF-16, CP932, EUC-JP, ISO-2022-JP) with manual override and preview.
- SRT/TXT/pasted-text import into projects without media. Paragraph breaks are preserved.
- CLI: `translate`, `models import-runtime`, `models add-translator`, `models translators`.
- GUI: English column and editor, translate/retranslate/approve/unload controls, T shortcut,
  export language choice, Translate Text page.
- Readings and romaji from UniDic 3.1 (fugashi). Modified/traditional Hepburn, Kunrei, Nihon-shiki;
  macron, circumflex, expanded or ASCII long vowels. Per-word reading overrides. Project romaji with
  locks and stale tracking. Romaji/hiragana/katakana exports, `kotowanko romanize`,
  `models get-unidic`, and a live romaji line in the editor.

## 0.1.0 — 2026-12-13 (milestone 1)
- Exact integer timebase model; rounding only at export.
- FFprobe probing and audio extraction with exact presentation-timeline mapping, including
  nonzero stream offsets in MPEG-TS (fixed with `-copyts`) and an extraction cache.
- SQLite project format (`.koto`): immutable raw recognition, stable segment IDs,
  undo/redo stored in the database, split/merge with parent IDs, stale-marking, relinking moved media.
- Recognition workers that reuse the existing faster-whisper and ReazonSpeech venvs.
  Presets: Zoomies, Balanced, Accurate and ReazonSpeech. Heuristic review flags.
- SRT/TXT export with automatic read-back verification. SRT bodies that contain timing
  arrows are neutralized.
- CLI: doctor (real inference), models list, presets, probe, transcribe, export, segments, edit.
- GUI: Home, Transcribe/Edit workspace with libmpv playback (Wayland), Models, Settings;
  light, dark and retro themes; わんこ the puppy (respects reduced motion).
