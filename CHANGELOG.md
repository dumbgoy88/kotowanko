# Changelog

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
