# Recognition

Owns: `asr/` (engine/model discovery, `runner.py`, `presets.py`, heuristic `flags.py`),
`services/transcribe.py`, `services/pipeline.py` (one-step subtitles, series hotwords), `services/escalate.py`
("Try harder"), `services/second_listen.py`, `services/crosscheck.py` (experimental), `services/diarize.py`,
`services/variants.py` + `services/speech_models.py` (audio variants and their packs), `services/resegment.py`,
`segmentation.py`. Audio extraction is in `media/`, worker scripts in `workers/` (each has its own note).

## How it fits
- Engines are the user's existing venvs from config `workers` (`~/.venvs/whisper`, `~/.venvs/reazonspeech`);
  nothing here downloads. `runner.run_worker` starts a worker with the request on stdin, JSON events back.
- Presets: one-step subtitles use ReazonSpeech (`presets.SUBTITLE_PRESET`: better starts, 6× faster); the
  editor's "accurate" is Whisper large-v3 (its word confidence drives the review flags). Lyrics preset:
  vocals first (`audio_variant: vocals`). `reazon` separates voices first too when the Spleeter pack is
  installed (`prefer_vocals`, VAD 0.3 on vocals; never RoFormer); `audio_variant="plain"` turns it off.
- A run stores its settings and the exact audio it heard (`runs.audio_json`, a cache path); raw segments are
  immutable, editable lines are derived (`project/` note).

## Rules and lessons
- All recognition is CPU-only (no AMD backend for CTranslate2 or sherpa-onnx).
- ReazonSpeech starts run late: export adds a 0.2 s display lead-in. Whisper stamps a segment's first word
  up to seconds early (handled in `services/lyric_align.heard_sounds`).
- Re-recognising must not swap the user's lines for a run that heard far fewer: `_store_results` holds such
  runs back (`HOLD_MIN_LINES`, `HOLD_RATIO`, `allow_fewer`); the GUI asks.
- Flags are heuristics: mark them `heuristic: true`, never present them as accuracy.
- Silero VAD over background music misses whole exchanges (39% of dialogue time on one anime episode);
  judge recognition changes by what a viewer sees: on-screen chrF and "blank" share against English subtitle
  tracks (never a dub), on several episodes plus held-out ones (`scratch/tq/`, BENCHMARKS.md).
- Hotwords (series names) bias ReazonSpeech via modified beam search; measured in BENCHMARKS.md.

## Tests
`test_extract`, `test_flags`, `test_variants`, `test_hotwords`, `test_escalate`, `test_second_listen`,
`test_crosscheck`, `test_diarize`, `test_timebase`. Real models (slow, opt-in):
`KOTOWANKO_REALMODEL=1 .venv/bin/python -m pytest tests/test_realmodel.py`; `kotowanko doctor`.
