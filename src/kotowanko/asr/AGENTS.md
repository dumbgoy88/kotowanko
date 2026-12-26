# Recognition

Owns: `asr/` (engine/model discovery, `runner.py`, `presets.py`, heuristic `flags.py`),
`services/transcribe.py`, `services/pipeline.py` (one-step subtitles, series hotwords), `services/escalate.py`
("Try harder"), `services/second_listen.py`, `services/crosscheck.py` (experimental), `services/diarize.py`,
`services/variants.py` + `services/speech_models.py` (audio variants and their packs), `services/resegment.py`,
`segmentation.py`. Audio extraction is in `media/`, worker scripts in `workers/` (each has its own note).

## How it fits
- Engines are the user's existing venvs from config `workers` (`~/.venvs/whisper`, `~/.venvs/reazonspeech`);
  nothing here downloads. `runner.run_worker` starts a worker with the request on stdin, JSON events back.
- Presets: the editor and one-step subtitles both use `presets.default_preset()`: **Haas** when the `haas-ja` pack is
  installed, else ReazonSpeech. The user chose accuracy over everything.
- **Haas** (`workers/haas_worker.py`, runs in the Whisper environment; the pack brings Haas's own runtime): hears the
  whole full-mix audio, no voice detector (every detector hid speech from it), in three passes (pieces of at most 25,
  15 and 8 s); later passes only fill gaps (`GAP_OVERLAP`, flag `second_pass`). The separated voices are used only to
  time lines. No second listen after it (12.1 → 14.5% kana CER on the one episode tried). No recheck of single
  lines either: any vote with other hearings of a line on its own made it worse (13.7 → 14.4-17.2%). No padding around pieces (+3.7 points of
  kana CER on one episode). Its decoder writes words 0.4 s late (`LATENCY`).
- **Haas leaves out, it does not mishear** (dropped : wrong = 3 : 1). `silence_cost` in the preset takes 1.0 from the score
  of "nothing said here", on the first pass only: 13.4 → 12.9% of the sounds wrong, 315 → 292 captions missed, English on-screen
  +0.8 on held-out episodes. 2 and more invents words; so does any of it on the later passes.
- **Further trained weights** (`haas_weights` in the settings, `models haas-weights`): ours cut the sounds wrong from 12.9 to
  12.1% and missed captions from 292 to 233. More hours changed nothing (32 = 100); the scripts are in `scratch/hft/` (not in
  Git). The pack's code always runs them. Never commit weights.
- **Names in Haas** (`services/heard_names.py`): each piece is decoded without hints and with very strong ones
  (`STRENGTH`); only the names are taken from the second, only where the first has something that sounds like them, and
  a misheard word confirmed twice before さん/君 is that person all through the episode. Haas's own guard and gentle hints
  missed a lead 34 times out of 35; strong hints alone wreck the words around a name (kana CER 13.9 → 17.9%).
- After **ReazonSpeech**: second listen, then the consensus recheck (`consensus.pending`) when anime-whisper is
  installed. "accurate" (Whisper large-v3) stays a choice. Songs (`lyrics`,
  `lyrics-en`): vocals first, Whisper on RoFormer's (`services/AGENTS.md`); `presets.get("lyrics")` picks what is installed;
  ask `presets.is_song()`, never compare with "lyrics". `reazon` separates voices first too when the Spleeter pack is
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
  tracks (never a dub), on several episodes plus held-out ones (`scratch/tq/`, BENCHMARKS.md). Japanese
  caption tracks of streaming releases are the recognition reference (kana CER, missed cues:
  `scratch/audit/jaref/bench.py`, not in Git): the gate for any recognition change.
- Most still-missed lines are never detected by any voice detector (shouts, exclamations under music):
  second listen's sweep hears undetected audio on the vocals *and* the mix and needs both to agree; one
  hearing alone "heard" words in 25% of music/effects clips. Don't lower Silero thresholds further.
- 5.1 sources: the centre channel (`channel_mode="auto"`) beats the downmix on every measured title.
  Second listen and diarization use the channel the run used (`runs.audio_json`).
- TEN VAD (pack `ten-vad`, sherpa-onnx's copy with metadata; the upstream onnx is refused) finds second listen's
  gaps on vocals when installed (`second_listen.gap_detector`): 458 → 423 missed cues. Not for the first pass:
  fewer misses there but kana CER +3 to +7 points (long regions). `run_vad` takes `detector: "ten"`.
- Spleeter separates in 2-minute pieces (`sherpa_tools_worker.separate_in_chunks`): the whole of a film at
  once took ~18 GB and was OOM-killed.
- Hotwords (series names) bias ReazonSpeech via modified beam search; measured in BENCHMARKS.md. Biasing
  deleted a real sentence away from any name, so the worker also decodes each piece without hotwords and
  keeps the biased text only where every change sits on a hotword (`reazon_worker.names_only`): cast
  hotwords on three episodes kept one lead's name 5 → 30 correct (31 unguarded) and the deleted sentence came back.

## Tests
`test_extract`, `test_flags`, `test_variants`, `test_hotwords`, `test_escalate`, `test_second_listen`,
`test_crosscheck`, `test_diarize`, `test_timebase`. Real models (slow, opt-in):
`KOTOWANKO_REALMODEL=1 .venv/bin/python -m pytest tests/test_realmodel.py`; `kotowanko doctor`.
