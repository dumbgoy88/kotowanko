# Workers

Standalone scripts run by `asr/runner.run_worker` in *other* Python environments:
`fw_worker.py` (faster-whisper venv), `reazon_worker.py` and `sherpa_tools_worker.py` (ReazonSpeech /
sherpa-onnx venv: diarize, denoise, Spleeter), `karaoke_align_worker.py`
(`$XDG_DATA_HOME/kotowanko/runtime/karaoke-timing`: CPU torch + transformers + onnxruntime-webgpu), `roformer_worker.py`
(the same environment, where it runs on the graphics card; without it the faster-whisper venv, on the CPU).

## Rules
- Import only the stdlib, numpy, `_proto` and the package the worker wraps — never `kotowanko`. Import heavy
  packages inside `main()` so pure helpers (STFT, CTC alignment) stay testable from the main venv.
- Protocol (`_proto.py`): request JSON on stdin; events (`progress`, `segment`, `done`, `error`) as JSON lines
  on the duplicated stdout; library prints go to stderr. End with `emit("done", ..., usage=usage())`.
- The runner sets `HF_HUB_OFFLINE=1`, drops `PYTHONPATH`, runs in its own session at nice 5+ with bounded
  thread variables; cancel kills the process group. Workers never download.
- To stop a stray worker, use its PID; `pkill -f`/`pgrep -f` patterns match the agent's own shell.

## Tests
Load a worker module by path and test its pure helpers (see `test_lyric_align.test_roformer_stft_round_trip`,
`test_karaoke_timing.test_ctc_align_finds_each_letter`); fake `run_worker` for service-level tests.
