# Benchmarks

Everything below is a **local measurement** on this machine: a Ryzen 9 7950X3D with 32 GB RAM,
with all recognition engines running on the CPU. No CER is reported because no human reference
transcript exists yet, and agreement between models is not treated as accuracy.

## Recognition presets, 2026-12-13

Input: Trillion Game episode 1 (AAC stereo, 44.1 kHz), range 03:00–05:00 (120 s). Each preset
ran once with a fresh project, sequentially, at 16 threads. The runs were done by the Codex test agent and
reviewed by Claude. Raw data is in `scratch/bench/results.json`, which is not in Git.

| Preset | Model | Wall s | ASR s | RTF | Peak RSS MiB | Segments | Flagged (heuristic) |
|---|---|---:|---:|---:|---:|---:|---:|
| zoomies | Whisper small int8 | 4.28 | 3.73 | 0.024 | 764 | 33 | 5 |
| balanced | Whisper large-v3 int8 | 21.28 | 20.91 | 0.136 | 3050 | 24 | 3 |
| accurate | Whisper large-v3 int8 | 20.33 | 19.88 | 0.135 | 3051 | 24 | 3 |
| reazon | ReazonSpeech k2 v2 fp32 | 5.82 | 4.83 | 0.031 | 959 | 26 | 0 |

RTF is decode time divided by audio duration. Reazon's ASR time excludes its separate Silero VAD pass.
At this stage balanced and accurate differ only in hallucination-silence handling, so on this range their output matched.

### Timing against an independent reference
Each segment start is compared with the nearest English fansub cue start in the same range
(34 cues). Fansub timing is approximate and includes deliberate lead-in.

| Preset | Starts within 1 s of a cue | Median offset ms | IQR ms |
|---|---:|---:|---:|
| zoomies | 66.7 % | +130 | 1030 |
| balanced / accurate | 83.3 % | +120 | 730 |
| reazon | 76.9 % | +158 | 245 |

### Extraction sync
- Synthetic MKV/MP4/TS clips with a +0.5 s audio offset, at range starts 0, 1 and 2.7 s: every
  beep landed within 0.1 ms (detector resolution) of its expected time (`tests/test_extract.py`).
- On the real episode, the cached extraction at 03:00 was cross-correlated against an independent
  full decode from 0 with no seek. The best lag was 3 samples (0.19 ms) and correlation 0.969;
  the residual comes from the soxr resampler phase.

### Qualitative notes, first lines
- `元金で` (large-v3) vs `現金で` (ReazonSpeech): ReazonSpeech is right, and this is a motivating
  case for candidate comparison (milestone 5). The heuristic `weak_words` flag marked `元`.
- Whisper small produced a loop (`ああああああ`) and a misreading (`コンセーキ`).
- large-v3 merges several utterances into lines of about 10 s, so subtitle segmentation is still
  needed (milestones 3 and 6).

## Doctor inference, synthetic 3 s tone
| Model | Load s | RTF | Peak RSS MiB | Output (a hallucination, as expected on a non-speech tone) |
|---|---:|---:|---:|---|
| large-v3 | 3.25 | 0.82* | 3039 | ご視聴ありがとうございました (flagged `suspect_phrase`) |
| small | 0.51 | 0.22* | 567 | んんんん… (flagged `loop`) |
| reazon k2 | 1.00 | 0.03 | 887 | はい |

*Short inputs are dominated by fixed overhead, so this RTF is not representative.

## Translation, 2026-12-13

PLaMo-3-translate-8B Q4_K_M runs on llama.cpp (Koharu fork build `8c2c4c3`, Vulkan, RX 9070 XT, all layers offloaded).
Input: the 24 Japanese lines from the recognition run above, after one manual correction (元金→現金).

| Load s | Translate s (24 lines) | VRAM delta | Gen speed |
|---:|---:|---:|---:|
| 2.56 | 4.2 | +5191 MiB | ~94 tok/s (server log) |

Qualitative check against the English fansub track (a human translation, not ground truth): meaning
matched on most lines, for example 「なんだてめえ」→ "Who the hell are you?", identical to the fansub. The visible
errors trace back to recognition errors, not to translation: 落としたまま (should be お年玉) →
"kept everything I've dropped", and 視覚だった (should be 死角) → "It was visual". No formal
translation score has been computed yet.
