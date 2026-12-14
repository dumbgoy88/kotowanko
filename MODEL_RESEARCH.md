# Model research

Three kinds of claim appear here, and they are kept separate: **local measurement**
(measured on this machine), **published** (from an upstream card or paper, with a citation)
and **unverified candidate** (not yet checked against the current upstream).

## Installed and locally verified (2026-12-13)

| Model | Engine / backend | Size on disk | License | Status |
|---|---|---|---|---|
| Whisper large-v3 (Systran CT2 conversion) | faster-whisper 1.2.1, CTranslate2 4.8.1, CPU int8_float32 | 2.88 GiB | MIT | local measurement: RTF 0.135, 3.05 GiB RSS (BENCHMARKS.md) |
| Whisper small (Systran CT2) | same | 0.45 GiB | MIT | RTF 0.024. Noticeably weaker Japanese (`ああああああ` loop, `コンセーキ`) |
| ReazonSpeech k2 v2 | sherpa-onnx 2.0.4, CPU, float32 ONNX | 0.57 GiB | Apache-2.0 | RTF 0.031, 0.96 GiB RSS. Got 現金 right where large-v3 wrote 元金 |
| Silero VAD v6 (bundled in faster-whisper) | onnxruntime CPU | <3 MB | MIT | used for ReazonSpeech segmentation |
| PLaMo-3 translate 8B Q4_K_M GGUF (`<models dir>/…`) | existing llama.cpp Vulkan build `<local llama.cpp build>/llama-server` | 4.92 GiB | PLaMo Community License (**check terms before defaulting**) | **default translator**. Runs through the Koharu llama.cpp fork (upstream build 10931 rejects the `plamo3` tokenizer); 24 anime lines in 4.2 s plus 2.6 s load on Vulkan0, +5.2 GiB VRAM |
| [JMdict English](http://ftp.edrdg.org/pub/Nihongo/JMdict_e.gz), [KANJIDIC2](http://ftp.edrdg.org/pub/Nihongo/kanjidic2.xml.gz), [JMnedict](http://ftp.edrdg.org/pub/Nihongo/JMnedict.xml.gz) | SQLite | 243,818,496 bytes | EDRDG, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | Local measurement, compressed downloads of 10,642,947 / 1,488,571 / 12,449,019 bytes respectively |

### Morphology for readings and romaji (chosen 2026-12-13)
| Option | Size | License | Verdict |
|---|---|---|---|
| **fugashi 1.5.2 + UniDic 3.1.0** (chosen) | 502 MiB download / 775 MiB | MIT+BSD / UniDic BSD | `pron` marks real long vowels and spoken particles, so macrons are accurate (思う→omou, 学校→gakkō). Has a cp314 wheel. |
| fugashi + unidic-lite 1.0.8 | 45 MiB | MIT | same API, older and smaller dictionary (UniDic 2.1.2) |
| SudachiPy 0.7 + SudachiDict-core | 75 MiB | Apache-2.0 | no standard cp314 wheel (would be a Rust build); reading forms lack long-vowel marks |
| pykakasi 2.3 | 2 MiB | **GPL-3.0** | rejected: license and lower accuracy |

Known UniDic short-unit quirk: ～曜日 splits as 曜|日 (ヒ). A fix-up merges it into ～ようび.
Anything else can be corrected with per-word reading overrides.

### GPU findings
- CTranslate2 from PyPI has no ROCm/HIP backend, so on this AMD machine faster-whisper is **CPU only**.
  `doctor` reports this explicitly.
- The RX 9070 XT (gfx1201) works with RADV Vulkan, and with ROCm PyTorch 2.14.1+rocm7.2 inside
  the ComfyUI venv (`<a local GPU check>`: 65 TFLOPS fp16 matmul). That venv belongs to
  ComfyUI and Kotowanko does not modify it.
- An unbuilt whisper.cpp checkout exists at `~/whisper-rx9070xt`. Building it needs cmake
  (not installed) and `vulkan-headers`, and running it needs ggml weights (a download, so ask first).
  It is the most likely route to GPU Whisper.
- Next GPU experiments, each needing user approval for its download:
  1. whisper.cpp with Vulkan, using ggml large-v3-turbo or a Kotoba-Whisper ggml.
  2. A dedicated ROCm PyTorch venv for Kotoba-Whisper and transformers (multi-GB wheels).
| Ministral-3-14B-Instruct-2512 Q5_K_M GGUF (official `mistralai/…-GGUF`, sha256 verified) | same Koharu llama.cpp build (has `mistral3`), json-batch | 8.96 GiB | Apache-2.0 | **evaluated, not default.** Ranked highest of its size on JP-TL-Bench JA→EN (9.88). On our episodes it was clearly behind PLaMo-8B: chrF 37.1/36.5 vs 42.95/40.09 (literal style 39.1 on ep01), PLaMo won 36 of 42 ep01 windows, and it was ~6× slower (≈6 min per episode, 25% of batches retried). It paraphrases freely and garbles names (平学 → "Hiragaku"). Loads in 8 s, +8.7 GiB VRAM, ~50 tok/s |

## Unverified candidates to evaluate
- **ASR**: Whisper large-v3-turbo; Kotoba-Whisper v2.x (Japanese distillation of large-v3);
  ReazonSpeech NeMo/ESPnet variants; Qwen-family audio/ASR models with Japanese support;
  NVIDIA Parakeet/Canary-class models with Japanese.
- **Alignment**: Japanese wav2vec2 CTC (for WhisperX-style alignment); MFA Japanese.
- **Diarization**: pyannote 3.x (the gated HF model needs license acceptance); NeMo MSDD.
- **Translation**: PLaMo-3-translate-31B (`pfnet/plamo-3-translate-31b-GGUF`. Q4_K_M is 19.53 GB and
  needs partial CPU offload on 16 GB. Q2_K is 12.61 GB and fits. PFN reports PFTB 0.624 vs 0.610 for the 8B);
  TranslateGemma-12B; Qwen3-30B-A3B-Instruct-2507 (JP-TL-Bench 9.77, MoE); quantization sweeps measured
  against accuracy. Lesson from Ministral: leaderboard rank on clean text did not transfer to noisy
  speech-recognition dialogue, so always measure on our episodes.
- **Morphology**: SudachiPy and SudachiDict (Apache-2.0), fugashi and UniDic, pykakasi.

## Benchmark protocol (planned)
Use held-out references per genre: conversation, anime, TV, noisy archival speech and singing.
Report raw and normalized CER, kana error rate, proper-name accuracy, omissions, insertions,
silence hallucinations, timing error, RTF and peak RAM/VRAM, always compared with a
single-model baseline. Normalization rules will be published alongside results. None
exist yet because there is no human reference transcript so far.
