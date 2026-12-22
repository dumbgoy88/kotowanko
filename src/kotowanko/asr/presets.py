"""Recognition presets.

Only presets whose stages are implemented are exposed (``available``).  The
others are listed so the UI/CLI can explain what is still missing instead of
pretending to run them.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Preset:
    id: str
    label: str
    description: str
    engine: str
    model: str
    settings: dict = field(default_factory=dict)
    available: bool = True
    missing: str = ""


_FW_COMMON = {
    "language": "ja",
    "compute_type": "int8",
    "device": "cpu",
    "condition_on_previous_text": False,  # avoids runaway loops
    "word_timestamps": True,
    "vad": True,
    "vad_parameters": {"threshold": 0.4, "min_silence_duration_ms": 500, "speech_pad_ms": 200,
                       "max_speech_duration_s": 28},
}

PRESETS: dict[str, Preset] = {
    "zoomies": Preset(
        "zoomies", "Zoomies", "Lightweight single pass with basic timing",
        "faster-whisper", "fw:small",
        {**_FW_COMMON, "beam_size": 1, "best_of": 1, "temperature": [0.0], "word_timestamps": False}),
    "balanced": Preset(
        "balanced", "Balanced", "Voice detection, recognition and word timestamps",
        "faster-whisper", "fw:large-v3",
        {**_FW_COMMON, "beam_size": 5}),
    "accurate": Preset(
        "accurate", "Accurate", "Strong Japanese model, word timing, loop/silence guards and review flags",
        "faster-whisper", "fw:large-v3",
        {**_FW_COMMON, "beam_size": 5, "best_of": 5, "hallucination_silence_threshold": 2.0,
         "no_repeat_ngram_size": 0, "flag_review": True}),
    "reazon": Preset(
        "reazon", "ReazonSpeech", "Japanese-only transducer with Silero VAD regions: fast on CPU, best measured "
        "text and timing on our test episodes (no per-word confidence flags)",
        "reazonspeech-k2", "reazon:k2-v2",
        {"language": "ja", "decoding_method": "modified_beam_search", "max_active_paths": 8,
         "vad_parameters": {"threshold": 0.4, "min_silence_duration_ms": 400, "speech_pad_ms": 200,
                            "max_speech_duration_s": 20},
         # with the separation pack: voices are separated from the music first, and the voice detector,
         # no longer fooled by music, may be more sensitive. On anime the plain voice detector missed up to
         # 39% of the dialogue time (an anime romcom episode); BENCHMARKS.md "Anime: music before voice detection".
         "prefer_vocals": True,
         "vocals_vad_parameters": {"threshold": 0.3, "min_silence_duration_ms": 400, "speech_pad_ms": 200,
                                   "max_speech_duration_s": 20}}),
    "forensic": Preset("forensic", "Forensic", "Independent models, variants and evidence comparison",
                       "", "", available=False, missing="candidate reconciliation (milestone 5)"),
    "lyrics": Preset(
        "lyrics", "Lyrics", "Songs: vocals separated first (Spleeter), singing-tuned voice detection; then "
        "`kotowanko lyrics` marks uncertain lines, repeats and phonetic guesses",
        "reazonspeech-k2", "reazon:k2-v2",
        {"language": "ja", "decoding_method": "modified_beam_search", "max_active_paths": 8,
         "audio_variant": "vocals", "lyrics": True,
         "vad_parameters": {"threshold": 0.3, "min_silence_duration_ms": 300, "speech_pad_ms": 250,
                            "max_speech_duration_s": 15}}),
    "archival": Preset("archival", "Archival", "Maximum analysis retaining all evidence",
                       "", "", available=False, missing="multi-pass evidence store (milestone 5)"),
    "study": Preset("study", "Study", "Readings, vocabulary, grammar and optional translation",
                    "", "", available=False, missing="readings/dictionary (milestones 2 and 4)"),
}

# ReazonSpeech, vocals first, for the editor too: on an anime episode Whisper on the full mix ("accurate") missed
# 146 of 399 caption lines against 68; on a drama it measured chrF 41.5 vs 41.2 after translation and ~75% vs
# ~48% of starts within 0.5 s, 6x faster (BENCHMARKS.md). Second listen and the consensus recheck then flag the
# doubtful lines in place of Whisper's per-word confidence; "accurate" stays a choice.
DEFAULT_PRESET = "reazon"
SUBTITLE_PRESET = "reazon"


def get(preset_id: str) -> Preset:
    try:
        p = PRESETS[preset_id.lower()]
    except KeyError:
        raise KeyError(f"unknown preset {preset_id!r}; choose from {', '.join(PRESETS)}") from None
    return p
