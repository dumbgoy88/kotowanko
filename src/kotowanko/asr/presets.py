"""Recognition presets.

Only presets whose stages are implemented are exposed (``available``).  The
others are listed so the UI/CLI can explain what is still missing instead of
pretending to run them.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace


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
    "haas": Preset(
        "haas", "Haas", "The most accurate on our anime test episodes, with punctuation (optional data pack haas-ja)",
        "haas", "haas:ja-v1.5",
        # the voices, separated from the music, show where someone speaks; Haas itself hears the full audio better
        # (14.0% of the sounds wrong against 15.4% on the voices)
        # silence_cost: Haas leaves out three times as many sounds as it mishears; 1.0 on the first pass finds more of
        # them and invents none, on the others or higher it writes words over noises
        {"language": "ja", "hear": "mix", "prefer_vocals": True, "passes": [25, 15, 8],
         "silence_cost": [1.0, 0.0, 0.0]}),
    "forensic": Preset("forensic", "Forensic", "Independent models, variants and evidence comparison",
                       "", "", available=False, missing="candidate reconciliation (milestone 5)"),
    "lyrics": Preset(
        "lyrics", "Lyrics", "Japanese songs: vocals separated first, two recognisers hear the words and lines they "
        "disagree on are marked, the karaoke aligner times every syllable (with its pack)",
        "reazonspeech-k2", "reazon:k2-v2",
        {"language": "ja", "decoding_method": "modified_beam_search", "max_active_paths": 8,
         "audio_variant": "vocals", "lyrics": True,
         "vad_parameters": {"threshold": 0.3, "min_silence_duration_ms": 300, "speech_pad_ms": 250,
                            "max_speech_duration_s": 15}}),
    "lyrics-en": Preset(
        "lyrics-en", "Lyrics (English)", "English songs: vocals separated first, Whisper hears the words, the karaoke "
        "aligner times every syllable (with its pack)",
        "faster-whisper", "fw:large-v3",
        {**_FW_COMMON, "language": "en", "beam_size": 5, "best_of": 5, "audio_variant": "vocals", "lyrics": True,
         "separator": "roformer",  # 94% of the words within 0.3 s, against 88% with Spleeter's vocals
         # sung words score lower than spoken ones, so the retries at higher temperatures matter (a published test on
         # lyrics: 24% of the words wrong with them, 32% without)
         "temperature": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
         # the voice detector is made for speech and hid whole verses. Where the separated voice is loud finds the
         # singing: 30 → 23% of the words wrong on 20 songs
         "loud_regions": {"below": 30, "gap": 3.0}, "vad_clip": False,
         "segmentation": {"language": "en", "max_chars": 44, "max_dur": 8.0}}),
    "archival": Preset("archival", "Archival", "Maximum analysis retaining all evidence",
                       "", "", available=False, missing="multi-pass evidence store (milestone 5)"),
    "study": Preset("study", "Study", "Readings, vocabulary, grammar and optional translation",
                    "", "", available=False, missing="readings/dictionary (milestones 2 and 4)"),
}


# Lyrics where the better separation (RoFormer) and Whisper large-v3 are installed: heard like an English song, with
# Haas or ReazonSpeech as the second opinion (services/lyrics.py). On 20 anime songs
# with hand-made lyrics 15% of the sounds were wrong, against 49% for Spleeter's vocals with ReazonSpeech and Whisper
# behind a voice detector. Haas first misses whole verses of some songs (37% of one)
LYRICS_WHISPER = replace(PRESETS["lyrics"], engine="faster-whisper", model="fw:large-v3", settings={
    **{k: v for k, v in PRESETS["lyrics-en"].settings.items() if k != "segmentation"}, "language": "ja"})


def is_song(preset_id: str | None) -> bool:
    """The presets that hear singing; the others are for speech."""
    return preset_id in ("lyrics", "lyrics-en")


def default_preset() -> str:
    """Haas when its pack is installed: on eight anime episodes against Japanese captions it misheard 13.7% of the
    sounds and missed 320 lines, against 18.4% and 375 for ReazonSpeech with second listen and the three-recogniser
    recheck, in 1-2 minutes an episode; the English scored higher on every episode (BENCHMARKS.md). Without the pack
    ReazonSpeech, vocals first: far better on anime than Whisper on the full mix, and faster."""
    from ..services import speech_models
    return "haas" if speech_models.installed("haas-ja") else "reazon"


def get(preset_id: str) -> Preset:
    try:
        p = PRESETS[preset_id.lower()]
    except KeyError:
        raise KeyError(f"unknown preset {preset_id!r}; choose from {', '.join(PRESETS)}") from None
    if p.id == "lyrics":
        from ..services import variants
        from . import engines
        if variants.separator("roformer") == "roformer" and any(
                m.id == LYRICS_WHISPER.model for m in engines.discover_models()):
            return LYRICS_WHISPER
    return p
