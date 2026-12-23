"""Second listen: catch speech the first pass missed and English the Japanese recogniser can't write.

Audio-only; no subtitle track is used. Two kinds of target:

- **gaps**: parts of the speech a more sensitive voice detector hears that no line covers (short shouts over
  engine noise slipped past the normal detector on the Kaze wo Nuke! OVA). When recognition heard separated
  vocals (anime), so does this pass, with a still more sensitive detector: on the full mix the detector
  hears little under the music, and whole sentences went missing;
- **thin lines**: lines with far too little text for how long someone speaks (a 5.6 s English
  sentence came out of ReazonSpeech as 「ワン」).

Gaps are heard again by ReazonSpeech; Whisper large-v3 (per-segment language detection) hears the thin
lines and the gaps ReazonSpeech heard no real words in. Evidence rules (heuristic, measured on that OVA):

- Whisper output is ignored when it is one of its stock hallucinations ("Thanks for watching",
  「ご視聴ありがとうございました」…), in a language other than Japanese/English, or unsure
  (no-speech probability ≥ 0.6, average log-probability < -1.0);
- a gap becomes a line when ReazonSpeech heard a real word (not just うん/うわ), or Whisper confidently
  heard English while ReazonSpeech heard almost nothing; not when it only re-hears a line within 2 s;
- a thin line is replaced when Whisper confidently heard clearly more; the old text stays as an
  alternative.

Every recovered or replaced line is flagged ``second_listen`` for review. Lines you edited,
approved or locked are never touched. English lines are marked ``lang: en`` and pass through
translation unchanged.
"""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Callable

from ..asr import engines
from ..asr.runner import run_worker
from ..project.store import Project, Segment, _mark_derived_stale, new_id
from .diarize import source_audio
from .lyrics import _reading

ProgressFn = Callable[[float, str], None]

SENSITIVE_VAD = {"threshold": 0.25, "min_silence_duration_ms": 200, "speech_pad_ms": 150,
                 "min_speech_duration_ms": 200, "max_speech_duration_s": 20}
# On separated vocals (anime: recognition heard the vocals) the detector must be far more sensitive: at 0.25 it
# still missed whole sentences in high-pitched cartoon voices that ReazonSpeech heard perfectly well.
VOCALS_VAD = dict(SENSITIVE_VAD, threshold=0.15)
# TEN VAD (optional pack, its own license) in its place when installed: on eight caption-referenced anime episodes
# it found more of the missed speech with no more false lines (BENCHMARKS.md "TEN VAD").
TEN_VOCALS_VAD = dict(SENSITIVE_VAD, detector="ten", threshold=0.5)


def gap_detector(vocals: bool) -> dict:
    """Voice detector settings for finding gaps: TEN on separated vocals when its pack is installed."""
    if not vocals:
        return SENSITIVE_VAD
    from . import speech_models
    return TEN_VOCALS_VAD if speech_models.installed("ten-vad") else VOCALS_VAD
MIN_GAP = 0.5  # seconds of detected speech no line covers
WHISPER_GAP = 1.0  # shorter gaps ReazonSpeech heard nothing real in are not a spoken English sentence
DUPLICATE = 0.6  # share of a heard gap already in a neighbouring line (that line's timing was just short)
HALLUCINATIONS = ("thanks for watching", "thank you for watching", "we'll be right back", "subscribe",
                  "ご視聴ありがとうございました", "ご清聴ありがとうございました", "チャンネル登録", "字幕",
                  "subtitles by", "thank you.", "bye.", "おやすみなさい")
FILLERS = {"うん", "うわ", "はい", "あ", "あっ", "え", "ええ", "おお", "おっ", "ん", "わ", "ああ", "うー", "ふう",
           "ピッ", "ピピッ"}  # ReazonSpeech's word for a beep or a click: 24 times "Beep!" over 8 episodes
# The sweep: audio no voice detector found, heard by ReazonSpeech on the vocals and on the full mix. Silero
# missed 16% of the lines with words on eight anime episodes against Japanese captions, mostly shouts and
# exclamations; a line is added only when both hearings agree (rule "2Strict": 56 of 89 whole missed lines
# back on fansub-referenced episodes, none away from dialogue; on the caption benchmark missed lines
# 580 → 440 with no insertion away from dialogue). Only when recognition heard the vocals.
SWEEP_MARGIN = 0.3  # seconds kept clear around every line
SWEEP_MIN, SWEEP_MAX, SWEEP_OVERLAP = 2.0, 8.0, 0.5  # window lengths; long stretches cut at their quietest
SWEEP_AGREE = 0.6  # kana similarity of the two hearings
SWEEP_KANA = 5  # distinct kana each hearing must have (fewer was music and sound effects)
SWEEP_FLOOR_PERCENTILE = 20  # a window needs two 0.1 s frames as loud as the quietest fifth of the lines
MAX_NO_SPEECH = 0.6
MIN_LOGPROB = -1.0
_FOREIGN = re.compile(r"[가-힯Ѐ-ӿ฀-๿؀-ۿ]")  # Hangul, Cyrillic, Thai, Arabic
_KANA_KANJI = re.compile(r"[ぁ-んァ-ヺ一-龯々]")
_LATIN = re.compile(r"[A-Za-z]{2}")


def _add_words(ev: dict, origin: float, out: list) -> None:
    """Split a Whisper segment into its words (with the segment's confidence), so neighbouring targets
    each get exactly their own words even when Whisper ran two lines together."""
    words = [w for w in ev.get("words") or [] if w.get("start") is not None and (w.get("text") or "").strip()]
    lp, ns = ev.get("avg_logprob"), ev.get("no_speech_prob")
    if not words:
        out.append((origin + ev["start"], origin + ev["end"], _clean(ev["text"]), lp, ns))
        return
    for w in words:
        end = w.get("end") if w.get("end") is not None else w["start"] + 0.2
        out.append((origin + w["start"], origin + end, w["text"], lp, ns))


@dataclass
class SecondListenResult:
    project: Path
    gaps: int
    thin_lines: int
    added: int
    replaced: int
    english: int
    skipped_noise: int
    elapsed_s: float
    details: list = field(default_factory=list)
    skipped_duplicate: int = 0
    swept: int = 0  # windows of undetected audio heard twice
    sweep_added: int = 0

    def to_json(self) -> dict:
        d = dict(self.__dict__)
        d["project"] = str(self.project)
        return d


_EN_FUNCTION = {"i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them", "my", "your", "his",
                "our", "their", "the", "an", "is", "are", "was", "were", "be", "been", "am", "do", "does", "did",
                "have", "has", "had", "will", "would", "can", "could", "should", "must", "not", "don't", "can't",
                "won't", "i'm", "you're", "it's", "that's", "what", "why", "how", "who", "where", "when", "this",
                "that", "there", "here", "to", "of", "in", "on", "at", "for", "with", "and", "but", "or", "if",
                "so", "just", "like", "all", "some", "any", "no", "yes", "too", "very", "about", "get", "go"}


def is_english(text: str) -> bool:
    return bool(_LATIN.search(text)) and not _KANA_KANJI.search(text)


_LEXICON: set[str] | None = None
LEXICON_MIN_COUNT = 15  # English words recur across glosses (perfect 135, stop 271); foreign words rarely (bok 6)
# Function words of the languages Whisper drifts into on Japanese audio (Spanish, Portuguese, Italian, French,
# German). "Tiempo en el Beta Hall." passed as English (en, beta, hall are gloss words) and replaced a correct line.
_NOT_ENGLISH = {"de", "la", "le", "el", "les", "los", "las", "que", "y", "e", "o", "der", "die", "das", "un", "una",
                "en", "es", "del", "al", "lo", "se", "por", "con", "para", "pero", "muy", "est", "et", "du", "des",
                "il", "nos", "mas", "ich", "und", "ist", "nicht", "mit", "ein", "eine", "di", "che", "per",
                "um", "uma", "com", "não", "sie", "wir"}


def english_lexicon() -> set[str]:
    """Common English words: those recurring across the offline dictionary's glosses (JMdict).
    Empty if the dictionary is not installed. Cached as a word list next to the index."""
    global _LEXICON
    if _LEXICON is not None:
        return _LEXICON
    words: set[str] = set()
    try:
        import sqlite3
        from collections import Counter
        from ..japanese import dictionary as D
        folder = D.dict_dir()
        cache = folder / f"english-words-{LEXICON_MIN_COUNT}.txt"
        index = folder / "jmdict.sqlite"
        if cache.is_file() and index.is_file() and cache.stat().st_mtime >= index.stat().st_mtime:
            words = set(cache.read_text(encoding="utf-8").split())
        elif index.is_file():
            counts: Counter = Counter()
            db = sqlite3.connect(f"file:{index}?mode=ro", uri=True)
            for (data,) in db.execute("SELECT data FROM entries"):
                counts.update(re.findall(r"[a-z]+", str(data).lower()))
            db.close()
            words = {w for w, n in counts.items() if n >= LEXICON_MIN_COUNT} - _NOT_ENGLISH
            tmp = cache.with_suffix(".tmp")
            tmp.write_text("\n".join(sorted(words)), encoding="utf-8")
            tmp.replace(cache)
    except Exception:
        words = set()
    _LEXICON = words
    return words


def english_sentence(text: str) -> bool:
    """Real English, not Latin-letter noise (Turkish/Portuguese-looking mishearings, single words that
    could be names: "Hey" for ケイ). Two or more words, and either most of them are English words
    (dictionary glosses) or, without the dictionary, at least one is a common English word."""
    words = re.findall(r"[A-Za-z']+", text.lower())
    if not is_english(text) or len(words) < 2 or re.search(r"[¿¡ñçãõàèìòùâêîôûäöüß]", text.lower()):
        return False  # Spanish/Portuguese/French/German marks: not English
    if any(w in _NOT_ENGLISH for w in words) and not any(w in _EN_FUNCTION for w in words):
        return False  # a foreign function word and no English one: "Tiempo en el Beta Hall."
    if len(words) >= 4 and not any(w in _EN_FUNCTION for w in words):
        return False  # four English words without one function word are a word salad of look-alikes
    lex = english_lexicon()
    if lex:
        known = sum(1 for w in words if w not in _NOT_ENGLISH and (
            w in _EN_FUNCTION or w.removesuffix("'s").removesuffix("n't") in lex or w.split("'")[0] in lex))
        return known / len(words) >= 0.6  # names inside English sentences ("Jeff") are not in the lexicon
    return any(w in _EN_FUNCTION for w in words)


def whisper_usable(text: str, avg_logprob: float | None, no_speech: float | None) -> bool:
    t = text.strip().lower()
    if not t or any(h in t for h in HALLUCINATIONS) or _FOREIGN.search(text):
        return False
    if no_speech is not None and no_speech >= MAX_NO_SPEECH:
        return False
    if avg_logprob is not None and avg_logprob < MIN_LOGPROB:
        return False
    if not is_english(text) and not _KANA_KANJI.search(text):
        return False  # neither Japanese nor English
    if is_english(text):
        letters = re.sub(r"[^a-z]", "", t)
        syllables = re.findall(r"[a-z]+", t)
        if len(set(letters)) <= 3 or (len(syllables) >= 3 and len(set(syllables)) == 1):
            return False  # "Mm-mm-mm", "MMMMMMMM", "la la la": hummed or romanised noise
    return True


def _usable_word(w) -> bool:
    """A heard word counts only if its segment was confident (hallucination phrases are checked on the
    joined text per target)."""
    _s, _e, _t, lp, ns = w
    return not ((ns is not None and ns >= MAX_NO_SPEECH) or (lp is not None and lp < MIN_LOGPROB))


def _join(words) -> str:
    return _clean("".join(w[2] for w in sorted(words, key=lambda w: w[0])))


def _clean(text: str) -> str:
    return text.strip().strip("　").strip()


def thin(seg: Segment) -> bool:
    """Far too little text for the time someone is speaking."""
    dur = float(seg.end - seg.start)
    n = len(re.sub(r"[\s、。！？!?…ー〜]", "", seg.text_ja))
    return dur >= 1.0 and (n <= 3 or n / dur < 1.6)


_KATA = re.compile(r"[ァ-ヺー]")


def katakana_heavy(seg: Segment) -> bool:
    """ReazonSpeech writes English as katakana (ノースタート for "No, stop"): mostly-katakana lines."""
    chars = re.sub(r"[\s、。！？!?…〜]", "", seg.text_ja)
    return len(chars) >= 4 and float(seg.end - seg.start) >= 0.8 and len(_KATA.findall(chars)) / len(chars) >= 0.6


def _protected(seg: Segment) -> bool:
    return seg.review_state not in ("new", "flagged") or bool(seg.locks) or bool(seg.formatting.get("lang"))


def _recognitions(proj: Project, source_id: str | None = None) -> list:
    return [r for r in proj.runs() if r["status"] == "done"
            and (source_id is None or r["source_id"] == source_id)
            and not json.loads(r["settings_json"] or "{}").get("candidate_only")]


def listening_audio(proj: Project, source_id: str | None = None, cancel=None):
    """The audio the recognition heard: the separated vocals when it was vocals-first. Under anime music
    the voice detector hears little on the full mix (on one episode, 517 s of speech against 861 s on
    the vocals), so gaps were found almost nowhere. Returns (source, audio, vocals?)."""
    src, audio = source_audio(proj, source_id, cancel=cancel)
    runs = _recognitions(proj, src["id"])
    if not runs or json.loads(runs[-1]["settings_json"] or "{}").get("audio_variant") != "vocals":
        return src, audio, False
    from ..media.probe import probe
    from .variants import available, extract_variant
    if not available("vocals"):
        return src, audio, False
    info = probe(Path(src["path"]))
    vocals = extract_variant(info, info.stream(audio.stream_index), Fraction(0), None, "vocals",
                             channel_mode=getattr(audio, "channel_mode", "mix"), separator_kind="spleeter",
                             cancel=cancel)  # cached by the recognition (same channel)
    return src, vocals, True


def _uncovered(a: float, b: float, lines: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Parts of [a, b] no line covers."""
    parts = [(a, b)]
    for s, e in lines:
        nxt = []
        for x, y in parts:
            if e <= x or s >= y:
                nxt.append((x, y))
                continue
            if s > x:
                nxt.append((x, s))
            if e < y:
                nxt.append((e, y))
        parts = nxt
    return parts


def _pcm(path):
    import wave

    import numpy as np
    with wave.open(str(path)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768, w.getframerate()


def _db(x) -> float:
    import numpy as np
    return float(10 * np.log10(1e-12 + np.mean(x * x))) if len(x) else -120.0


def speech_floor(pcm, sr: int, lines: list[tuple[float, float]]) -> float | None:
    """Level (dB) of the quietest fifth of the lines: quieter audio is not taken for speech."""
    import numpy as np
    levels = [_db(pcm[int(a * sr):int(b * sr)]) for a, b in lines if b - a > 0.05]
    return float(np.percentile(levels, SWEEP_FLOOR_PERCENTILE)) if levels else None


def voiced_span(pcm, sr: int, a: float, b: float, floor: float) -> tuple[float, float] | None:
    """First and last 0.1 s frame in [a, b] (seconds in ``pcm``) as loud as ``floor``: where the voice is.
    ReazonSpeech placed the first word of a swept line 3 s early, over silent vocals."""
    frame = int(0.1 * sr)
    loud = [t for t in range(int(a * sr), max(int(a * sr), int(b * sr) - frame + 1), frame)
            if _db(pcm[t:t + frame]) >= floor]
    return (loud[0] / sr, (loud[-1] + frame) / sr) if loud else None


def plan_sweep(pcm, sr: int, lines: list[tuple[float, float]],
               blocked: list[tuple[float, float]] = ()) -> list[tuple[float, float]]:
    """Windows (seconds from the start of ``pcm``) over the audio no line covers that is loud enough to be
    speech: 2–8 s, cut at the quietest 0.1 s, overlapping 0.5 s. ``lines`` are relative to ``pcm`` too;
    ``blocked`` stretches (outside what recognition covered) get no windows."""
    import numpy as np
    floor = speech_floor(pcm, sr, lines)
    if floor is None:
        return []
    margin, frame, half = int(SWEEP_MARGIN * sr), int(0.1 * sr), int(0.05 * sr)
    lo, hi, overlap = int(SWEEP_MIN * sr), int(SWEEP_MAX * sr), int(SWEEP_OVERLAP * sr)
    free = _uncovered(0, len(pcm), [(int(a * sr) - margin, int(b * sr) + margin) for a, b in lines]
                      + [(int(a * sr), int(b * sr)) for a, b in blocked])
    out = []
    for i, j in free:
        i, j = int(i), int(j)
        while j - i >= lo:
            k = j
            if j - i > hi:
                k = min(range(i + hi // 2, min(i + hi, j - lo) + 1, half),
                        key=lambda t: _db(pcm[t - half:t + half]))
            frames = sorted((_db(pcm[t:t + frame]) for t in range(i, k - frame + 1, frame)), reverse=True)
            if len(frames) >= 2 and frames[1] >= floor:
                out.append((i / sr, k / sr))
            if k == j:
                break
            i = k - overlap
    return out


def _agree(a: str, b: str) -> float:
    import difflib
    ra, rb = _reading(a), _reading(b)
    return difflib.SequenceMatcher(None, ra, rb, autojunk=False).ratio() if ra and rb else 0.0


def sweep_rejects(on_vocals: str, on_mix: str) -> str:
    """Why a window's two hearings are not a line ("" = they are): both must have heard real words, enough
    different sounds, and the same ones."""
    if not (_real(on_vocals) and _real(on_mix)):
        return "one hearing heard no words" if (on_vocals or on_mix) else "nothing heard"
    if len(set(_reading(on_vocals))) < SWEEP_KANA or len(set(_reading(on_mix))) < SWEEP_KANA:
        return "too few sounds to trust"
    if _agree(on_vocals, on_mix) < SWEEP_AGREE:
        return "the two hearings differ"
    return ""


def sweep_accepts(on_vocals: str, on_mix: str) -> bool:
    return not sweep_rejects(on_vocals, on_mix)


def _hear_windows(rz, model, path, windows: list[tuple[float, float]], sr: int, cancel) -> list[tuple[str, list]]:
    """ReazonSpeech text and token start times (seconds in the file) per window."""
    heard: list[tuple[list, list]] = [([], []) for _ in windows]

    def on(ev):
        k = ev.get("span")
        if ev.get("event") == "segment" and k is not None and 0 <= k < len(windows):
            heard[k][0].append(_clean(ev["text"]))
            heard[k][1].extend(w["start"] for w in ev.get("words") or [] if w.get("start") is not None)
    run_worker(rz.python, rz.worker, {"audio": str(path), "model": model.files,
                                      "spans": [[int(a * sr), int(b * sr)] for a, b in windows]}, on, cancel)
    return [("".join(t), sorted(w)) for t, w in heard]


def _real(text: str) -> bool:
    """ReazonSpeech heard a real word, not just a filler."""
    return bool(text) and text.strip("、。！？!?") not in FILLERS and len(text) >= 2


def _repeats_neighbour(text: str, a: float, b: float, segs: list) -> bool:
    """The gap only re-hears a line within 2 s (whose timing came out short), so adding it would show the
    sentence twice. Scattered shared sounds count too. That once dropped a real short line (a two-word line beside
    a long one), but counting only runs of shared sounds let through 31 short words on four
    episodes heard in breaths between lines (すばらしい, 正解は, 二人), of which 2 were real: keep it."""
    import difflib
    heard = _reading(text)
    if not heard:
        return False
    for s in segs:
        if float(s.end) >= a - 2.0 and float(s.start) <= b + 2.0 and s.text_ja.strip():
            m = difflib.SequenceMatcher(None, heard, _reading(s.text_ja), autojunk=False)
            if sum(k.size for k in m.get_matching_blocks()) / len(heard) >= DUPLICATE:
                return True
    return False


def find_targets(proj: Project, source_id: str | None = None, cancel=None) -> tuple[list, list, object]:
    """Gaps are the parts of detected speech no line covers (≥ MIN_GAP), not only detected stretches that
    are mostly uncovered: a sentence right after a line used to hide inside that line's stretch."""
    from .transcribe import run_vad
    src, audio, vocals = listening_audio(proj, source_id, cancel=cancel)
    sr, o = audio.sample_rate, float(audio.origin)
    segs = [s for s in proj.segments(src["id"]) if not s.formatting.get("untimed")]
    lines = [(float(s.start), float(s.end)) for s in segs]
    spans = [(o + a / sr, o + b / sr) for a, b in run_vad(audio, gap_detector(vocals), cancel=cancel)]
    ranges = heard_ranges(proj, src["id"])
    spans = [(max(a, lo), min(b, hi)) for a, b in spans for lo, hi in ranges if b > lo and a < hi]
    gaps = [(x, y) for a, b in spans for x, y in _uncovered(a, b, lines) if y - x >= MIN_GAP]
    thin_lines = [s for s in segs if (thin(s) or katakana_heavy(s)) and not _protected(s)]
    return gaps, thin_lines, (src, audio)


def heard_ranges(proj: Project, source_id: str) -> list[tuple[float, float]]:
    """The stretches of the media recognition covered (seconds, merged over every recognition run): a run over
    the first 30 minutes of a film must not make the other 75 look like missed speech."""
    out = []
    for r in _recognitions(proj, source_id):
        scale = r["tb_num"] / r["tb_den"]
        end = r["range_end_ticks"]
        out.append((r["range_start_ticks"] * scale, end * scale if end is not None else float("inf")))
    if not out:
        return [(0.0, float("inf"))]
    merged: list[list[float]] = []
    for a, b in sorted(out):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def _latest_run_id(proj: Project, source_id: str) -> str | None:
    runs = _recognitions(proj, source_id)
    return runs[-1]["id"] if runs else None


def _timebase(proj: Project, source_id: str):
    ref = next((s for s in proj.segments(source_id)), None)
    if ref is not None:
        return ref.tb
    from ..timebase import TimeBase  # no lines yet: the time base of the recognition run
    runs = [r for r in proj.runs() if r["status"] == "done" and r["source_id"] == source_id]
    return TimeBase(runs[-1]["tb_num"], runs[-1]["tb_den"]) if runs else TimeBase(1, 1000)


def pending(project: Path) -> bool:
    """True when the latest finished recognition has not had its second listen yet."""
    with Project.open(project) as proj:
        runs = _recognitions(proj)
        if not runs or runs[-1]["engine"] == "haas":  # it listens to everything, several times over, by itself; what
            return False  # ReazonSpeech adds to it is mostly misheard (12.1 → 14.5% of the sounds on one episode)
        return proj.get_meta("second_listen_run") != runs[-1]["id"]


def _mark_done(project: Path) -> None:
    with Project.open(project) as proj:
        runs = _recognitions(proj)
        if runs:
            proj.set_meta("second_listen_run", runs[-1]["id"])


def run(project: Path, source_id: str | None = None, progress: ProgressFn | None = None,
        cancel: threading.Event | None = None) -> SecondListenResult:
    progress = progress or (lambda f, s: None)
    t0 = time.monotonic()
    progress(0.02, "finding missed speech")
    with Project.open(project) as proj:
        gaps, thin_lines, (src, audio) = find_targets(proj, source_id, cancel)
        thin_spans = [(float(s.start), float(s.end), s.id) for s in thin_lines]
        lines_now = [(float(s.start), float(s.end)) for s in proj.segments(src["id"])
                     if not s.formatting.get("untimed")]
        _, plain = source_audio(proj, src["id"], cancel=cancel)
    mix = plain if Path(plain.path) != Path(audio.path) else None  # recognition heard the vocals: sweep too
    o, sr = float(audio.origin), audio.sample_rate
    res = SecondListenResult(Path(project), len(gaps), len(thin_spans), 0, 0, 0, 0, 0.0)
    rz = engines.engine("reazonspeech-k2")
    if not gaps and not thin_spans and (mix is None or not rz.available):
        with Project.open(project) as proj:
            proj.set_meta("second_listen_log", {"run": _latest_run_id(proj, src["id"]), "source": src["id"],
                                                "vocals": mix is not None, "gaps": [], "thin": [], "sweep": [],
                                                "detector": gap_detector(mix is not None).get("detector", "silero")})
        _mark_done(project)
        res.elapsed_s = round(time.monotonic() - t0, 1)
        progress(1.0, "nothing missed")
        return res
    # every heard segment belongs to exactly one target (the one it overlaps most), so text never
    # lands on two neighbouring lines
    spans = [(a, b) for a, b in gaps] + [(a, b) for a, b, _ in thin_spans]

    def owner(s: float, e: float) -> int | None:
        for k, (a, b) in enumerate(spans):  # a word whose midpoint lies inside a target belongs to it
            if a <= s <= b:
                return k
        best, best_ov = None, 0.0
        for k, (a, b) in enumerate(spans):
            ov = min(e, b + 0.2) - max(s, a - 0.2)
            if ov > best_ov:
                best, best_ov = k, ov
        if best is None:  # no overlap: nearest target within 0.3 s
            dist = [(min(abs(s - b), abs(e - a)), k) for k, (a, b) in enumerate(spans)]
            d, k = min(dist) if dist else (1e9, None)
            best = k if d <= 0.3 else None
        return best

    # ReazonSpeech first (fast): Whisper then hears only the thin lines and the gaps ReazonSpeech found no
    # real words in (English, or nothing). It takes seconds per clip on the CPU, and on one anime episode
    # with 115 gaps hearing them all took 7 minutes for nothing but alternatives.
    heard_r: list[tuple[float, str, int | None]] = []
    rmodel = engines.find_model("reazon:k2-v2") if rz.available else None
    if gaps and rz.available:
        progress(0.05, "listening again (ReazonSpeech)")
        run_worker(rz.python, rz.worker, {"audio": str(audio.path), "model": rmodel.files,
                                          "spans": [[int(max(0.0, a - o - 0.2) * sr), int((b - o + 0.2) * sr)]
                                                    for a, b in gaps]},
                   lambda ev: ev.get("event") == "segment" and heard_r.append(
                       (o + ev["start"], _clean(ev["text"]), ev.get("span"))),
                   cancel)
    by_target_r: dict[int, list] = {}
    for r in heard_r:
        # the worker says which gap a piece came from; by time, a padded clip's start could fall inside the
        # previous (thin) target and its text went to the wrong place
        k = r[2] if r[2] is not None and 0 <= r[2] < len(gaps) else owner(r[0], r[0] + 0.5)
        if k is not None:
            by_target_r.setdefault(k, []).append(r)
    rtexts = ["".join(r[1] for r in by_target_r.get(k, []) if r[1]).strip() for k in range(len(gaps))]
    sweep_windows: list[tuple[float, float]] = []
    voiced: list = []
    on_vocals: list = []
    on_mix: list = []
    if mix is not None and rz.available:
        # audio no detector found: everything but the lines and the gaps ReazonSpeech just heard words in
        covered = lines_now + [g for k, g in enumerate(gaps) if _real(rtexts[k])]
        with Project.open(project) as proj:
            ranges = heard_ranges(proj, src["id"])
        pcm, psr = _pcm(audio.path)
        # only inside the stretches recognition covered: the rest counts as covered
        outside = _uncovered(o - 1.0, o + len(pcm) / psr + 1.0, ranges)
        sweep_windows = plan_sweep(pcm, psr, [(a - o, b - o) for a, b in covered],
                                   [(a - o, b - o) for a, b in outside if b > a])
        floor = speech_floor(pcm, psr, [(a - o, b - o) for a, b in lines_now])
        voiced = [voiced_span(pcm, psr, a, b, floor) if floor is not None else None for a, b in sweep_windows]
        del pcm
        res.swept = len(sweep_windows)
        if sweep_windows:
            progress(0.08, "listening to undetected audio (ReazonSpeech)")
            on_vocals = _hear_windows(rz, rmodel, audio.path, sweep_windows, sr, cancel)
            on_mix = _hear_windows(rz, rmodel, mix.path, sweep_windows, mix.sample_rate, cancel)
    targets = [(a, b) for k, (a, b) in enumerate(gaps) if not _real(rtexts[k]) and b - a >= WHISPER_GAP]
    targets += [(a, b) for a, b, _ in thin_spans]
    fw = engines.engine("faster-whisper")
    heard_w: list[tuple[float, float, str, float | None, float | None]] = []
    if fw.available and targets:
        model = engines.find_model("fw:large-v3")  # only when needed: the sweep works without Whisper
        windows = sorted((max(0.0, a - o - 0.2), b - o + 0.2) for a, b in targets)
        merged: list[list[float]] = []
        for a, b in windows:  # faster-whisper skips overlapping clips: merge them first
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        clips = [round(x, 2) for a, b in merged for x in (a, b)]
        run_worker(fw.python, fw.worker, {
            "mode": "transcribe", "audio": str(audio.path), "model": model.path, "language": None,
            "multilingual": True, "clip_timestamps": clips, "vad": False, "beam_size": 5,
            "word_timestamps": True},
            lambda ev: (ev.get("event") == "segment" and _add_words(ev, o, heard_w)
                        or ev.get("event") == "progress" and progress(0.1 + 0.8 * ev.get("fraction", 0),
                                                                      "listening again (Whisper)")),
            cancel)
    progress(0.9, "deciding")

    by_target_w: dict[int, list] = {}
    for w in heard_w:
        mid = (w[0] + w[1]) / 2
        k = owner(mid, mid + 0.01)
        if k is not None:
            by_target_w.setdefault(k, []).append(w)

    # what happened to every stretch listened to, for `kotowanko diagnose` ("why is this sentence missing?")
    with Project.open(project) as proj:
        run_id = _latest_run_id(proj, src["id"])
    log: dict = {"run": run_id, "source": src["id"], "vocals": mix is not None, "gaps": [], "thin": [], "sweep": [],
                 "detector": gap_detector(mix is not None).get("detector", "silero")}

    def note(kind: str, a: float, b: float, outcome: str, **heard) -> None:
        log[kind].append({"a": round(a, 2), "b": round(b, 2), "outcome": outcome,
                          **{k: v[:80] for k, v in heard.items() if v}})

    with Project.open(project) as proj:
        with proj.edit("Second listen") as g:
            tb = None
            for k, (a, b) in enumerate(gaps):
                ws = [w for w in by_target_w.get(k, []) if _usable_word(w)]
                if ws and not whisper_usable(_join(ws), None, None):
                    ws = []
                wtext = _join(ws)
                rtext = rtexts[k]
                r_real = _real(rtext)
                text, lang, why, alts = None, None, "", []
                if r_real:
                    text, why = rtext, "ReazonSpeech heard it on a second, more sensitive listen"
                    if wtext:
                        alts = [{"text": wtext, "engine": "Whisper (second listen)"}]
                elif wtext and english_sentence(wtext) and ws and all((w[4] or 0) < 0.4 and (w[3] or 0) > -0.7 for w in ws):
                    text, lang, why = wtext, "en", "Whisper heard English; the Japanese recogniser heard almost nothing"
                if not text:
                    res.skipped_noise += 1
                    note("gaps", a, b, "only a filler or noise heard", reazonspeech=rtext, whisper=wtext)
                    continue
                if not lang and _repeats_neighbour(text, a, b, proj.segments(src["id"])):
                    res.skipped_duplicate += 1
                    note("gaps", a, b, "repeats a line next to it", reazonspeech=rtext)
                    continue
                note("gaps", a, b, "added", reazonspeech=rtext, whisper=wtext)
                tb = tb or _timebase(proj, src["id"])
                start = max(a, (ws[0][0] if ws else a))
                end = max(start + 0.4, min(b, ws[-1][1]) if ws else b)
                seg = Segment(id=new_id(), source_id=src["id"], stream_index=audio.stream_index,
                              start_ticks=tb.from_seconds_round(Fraction(start).limit_denominator(100000)),
                              end_ticks=tb.from_seconds_round(Fraction(end).limit_denominator(100000)),
                              tb_num=tb.num, tb_den=tb.den, text_ja=text, review_state="flagged",
                              flags=[{"code": "second_listen", "heuristic": True, "detail": "recovered: " + why}],
                              formatting={"candidates": alts, **({"lang": "en"} if lang else {})})
                g.insert(seg)
                res.added += 1
                res.english += lang == "en"
                res.details.append({"at": round(start, 2), "text": text, "why": why})
            for j, (a, b, sid) in enumerate(thin_spans):
                seg = proj.get_segment(sid)
                if _protected(seg):
                    continue
                ws = [w for w in by_target_w.get(len(gaps) + j, []) if _usable_word(w)]
                wtext = _join(ws)
                if wtext and not whisper_usable(wtext, None, None):
                    note("thin", a, b, "Whisper's text unusable", whisper=wtext)
                    continue
                if not wtext:
                    note("thin", a, b, "Whisper heard nothing")
                    continue
                english = is_english(wtext)
                if english:
                    # English replaces a line only as a real sentence heard with confidence
                    # the line is known to be under-transcribed, so the same bar as Japanese applies
                    ok = english_sentence(wtext) and all((w[4] or 0) < 0.5 and (w[3] or 0) > -0.8 for w in ws)
                else:
                    ok = (thin(seg) and len(wtext.replace(" ", "")) >= max(4, 2 * len(seg.text_ja))
                          and all((w[4] or 0) < 0.5 and (w[3] or 0) > -0.8 for w in ws))
                if not ok:
                    note("thin", a, b, "not clearly more than the line", whisper=wtext)
                    if english and wtext and all(c.get("text") != wtext for c in seg.formatting.get("candidates", [])):
                        before = seg.snapshot()  # unsure English: offered, never applied
                        seg.formatting = dict(seg.formatting, candidates=list(seg.formatting.get("candidates", [])) +
                                              [{"text": wtext, "engine": "Whisper heard English (unsure)"}])
                        g.update(seg, before)
                    continue
                before = seg.snapshot()
                cands = list(seg.formatting.get("candidates", []))
                cands.append({"text": seg.text_ja, "engine": "first recognition"})
                seg.text_ja = wtext
                seg.formatting = dict(seg.formatting, candidates=cands, **({"lang": "en"} if english else {}))
                seg.flags = [f for f in seg.flags if f.get("code") != "second_listen"] + [{
                    "code": "second_listen", "heuristic": True,
                    "detail": ("Whisper heard English" if english else "Whisper heard much more") +
                              f"; first recognition was {before['text_ja']!r}"}]
                seg.review_state = "flagged"
                _mark_derived_stale(seg)  # romaji and translations follow the new Japanese
                g.update(seg, before)
                res.replaced += 1
                res.english += english
                res.details.append({"at": round(a, 2), "text": wtext, "was": before["text_ja"]})
                note("thin", a, b, "replaced", whisper=wtext)
            for (a, b), (tv, _wv), (tm, wm), vs in zip(sweep_windows, on_vocals, on_mix, voiced):
                why_not = sweep_rejects(tv, tm)
                if why_not:
                    note("sweep", o + a, o + b, why_not, vocals=tv, mix=tm)
                    continue
                start, end = o + a, o + b
                if wm:  # where the words are, not the whole window
                    start, end = max(start, float(mix.origin) + wm[0] - 0.1), min(end, float(mix.origin) + wm[-1] + 0.6)
                if vs:  # and where the separated voice is loud
                    start, end = max(start, o + vs[0]), min(end, o + vs[1] + 0.2) if o + vs[1] + 0.2 > start else end
                end = max(end, start + 0.5)
                segs = proj.segments(src["id"])
                if any(float(x.start) < end and float(x.end) > start for x in segs) or _repeats_neighbour(tm, start, end, segs):
                    res.skipped_duplicate += 1  # a line this pass just recovered, or one heard again
                    note("sweep", o + a, o + b, "overlaps or repeats a line", vocals=tv, mix=tm)
                    continue
                note("sweep", o + a, o + b, "added", vocals=tv, mix=tm)
                tb = tb or _timebase(proj, src["id"])
                why = "heard alike on the separated voices and the full mix; no voice detector found it"
                g.insert(Segment(id=new_id(), source_id=src["id"], stream_index=audio.stream_index,
                                 start_ticks=tb.from_seconds_round(Fraction(start).limit_denominator(100000)),
                                 end_ticks=tb.from_seconds_round(Fraction(end).limit_denominator(100000)),
                                 tb_num=tb.num, tb_den=tb.den, text_ja=tm, review_state="flagged",
                                 flags=[{"code": "second_listen", "heuristic": True, "detail": "recovered: " + why}],
                                 formatting={"candidates": [{"text": tv, "engine": "ReazonSpeech (separated voices)"}]
                                             if tv != tm else []}))
                res.added += 1
                res.sweep_added += 1
                res.details.append({"at": round(start, 2), "text": tm, "why": why})
            proj.set_meta("second_listen_log", log)
    _mark_done(project)
    res.elapsed_s = round(time.monotonic() - t0, 1)
    progress(1.0, "done")
    return res
