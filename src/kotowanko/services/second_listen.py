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
from ..project.store import Project, Segment, new_id
from .diarize import source_audio
from .lyrics import _reading

ProgressFn = Callable[[float, str], None]

SENSITIVE_VAD = {"threshold": 0.25, "min_silence_duration_ms": 200, "speech_pad_ms": 150,
                 "min_speech_duration_ms": 200, "max_speech_duration_s": 20}
# On separated vocals (anime: recognition heard the vocals) the detector must be far more sensitive: at 0.25 it
# still missed whole sentences in high-pitched cartoon voices that ReazonSpeech heard perfectly well.
VOCALS_VAD = dict(SENSITIVE_VAD, threshold=0.15)
MIN_GAP = 0.5  # seconds of detected speech no line covers
WHISPER_GAP = 1.0  # shorter gaps ReazonSpeech heard nothing real in are not a spoken English sentence
DUPLICATE = 0.6  # share of a heard gap already in a neighbouring line (that line's timing was just short)
HALLUCINATIONS = ("thanks for watching", "thank you for watching", "we'll be right back", "subscribe",
                  "ご視聴ありがとうございました", "ご清聴ありがとうございました", "チャンネル登録", "字幕",
                  "subtitles by", "thank you.", "bye.", "おやすみなさい")
FILLERS = {"うん", "うわ", "はい", "あ", "あっ", "え", "ええ", "おお", "おっ", "ん", "わ", "ああ", "うー", "ふう",
           "ピッ", "ピピッ"}  # ReazonSpeech's word for a beep or a click: 24 times "Beep!" over 8 episodes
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
_NOT_ENGLISH = {"de", "la", "le", "el", "les", "los", "que", "y", "e", "o", "der", "die", "das", "un", "una"}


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
                             separator_kind="spleeter", cancel=cancel)  # cached by the recognition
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


def _real(text: str) -> bool:
    """ReazonSpeech heard a real word, not just a filler."""
    return bool(text) and text.strip("、。！？!?") not in FILLERS and len(text) >= 2


def _repeats_neighbour(text: str, a: float, b: float, segs: list) -> bool:
    """The gap only re-hears a line within 2 s (whose timing came out short), so adding it would show the
    sentence twice."""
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
    spans = [(o + a / sr, o + b / sr) for a, b in run_vad(audio, VOCALS_VAD if vocals else SENSITIVE_VAD,
                                                          cancel=cancel)]
    gaps = [(x, y) for a, b in spans for x, y in _uncovered(a, b, lines) if y - x >= MIN_GAP]
    thin_lines = [s for s in segs if (thin(s) or katakana_heavy(s)) and not _protected(s)]
    return gaps, thin_lines, (src, audio)


def pending(project: Path) -> bool:
    """True when the latest finished recognition has not had its second listen yet."""
    with Project.open(project) as proj:
        runs = _recognitions(proj)
        return bool(runs) and proj.get_meta("second_listen_run") != runs[-1]["id"]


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
    o, sr = float(audio.origin), audio.sample_rate
    res = SecondListenResult(Path(project), len(gaps), len(thin_spans), 0, 0, 0, 0, 0.0)
    if not gaps and not thin_spans:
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
    heard_r: list[tuple[float, str]] = []
    rz = engines.engine("reazonspeech-k2")
    if gaps and rz.available:
        progress(0.05, "listening again (ReazonSpeech)")
        rmodel = engines.find_model("reazon:k2-v2")
        run_worker(rz.python, rz.worker, {"audio": str(audio.path), "model": rmodel.files,
                                          "spans": [[int(max(0.0, a - o - 0.2) * sr), int((b - o + 0.2) * sr)]
                                                    for a, b in gaps]},
                   lambda ev: ev.get("event") == "segment" and heard_r.append((o + ev["start"], _clean(ev["text"]))),
                   cancel)
    by_target_r: dict[int, list] = {}
    for r in heard_r:
        k = owner(r[0], r[0] + 0.5)
        if k is not None:
            by_target_r.setdefault(k, []).append(r)
    rtexts = ["".join(r[1] for r in by_target_r.get(k, []) if r[1]).strip() for k in range(len(gaps))]
    targets = [(a, b) for k, (a, b) in enumerate(gaps) if not _real(rtexts[k]) and b - a >= WHISPER_GAP]
    targets += [(a, b) for a, b, _ in thin_spans]
    fw = engines.engine("faster-whisper")
    model = engines.find_model("fw:large-v3")
    heard_w: list[tuple[float, float, str, float | None, float | None]] = []
    if fw.available and targets:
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
                    continue
                if not lang and _repeats_neighbour(text, a, b, proj.segments(src["id"])):
                    res.skipped_duplicate += 1
                    continue
                if tb is None:
                    ref = next((s for s in proj.segments(src["id"])), None)
                    if ref is not None:
                        tb = ref.tb
                    else:  # no lines yet: use the time base of the recognition run
                        from ..timebase import TimeBase
                        runs = [r for r in proj.runs() if r["status"] == "done" and r["source_id"] == src["id"]]
                        tb = TimeBase(runs[-1]["tb_num"], runs[-1]["tb_den"]) if runs else TimeBase(1, 1000)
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
                    continue
                if not wtext:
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
                for tr in seg.translations.values():
                    if isinstance(tr, dict):
                        tr["stale"] = True
                g.update(seg, before)
                res.replaced += 1
                res.english += english
                res.details.append({"at": round(a, 2), "text": wtext, "was": before["text_ja"]})
    _mark_done(project)
    res.elapsed_s = round(time.monotonic() - t0, 1)
    progress(1.0, "done")
    return res
