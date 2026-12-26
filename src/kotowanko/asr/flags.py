"""Heuristic review flags for recognised segments.

These are *heuristics*, labelled as such.  They sort lines for review; they are
not probabilities and are never used to alter text.
"""

from __future__ import annotations

import re
import unicodedata

# Phrases Whisper is known to invent over silence/music in Japanese video.
SUSPECT_PHRASES = (
    "ご視聴ありがとうございました", "ご覧いただきありがとうございます", "チャンネル登録",
    "字幕", "最後までご視聴", "おやすみなさい", "提供", "次回もお楽しみに", "お疲れ様でした",
)


def _script_ratios(text: str) -> dict:
    counts = {"kana": 0, "kanji": 0, "latin": 0, "other": 0}
    for ch in text:
        if ch.isspace() or unicodedata.category(ch).startswith("P"):
            continue
        name = unicodedata.name(ch, "")
        if "HIRAGANA" in name or "KATAKANA" in name:
            counts["kana"] += 1
        elif "CJK UNIFIED" in name or "CJK COMPATIBILITY IDEOGRAPH" in name:
            counts["kanji"] += 1
        elif ch.isascii() and ch.isalpha() or "LATIN" in name:
            counts["latin"] += 1
        else:
            counts["other"] += 1
    total = sum(counts.values()) or 1
    return {k: v / total for k, v in counts.items()}


# ... and in English, over music
SUSPECT_ENGLISH = ("thanks for watching", "thank you for watching", "subscribe", "subtitles by", "captioning by",
                   "transcribed by", "amara.org", "copyright", "all rights reserved")


_REPEAT = re.compile(r"(.{1,12}?)\1{3,}")


def review_flags(text: str, start: float, end: float, metrics: dict, words: list[dict],
                 language: str = "ja") -> list[dict]:
    flags: list[dict] = []
    dur = max(1e-3, end - start)
    stripped = text.strip()

    def add(code: str, detail: str) -> None:
        flags.append({"code": code, "detail": detail, "heuristic": True})

    if not stripped:
        add("empty", "no text recognised")
        return flags
    cr = metrics.get("compression_ratio")
    if cr is not None and cr > 2.4:
        add("loop", f"compression ratio {cr:.2f} > 2.4 suggests repetition")
    elif _REPEAT.search(stripped):
        add("loop", "repeated substring")
    nsp, alp = metrics.get("no_speech_prob"), metrics.get("avg_logprob")
    if nsp is not None and alp is not None and nsp > 0.5 and alp < -0.8:
        add("silence", f"no-speech score {nsp:.2f} with low log-prob {alp:.2f}: possible silence hallucination")
    elif alp is not None and alp < -1.0:
        add("low_score", f"average log-prob {alp:.2f} (uncalibrated)")
    english = language == "en"
    for phrase in SUSPECT_ENGLISH if english else SUSPECT_PHRASES:
        if phrase in (stripped.lower() if english else stripped):
            add("suspect_phrase", f"“{phrase}” is a common invented line")
            break
    n_chars = sum(1 for c in stripped if not c.isspace())
    cps = n_chars / dur
    if dur >= 1.0 and cps > (30 if english else 16):
        add("density", f"{cps:.1f} chars/s is unusually dense")
    elif dur >= 4.0 and cps < 1.0:
        add("density", f"{cps:.1f} chars/s over {dur:.1f}s: missing speech?")
    ratios = _script_ratios(stripped)
    if ratios["latin"] > 0.5 and not english:
        add("language", f"{ratios['latin']:.0%} Latin script; unexpected language shift?")
    weak = [w for w in words if w.get("prob") is not None and w["prob"] < 0.25]
    if weak:
        add("weak_words", "low word scores: " + "、".join(w["text"].strip() for w in weak[:6]))
    return flags
