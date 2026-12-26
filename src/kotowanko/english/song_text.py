"""English lyrics as they are sung: words, their letters for the aligner, syllables, and line breaks.

Pure text, no models. The syllable rules are rules of thumb (English spelling has no exact ones): they decide
which letters light up together, never when, so a wrong split moves nothing in time.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

WORD = re.compile(r"[^\W_]+(?:['’‘`][^\W_]+)*|&")
_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
         "seventeen eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_LETTER_NAMES = dict(zip("abcdefghijklmnopqrstuvwxyz", (
    "ay bee see dee ee eff gee aitch eye jay kay ell em en oh pee cue are ess tee you vee doubleyou ex why "
    "zee").split()))
_UNSPELLED = re.compile(r"h?m+|s?h+|br+|gr+|ps+t|tsk|n'?th|hmph|zz+")  # hmm, shh, brr: sounds, not initials


@dataclass(frozen=True)
class Syllable:
    letters: str  # a–z only, as the aligner hears it (7 → "seven")
    at: int  # offset of its first character in the line
    word: int  # index of its word in the line


# --- numbers -------------------------------------------------------------------------------------------------

def number_words(n: int) -> list[str]:
    if n < 20:
        return [_ONES[n]]
    if n < 100:
        return [_TENS[n // 10]] + ([_ONES[n % 10]] if n % 10 else [])
    if 1100 <= n < 2000 and n % 1000:  # a year: nineteen ninety nine, nineteen oh five
        rest = n % 100
        tail = ["hundred"] if not rest else ["oh", _ONES[rest]] if rest < 10 else number_words(rest)
        return number_words(n // 100) + tail
    for size, name in ((10**9, "billion"), (10**6, "million"), (1000, "thousand"), (100, "hundred")):
        if n >= size:
            return number_words(n // size) + [name] + (number_words(n % size) if n % size else [])
    return []


def spoken(word: str) -> list[str]:
    """How a written word is said, as plain a–z words: "24" → twenty four, "DJ" → dee jay, "café" → cafe."""
    if word == "&":
        return ["and"]
    plain = "".join(c for c in unicodedata.normalize("NFKD", word) if not unicodedata.combining(c))
    out: list[str] = []
    for part in re.findall(r"\d+|[^\W\d_]+(?:['’‘`][^\W\d_]+)*", plain):
        if part.isdigit():
            if part.startswith("0") or len(part) > 10:
                out += [_ONES[int(d)] if d != "0" else "oh" for d in part]
            else:
                out += number_words(int(part))
            continue
        low = "".join(c for c in part.lower() if "a" <= c <= "z")
        if not low:
            continue
        if out and part.lower() in ("s", "th", "st", "nd", "rd"):  # 90s, 7th
            out[-1] = out[-1][:-1] + "ies" if part.lower() == "s" and out[-1].endswith("y") else out[-1] + low[-2:]
        elif len(low) > 1 and not re.search("[aeiouy]", low) and not _UNSPELLED.fullmatch(low):
            out += [_LETTER_NAMES[c] for c in low]
        else:
            out.append(low)
    return out


_ENGLISH_ONLY = {"the", "you", "and", "my", "it", "of", "that", "is", "with", "for", "your", "all", "this", "when", "just",
                 "what", "we", "are", "was", "love", "never", "know", "but", "can", "like", "dont", "im", "its"}


def language_of(lyrics: str) -> str | None:
    """"ja" for lyrics with Japanese lines, "en" for English ones, None when it is not clear (romaji alone)."""
    if re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", lyrics):
        return "ja"
    said = [_bare(m.group()) for m in WORD.finditer(lyrics)]
    return "en" if len(said) >= 6 and sum(w in _ENGLISH_ONLY for w in said) >= 0.12 * len(said) else None


# --- syllables -----------------------------------------------------------------------------------------------

_ONSETS = {"bl", "br", "cl", "cr", "dr", "fl", "fr", "gl", "gr", "pl", "pr", "tr", "tw", "ch", "sh", "th", "ph",
           "wh", "qu", "thr", "shr", "chr", "sc", "sk", "sp", "st", "str", "spr", "scr", "spl", "squ", "sw", "sl",
           "tl", "dl", "kl", "zl"}  # the last four: lit-tle, mid-dle
_TOGETHER = {"ch", "sh", "th", "ph", "wh", "qu", "gh"}  # one sound: never cut inside
_SILENT_E = re.compile(r"(?<=[^aeiouy])e(?=(?:ly|ful|less|ment|ness|times?|where|thing|one|body|how|day|land|side|"
                       r"line|light|night|man|men|teen|ty|s)$)")
_KEPT_E = re.compile(r"(?:[sxzcg]|ch|sh)e$")  # roses, wishes, dances: the e is said
_EXTRA = {"idea": (0, 1, 3), "ideas": (0, 1, 3), "area": (0, 2, 3), "create": (0, 3), "created": (0, 3, 5),
          "quiet": (0, 3), "diet": (0, 2), "science": (0, 3), "poem": (0, 2), "poet": (0, 2), "lion": (0, 2),
          "being": (0, 2), "people": (0, 3), "every": (0, 2), "everything": (0, 2, 5), "everybody": (0, 2, 5, 7),
          "everyone": (0, 2, 5), "everywhere": (0, 2, 5), "forever": (0, 3, 5), "evening": (0, 3), "business": (0, 3), "hundred": (0, 3), "sacred": (0, 2), "kindred": (0, 3), "naked": (0, 2),
          "cruel": (0, 3), "jewel": (0, 3), "fuel": (0, 2), "naive": (0, 2), "video": (0, 2, 4), "radio": (0, 2, 4),
          "piano": (0, 2, 3), "real": (0,), "eyes": (0,), "aren't": (0,), "weren't": (0,), "maybe": (0, 3), "something": (0, 4), "sometimes": (0, 4),
          "somewhere": (0, 4), "someone": (0, 4), "somebody": (0, 4, 6), "therefore": (0, 5), "create's": (0, 3)}


def syllables(word: str) -> list[int]:
    """Where each syllable of a written word starts: "tonight" → [0, 2], "little" → [0, 3]."""
    w = "".join(c for c in unicodedata.normalize("NFKD", word.lower()) if not unicodedata.combining(c))
    if len(w) != len(word):
        w = word.lower()
    if w in _EXTRA:
        return list(_EXTRA[w])
    silent = {m.start() for m in _SILENT_E.finditer(w) if not (w.endswith("s") and m.start() == len(w) - 2
                                                             and _KEPT_E.search(w[:-1]))}
    end = len(w)
    if m := re.search(r"['’‘`](?:s|ll|re|ve|d|m)$", w):  # love's, we'll
        end = m.start()
    if end > 2 and w[end - 1] == "e" and w[end - 2] not in "aeiou" and re.search("[aeiouy]", w[:end - 1]) and \
            not (w[end - 2] == "l" and end > 3 and w[end - 3] not in "aeiouylr"):
        silent.add(end - 1)  # love, time; but lit-tle
    if end > 3 and w[:end].endswith("ed") and w[end - 3] not in "tdaeiouy" and re.search("[aeiouy]", w[:end - 3]):
        silent.add(end - 2)  # loved, walked; but wait-ed
    nuclei: list[tuple[int, int]] = []
    i = 0
    while i < end:
        c = w[i]
        vowel = c in "aeiou" or (c == "y" and (i == end - 1 or w[i + 1] not in "aeiou" or i + 1 in silent
                                               or (w[i + 1:] == "ing" and i and w[i - 1] not in "aeiou")))
        if not vowel or i in silent or (c == "u" and i and w[i - 1] == "q"):
            i += 1
            continue
        j = i + 1
        while j < len(w) and j not in silent and w[j] in "aeiouyw" and not (
                w[j] in "yw" and j + 1 < len(w) and w[j + 1] in "aeiou" and j + 1 not in silent):
            if w[j:] == "ing":
                break  # go-ing, cry-ing
            if w[j - 1] == "i" and w[j] in "ao" and w[j - 2:j - 1] not in ("t", "s", "c", "g", "x") and j >= 2:
                break  # vi-olin, medi-a; but na-tion, spe-cial
            if w[j - 1] == "u" and w[j] == "a" and w[j - 2:j - 1] not in ("g", "q", ""):
                break  # us-u-al
            j += 1
        nuclei.append((i, j))
        i = j
    nt = re.search(r"(?<=[dsv])n['’‘`]t$", w)  # did-n't
    if nt and nuclei:
        nuclei.append((nt.start(), len(w)))
    starts = [0]
    for (_a, b), (c, _d) in zip(nuclei, nuclei[1:]):
        gap = w[b:c]
        letters = [k for k in range(b, c) if w[k] not in "'’‘`" and k not in silent]
        if not letters or (nt and c == nt.start()) or (gap == "y" and w[c:] == "ing"):
            cut = c  # did-n't, play-ing
        elif gap in ("ng", "ck", "x", "ngs"):
            cut = c  # sing-ing, rock-ing
        elif len(letters) == 1:
            cut = letters[0]  # ba-by
        else:
            keep = 0 if gap in _TOGETHER or (len(gap) == 2 and gap[0] in "bcdfgpt" and gap[1] in "rl") else 1
            # fa-ther and se-cret, but af-ter
            k = keep
            while k < len(gap) - 1 and gap[k:] not in _ONSETS and gap[k:] not in _TOGETHER:
                k += 1
            if 0 < k < len(gap) and gap[k - 1:k + 1] in _TOGETHER:
                k += 1
            cut = b + k
        if cut > starts[-1]:
            starts.append(cut)
    return starts


def sung(line: str) -> list[Syllable]:
    """Every syllable of a line, in order, with the letters the aligner should listen for."""
    out: list[Syllable] = []
    for wi, m in enumerate(WORD.finditer(line)):
        word = m.group()
        said = spoken(word)
        if not said:
            continue
        plain = "".join(c for c in word.lower() if "a" <= c <= "z")
        if len(said) == 1 and said[0] == plain:
            cuts = syllables(word) + [len(word)]
            pieces = [("".join(c for c in word[a:b].lower() if "a" <= c <= "z"), a) for a, b in zip(cuts, cuts[1:])]
        else:  # 24, DJ, café: said unlike it is written, so its sounds are spread over its characters
            sounds = []
            for s in said:
                cuts = syllables(s) + [len(s)]
                sounds += [s[a:b] for a, b in zip(cuts, cuts[1:])]
            pieces = [(s, min(len(word) - 1, i * len(word) // len(sounds))) for i, s in enumerate(sounds)]
        out += [Syllable(s, m.start() + a, wi) for s, a in pieces if s]
    return out


def groups(line: str) -> list[int]:
    """Where each piece that lights up together starts: syllables, and the spaces between words (a pause in the
    singing passes there). Punctuation goes with the word it touches."""
    cuts = {0}
    for m in re.finditer(r"\S+|\s+", line):
        cuts.add(m.start())
    for s in sung(line):
        word = line[:s.at].rfind(" ") + 1
        if any(c.isalnum() for c in line[word:s.at]):  # not the quote or bracket before the first syllable
            cuts.add(s.at)
    return sorted(cuts)


# --- comparing words -----------------------------------------------------------------------------------------

_SAME = {"cause": "because", "cuz": "because", "coz": "because", "til": "until", "till": "until", "em": "them",
         "ya": "you", "yeah": "yeah", "yea": "yeah", "yah": "yeah", "ooh": "oh", "ohh": "oh", "oooh": "oh", "o": "oh",
         "ok": "okay", "alright": "allright", "wanna": "wantto", "gonna": "goingto", "gotta": "gotto", "im": "iam"}


def words(text: str) -> list[tuple[str, int]]:
    """(word as compared, offset) for every word: lower case, no apostrophes, numbers written out."""
    out = []
    for m in WORD.finditer(text):
        for s in spoken(m.group()):
            out.append((re.sub(r"(.)\1{2,}", r"\1\1", s), m.start()))
    return out


def alike(a: str, b: str) -> float:
    """0–1: how alike two words sound, judged by their letters (lovin/loving, cause/because)."""
    if a == b:
        return 1.0
    a, b = _SAME.get(a, a), _SAME.get(b, b)
    if a == b:
        return 1.0
    import difflib
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


# --- line breaks ---------------------------------------------------------------------------------------------

_OPENS = {"and", "but", "or", "so", "when", "if", "cause", "because", "that", "till", "until", "while", "where",
          "with", "for", "like", "oh", "in", "on", "to", "i", "im", "ill", "you", "we"}  # often start a sung line
_LEANS = {"the", "a", "an", "my", "your", "his", "her", "our", "their", "of", "to", "and", "im", "i", "youre", "is",
          "are", "was", "at", "in", "on", "for", "with", "its", "this", "every", "no", "so"}  # belong to the next word
_NAMES_FIRST = {"i", "im", "ill", "id", "ive"}  # always written with a capital


def breaks(text: str) -> dict[int, float]:
    """Offsets where a line may be broken (before a word) → how good a place it is; 5 and more: always break."""
    out: dict[int, float] = {}
    toks = [(m.start(), m.group()) for m in re.finditer(r"\S+", text)]
    for (a, before), (b, after) in zip(toks, toks[1:]):
        last, first = _bare(before), _bare(after)
        if not first:
            continue  # a lone dash or note stays with the words before it
        tail = before.rstrip("\"'”’)]")[-1:]
        score = 5.0 if tail and tail in ".!?…" and len(last) > 1 else 2.5 if tail and tail in ",;:—–" else 0.0
        if after.lstrip("\"'“‘([")[:1].isupper() and first not in _NAMES_FIRST:
            score += 2.0  # Whisper starts each sung line with a capital
        if first in _OPENS:
            score += 0.7
        if last in _LEANS and score < 2.0:
            score -= 1.5
        if after[:1] in "([" or before[-1:] in ")]":
            score += 1.5  # backing vocals in brackets
        out[b] = score
    return out


def _bare(word: str) -> str:
    return "".join(c for c in word.lower() if c.isalnum())
