"""The series' names in what Haas heard: a second decode with strong hints says which name and when, the first one
(without hints) says what was there. Only the name is taken, only where something that sounds like it was heard, and
the rest of the line stays as heard. Strong hints alone ruin the words around a name; gentle ones are ignored."""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache

from ..japanese import morph
from ..japanese.names import HONORIFICS, TITLES, romanize_name
from ..japanese.romaji import to_katakana

STRENGTH = 5.0  # Haas's own default is 1.25-2; with this check, of 185 spoken names 2.0 got 12 more right, 5.0 26
ALIKE_TITLED = 0.6  # before さん, 君, 会長: that somebody is named there is certain
ALIKE_SHORT = 0.7  # … a name of up to three kana: せいご is not シガ
ALIKE = 0.8
WINDOW = 1.0  # seconds between the two decodes' times of the same word
_AFTER = HONORIFICS | TITLES | {"ちん", "兄", "姉"}
_CLOSED = {"助動詞", "副詞", "代名詞", "接続詞", "動詞", "形容詞", "連体詞"}
_NEAR = {frozenset(x) for x in ("kg", "td", "sz", "hb", "hp", "bp", "rn", "rd", "nm", "sj", "jz", "tc", "ck", "mb",
                               "hw")}


@lru_cache(4096)
def _reading(text: str) -> str:
    return "".join(to_katakana(t.reading or t.surface) for t in morph.tokenize(text))


@lru_cache(65536)
def alike(a: str, b: str) -> float:
    """How alike two readings sound, 0-1: edits between their romaji, neighbouring consonants (k, g) counting less."""
    a, b = (romanize_name(x).lower().replace("ou", "o").replace("uu", "u").replace("sh", "s").replace("ch", "c")
            .replace("ts", "c") for x in (a, b))
    if not a or not b:
        return 0.0
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            swap = 0 if x == y else 0.4 if frozenset((x, y)) in _NEAR else 1
            new.append(min(row[j] + 1, new[-1] + 1, row[j - 1] + swap))
        row = new
    return 1 - row[-1] / max(len(a), len(b))


def _katakana(text: str) -> bool:
    return all("ァ" <= c <= "ー" for c in text)


def _find(text: str, names: list[str]) -> list[tuple[int, str]]:
    """Names in ``text`` (longest first), a katakana one never inside a longer katakana word."""
    out, i = [], 0
    while i < len(text):
        for n in names:
            end = i + len(n)
            if text.startswith(n, i) and not (_katakana(n) and ((i and _katakana(text[i - 1]))
                                                                or (end < len(text) and _katakana(text[end])))):
                out.append((i, n))
                i = end
                break
        else:
            i += 1
    return out


def _replace(words: list[dict], start: int, end: int, name: str) -> list[dict]:
    """``name`` for the characters start:end of the words, with their time."""
    out, pos, put = [], 0, None
    for w in words:
        a, b = pos, pos + len(w["text"])
        pos = b
        if b <= start or a >= end:
            out.append(w)
            continue
        if a < start:
            out.append(dict(w, text=w["text"][:start - a]))
        if put is None:
            put = dict(w, text=name)
            out.append(put)
        put["end"] = max(put["end"], w["end"])
        if b > end:
            out.append(dict(w, text=w["text"][end - a:]))
    return out


def _text(words: list[dict]) -> str:
    return "".join(w["text"] for w in words)


def _tokens(text: str) -> list:
    return [t for t in morph.tokenize(text) if t.offset >= 0]


def _doubtful(name: str, score: float, toks: list, alone: bool) -> bool:
    """Without a title after it: grammar is no name (ながら → サガラ), and a short name that sounds exactly like an
    everyday word (春 → ハル) only where it stands alone, as when somebody is called."""
    if toks[-1].pos1 == "助詞" or (len(toks) == 1 and toks[0].pos1 in _CLOSED):
        return True
    everyday = all(not t.unk and t.pos2 != "固有名詞" for t in toks)
    return score > 0.99 and len(_reading(name)) <= 3 and everyday and not alone


def _edits(plain: list[dict], hinted: list[dict], names: list[str]) -> list[tuple[int, int, str, bool]]:
    """(start, end, name, titled) in the characters of ``plain``."""
    text, other = _text(plain), _text(hinted)
    if text == other or not text:
        return []
    at = [w["start"] for w in plain for _ in w["text"]]
    then = [w["start"] for w in hinted for _ in w["text"]]
    toks, there = _tokens(text), _find(text, names)
    out: list[tuple[int, int, str, bool]] = []
    for i, name in _find(other, names):
        want = _reading(name)
        if any(abs(at[k] - then[i]) < WINDOW and _reading(n) == want for k, n in there):
            continue  # heard without help
        best = None
        for x, first in enumerate(toks):
            away = abs(at[first.offset] - then[i])
            if away > WINDOW:
                continue
            heard = ""
            for y in range(x, min(x + 5, len(toks))):
                t = toks[y]
                if t.pos1 == "補助記号" or t.surface in _AFTER:
                    break
                heard += to_katakana(t.reading or t.surface)
                titled = y + 1 < len(toks) and toks[y + 1].surface in _AFTER
                key = (alike(heard, want) + (0.1 if titled else 0), -away)
                if best is None or key > best[0]:
                    best = (key, first.offset, t.offset + len(t.surface), heard, titled, toks[x:y + 1])
        if best is None:
            continue
        _, u, v, heard, titled, span = best
        # the cast name closest to what was heard, not merely the one the hints wrote
        name = max(names, key=lambda n: (alike(heard, _reading(n)), n == name))
        score = alike(heard, _reading(name))
        alone = (u == 0 or not text[u - 1].isalnum()) and (v == len(text) or not text[v].isalnum())
        enough = ALIKE_TITLED if titled and len(_reading(name)) > 3 else ALIKE_SHORT if titled else ALIKE
        if (score < enough
                or any(u < k + len(n) and k < v for k, n in there) or any(u < f and e < v for e, f, *_ in out)
                or (not titled and _doubtful(name, score, span, alone))):
            continue
        out.append((u, v, name, titled))
    return out


def put_names(events: list[dict], names: list[str]) -> int:
    """Write the names into recognition events (``words``, heard without hints; ``hinted``, the words heard with
    them, is removed). Returns how many places changed. Without a dictionary nothing changes."""
    names = sorted(dict.fromkeys(names), key=len, reverse=True)
    changed, seen = 0, defaultdict(Counter)  # misheard word → which name it turned out to be, before a title
    try:
        for ev in events:
            hinted = ev.pop("hinted", None)
            if not hinted or not names:
                continue
            text = _text(ev["words"])
            for u, v, name, titled in sorted(_edits(ev["words"], hinted["words"], names), reverse=True):
                ev["words"] = _replace(ev["words"], u, v, name)
                changed += 1
                if titled:
                    seen[text[u:v]][name] += 1
        # confirmed twice, 荒井くん is the same person all through the episode
        same = {}
        for word, count in seen.items():
            name, n = count.most_common(1)[0]
            if word not in names and n >= 2 and n >= 0.75 * count.total():
                same[word] = name
        for ev in events if same else ():
            text = _text(ev["words"])
            for t in reversed(_tokens(text)):
                word = next((w for w in same if t.surface in _AFTER and text[:t.offset].endswith(w)), None)
                if word:
                    ev["words"] = _replace(ev["words"], t.offset - len(word), t.offset, same[word])
                    changed += 1
    except morph.MorphUnavailable:
        for ev in events:
            ev.pop("hinted", None)
    for ev in events:
        ev["text"] = _text(ev["words"]).strip() if ev.get("words") else ev["text"]
    return changed
