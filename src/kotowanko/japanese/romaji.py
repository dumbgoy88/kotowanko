"""Kana → romaji with selectable systems and long-vowel styles.

Pure Python, no morphology dependency: callers pass a list of ``Token``
(surface, kana, pron, pos) — see ``japanese.morph`` for the UniDic source.

Systems
  hepburn              modified Hepburn (default): を→o, ん→n' before vowels/y
  traditional-hepburn  を→wo, ん→m before b/m/p, n- before vowels/y
  kunrei               ISO 3602 Kunrei-shiki: si ti tu hu zi sya …; particles as spoken
  nihon                Nihon-shiki: like Kunrei plus di du dya wo; particles as written (ha he wo)
Long vowels
  macron (ō) · circumflex (ô) · expanded (kana-faithful: ou, uu, ee) · ascii (unmarked: Tokyo)
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

SYSTEMS = ("hepburn", "traditional-hepburn", "kunrei", "nihon")
LONG_STYLES = ("macron", "circumflex", "expanded", "ascii")

# --- base tables (katakana) -------------------------------------------------
_HEP = {
    "ア": "a", "イ": "i", "ウ": "u", "エ": "e", "オ": "o",
    "カ": "ka", "キ": "ki", "ク": "ku", "ケ": "ke", "コ": "ko",
    "サ": "sa", "シ": "shi", "ス": "su", "セ": "se", "ソ": "so",
    "タ": "ta", "チ": "chi", "ツ": "tsu", "テ": "te", "ト": "to",
    "ナ": "na", "ニ": "ni", "ヌ": "nu", "ネ": "ne", "ノ": "no",
    "ハ": "ha", "ヒ": "hi", "フ": "fu", "ヘ": "he", "ホ": "ho",
    "マ": "ma", "ミ": "mi", "ム": "mu", "メ": "me", "モ": "mo",
    "ヤ": "ya", "ユ": "yu", "ヨ": "yo",
    "ラ": "ra", "リ": "ri", "ル": "ru", "レ": "re", "ロ": "ro",
    "ワ": "wa", "ヰ": "i", "ヱ": "e", "ヲ": "o", "ン": "n",
    "ガ": "ga", "ギ": "gi", "グ": "gu", "ゲ": "ge", "ゴ": "go",
    "ザ": "za", "ジ": "ji", "ズ": "zu", "ゼ": "ze", "ゾ": "zo",
    "ダ": "da", "ヂ": "ji", "ヅ": "zu", "デ": "de", "ド": "do",
    "バ": "ba", "ビ": "bi", "ブ": "bu", "ベ": "be", "ボ": "bo",
    "パ": "pa", "ピ": "pi", "プ": "pu", "ペ": "pe", "ポ": "po",
    "ヴ": "vu", "ァ": "a", "ィ": "i", "ゥ": "u", "ェ": "e", "ォ": "o",
    "ャ": "ya", "ュ": "yu", "ョ": "yo", "ヮ": "wa", "ヵ": "ka", "ヶ": "ke",
}
_YOON_HEP = {"キ": "ky", "ギ": "gy", "シ": "sh", "ジ": "j", "チ": "ch", "ヂ": "j", "ニ": "ny", "ヒ": "hy",
             "ビ": "by", "ピ": "py", "ミ": "my", "リ": "ry"}
_YOON_KUN = {"キ": "ky", "ギ": "gy", "シ": "sy", "ジ": "zy", "チ": "ty", "ヂ": "zy", "ニ": "ny", "ヒ": "hy",
             "ビ": "by", "ピ": "py", "ミ": "my", "リ": "ry"}
# loanword digraphs (katakana + small vowel)
_EXT = {
    "ティ": "ti", "ディ": "di", "トゥ": "tu", "ドゥ": "du", "デュ": "dyu", "テュ": "tyu",
    "ファ": "fa", "フィ": "fi", "フェ": "fe", "フォ": "fo", "フュ": "fyu",
    "ウィ": "wi", "ウェ": "we", "ウォ": "wo", "ヴァ": "va", "ヴィ": "vi", "ヴェ": "ve", "ヴォ": "vo",
    "シェ": "she", "ジェ": "je", "チェ": "che", "ツァ": "tsa", "ツィ": "tsi", "ツェ": "tse", "ツォ": "tso",
    "イェ": "ye", "クァ": "kwa", "グァ": "gwa",
}
_EXT_KUN = {"シェ": "sye", "ジェ": "zye", "チェ": "tye", "ファ": "fa", "フィ": "fi", "フェ": "fe", "フォ": "fo",
            "ティ": "ti", "ディ": "di", "トゥ": "tu", "ドゥ": "du", "ウィ": "wi", "ウェ": "we", "ウォ": "wo",
            "ヴァ": "va", "ヴィ": "vi", "ヴェ": "ve", "ヴォ": "vo", "ツァ": "tsa", "イェ": "ye"}
_KUN_DIFF = {"シ": "si", "チ": "ti", "ツ": "tu", "フ": "hu", "ジ": "zi", "ヂ": "zi", "ヅ": "zu"}
_NIH_DIFF = {"シ": "si", "チ": "ti", "ツ": "tu", "フ": "hu", "ジ": "zi", "ヂ": "di", "ヅ": "du", "ヲ": "wo",
             "ヰ": "wi", "ヱ": "we"}
_SMALL_Y = {"ャ": "a", "ュ": "u", "ョ": "o"}
_VOWELS = "aeiou"
_MACRON = {"a": "ā", "i": "ī", "u": "ū", "e": "ē", "o": "ō"}
_CIRC = {"a": "â", "i": "î", "u": "û", "e": "ê", "o": "ô"}
PUNCT = {"、": ",", "。": ".", "，": ",", "．": ".", "！": "!", "？": "?", "「": "“", "」": "”", "『": "“",
         "』": "”", "（": "(", "）": ")", "…": "...", "‥": "..", "・": " ", "〜": "~", "～": "~", "：": ":",
         "；": ";", "―": "—", "ー": "-", "　": " ", "＆": "&", "“": "“", "”": "”"}
HONORIFICS = {"さん", "くん", "君", "ちゃん", "様", "さま", "殿", "どの", "先輩", "せんぱい", "氏", "たん", "っち",
              "先生", "せんせい", "姫"}


def to_katakana(text: str) -> str:
    return "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in text)


def to_hiragana(text: str) -> str:
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in text)


def is_kana(text: str) -> bool:
    return bool(text) and all(("ぁ" <= c <= "ゖ") or ("ァ" <= c <= "ヺ") or c in "ーゝゞヽヾ" for c in text)


@dataclass
class Token:
    surface: str
    kana: str  # orthographic reading in katakana ("" if unknown)
    pron: str = ""  # pronunciation (UniDic pron) — marks long vowels with ー, particles as spoken
    pos1: str = ""
    pos2: str = ""
    lemma: str = ""
    override: str | None = None  # user reading override (kana)
    offset: int = -1  # character offset of the surface in its line
    cform: str = ""  # UniDic conjugation form, e.g. 連体形-一般 (attributive) / 終止形-一般 (final)
    pos3: str = ""  # e.g. 人名 / 地名 under 固有名詞
    pos4: str = ""  # e.g. 姓 / 名
    unk: bool = False  # not in the dictionary (reading unknown)

    @property
    def reading(self) -> str:
        return to_katakana(self.override) if self.override else self.kana


@dataclass
class Options:
    system: str = "hepburn"
    long_vowels: str = "macron"
    capitalize: bool = True
    hyphenate_honorifics: bool = True


def _mora_table(system: str) -> tuple[dict, dict]:
    base = dict(_HEP)
    yoon = dict(_YOON_HEP)
    if system == "kunrei":
        base.update(_KUN_DIFF)
        yoon = dict(_YOON_KUN)
    elif system == "nihon":
        base.update(_NIH_DIFF)
        yoon = dict(_YOON_KUN)
        yoon["ヂ"] = "dy"
    elif system == "traditional-hepburn":
        base["ヲ"] = "wo"
    return base, yoon


@dataclass
class _Mora:
    roman: str
    kana: str
    long_mark: str | None = None  # vowel letter to lengthen previous mora with, from pron alignment


def _moras(kana: str, pron: str, system: str, particle: bool) -> list[_Mora]:
    """Split a token's reading into moras with romaji; detect long vowels via pron."""
    base, yoon = _mora_table(system)
    aligned = len(pron) == len(kana) and pron not in ("", "*")
    out: list[_Mora] = []
    i = 0
    while i < len(kana):
        ch = kana[i]
        nxt = kana[i + 1] if i + 1 < len(kana) else ""
        ext = _EXT if system in ("hepburn", "traditional-hepburn") else _EXT_KUN
        if ch + nxt in ext:
            out.append(_Mora(ext[ch + nxt], ch + nxt))
            i += 2
            continue
        if nxt in _SMALL_Y and ch in yoon:
            out.append(_Mora(yoon[ch] + _SMALL_Y[nxt], ch + nxt))
            i += 2
            continue
        if ch == "ッ":
            out.append(_Mora("", "ッ"))
            i += 1
            continue
        if ch == "ー":  # long vowel written in the kana itself (loanwords)
            out.append(_Mora("", "ー", long_mark="kana"))
            i += 1
            continue
        if ch in base:
            roman = base[ch]
            # こんにちは/こんばんは: written ハ, pronounced ワ (UniDic pron) — not in strict Nihon-shiki
            if aligned and ch == "ハ" and pron[i] == "ワ" and system != "nihon":
                roman = "wa"
            m = _Mora(roman, ch)
            if aligned and pron[i] == "ー" and out and out[-1].roman:
                m.long_mark = "pron"
            out.append(m)
        else:
            out.append(_Mora(ch, ch))  # unknown char: keep
        i += 1
    if particle and len(kana) == 1:
        sp = {"ハ": "wa", "ヘ": "e", "ヲ": "o"}
        if system == "nihon":
            sp = {"ハ": "ha", "ヘ": "he", "ヲ": "wo"}
        elif system == "traditional-hepburn":
            sp = {"ハ": "wa", "ヘ": "e", "ヲ": "wo"}
        if kana in sp:
            out = [_Mora(sp[kana], kana)]
    return out


def _last_vowel(s: str) -> str | None:
    for c in reversed(s):
        base = unicodedata.normalize("NFD", c)[0].lower()
        if base in _VOWELS:
            return base
        if c.isalpha():
            return None
    return None


def _lengthen(prev: str, style: str, system: str) -> str:
    v = _last_vowel(prev)
    if not v:
        return prev
    idx = max(i for i, c in enumerate(prev) if unicodedata.normalize("NFD", c)[0].lower() == v)
    if style == "ascii":
        return prev
    if style == "expanded":
        return prev + v
    table = _CIRC if style == "circumflex" else _MACRON
    return prev[:idx] + table[v] + prev[idx + 1:]


def _romanize_moras(moras: list[_Mora], opt: Options) -> list[str]:
    """Apply long vowels per mora; returns romaji pieces aligned to moras ('' for absorbed moras)."""
    pieces: list[str] = []
    for i, m in enumerate(moras):
        if m.long_mark and pieces:
            j = len(pieces) - 1
            while j >= 0 and not pieces[j]:
                j -= 1
            prev = pieces[j] if j >= 0 else ""
            pv = _last_vowel(prev)
            if m.long_mark == "kana":
                if pv:
                    pieces[j] = _lengthen(prev, opt.long_vowels, opt.system)
                    if opt.long_vowels == "expanded":
                        pieces[j] = prev + pv
                pieces.append("")
                continue
            cur = m.roman  # vowel letter as written in kana
            # Hepburn convention: ei and ii stay spelled out; ou/oo/uu/aa/ee are long
            if (pv, cur) in (("o", "u"), ("o", "o"), ("u", "u"), ("a", "a"), ("e", "e")):
                if opt.long_vowels == "expanded":
                    pieces.append(cur)
                else:
                    pieces[j] = _lengthen(prev, opt.long_vowels, opt.system)
                    pieces.append("")
                continue
        pieces.append(m.roman)
    return pieces


@dataclass
class _Word:
    text: str
    joiner: str  # how to attach to the previous word: " ", "", "-"
    proper: bool = False
    punct: bool = False


def _attaches(tok: Token, prev: Token | None) -> str:
    """Return '' (glue), '-' (hyphen) or ' ' (new word)."""
    if prev is None:
        return " "
    p1 = tok.pos1
    if p1 == "助動詞":  # inflection glues to verbs/adjectives; the copula after nouns stands alone
        return "" if prev.pos1 in ("動詞", "形容詞", "助動詞") else " "
    if p1 == "接尾辞":
        return "-" if tok.surface in HONORIFICS or tok.lemma in HONORIFICS else ""
    if p1 == "助詞" and tok.pos2 == "接続助詞" and prev.pos1 in ("動詞", "形容詞", "助動詞") \
            and tok.surface in ("て", "で", "ば", "たり", "だり", "ちゃ", "じゃ"):
        return ""
    if prev.pos1 == "接頭辞":
        return ""
    if prev.pos1 == "補助記号":
        return " "
    if tok.reading.startswith("ッ"):  # a word cannot start with a geminate: だっけ -> dakke
        return ""
    return " "


def romanize_tokens(tokens: list[Token], opt: Options | None = None) -> str:
    opt = opt or Options()
    if opt.system not in SYSTEMS:
        raise ValueError(f"unknown system {opt.system}; choose {', '.join(SYSTEMS)}")
    if opt.long_vowels not in LONG_STYLES:
        raise ValueError(f"unknown long-vowel style {opt.long_vowels}")
    # 1. per token romaji pieces (gemination resolved later across tokens)
    seq: list[tuple[Token, list[str], list[_Mora]]] = []
    for tok in tokens:
        if tok.pos1 == "補助記号" or (not tok.reading and all(not c.isalnum() for c in tok.surface)):
            seq.append((tok, ["".join(PUNCT.get(c, c) for c in tok.surface)], []))
            continue
        reading = tok.reading
        if not reading or reading == "*":
            if is_kana(tok.surface):
                reading = to_katakana(tok.surface)
            else:  # latin, digits, or unknown kanji: keep as is
                seq.append((tok, [unicodedata.normalize("NFKC", tok.surface)], []))
                continue
        pron = "" if tok.override else tok.pron
        moras = _moras(reading, pron, opt.system, tok.pos1 == "助詞")
        seq.append((tok, _romanize_moras(moras, opt), moras))
    joins: list[str] = []
    prev_t: Token | None = None
    for tok, pieces, _m in seq:
        punct = tok.pos1 == "補助記号" or not _m
        joins.append(" " if (punct or prev_t is None) else _attaches(tok, prev_t))
        prev_t = None if punct else tok
    # 2. small tsu and syllabic n need the *following* romaji, possibly in the next token
    flat: list[tuple[int, int]] = []  # (token index, piece index) of every piece
    for ti, (_t, pieces, _m) in enumerate(seq):
        for pi in range(len(pieces)):
            flat.append((ti, pi))

    def piece(ti, pi):
        return seq[ti][1][pi]

    def next_piece(k, same_word=False):
        ti0 = flat[k][0]
        for kk in range(k + 1, len(flat)):
            ti, pi = flat[kk]
            if same_word and ti != ti0 and any(joins[x] == " " for x in range(ti0 + 1, ti + 1)):
                return ""  # next sound belongs to another word: no apostrophe needed
            p = piece(ti, pi)
            if p:
                return p
        return ""

    for k, (ti, pi) in enumerate(flat):
        moras = seq[ti][2]
        if not moras or pi >= len(moras):
            continue
        m = moras[pi]
        if m.kana == "ッ":
            nx = next_piece(k, same_word=True)  # あっ待って -> "A matte", not "Am matte"
            if nx and nx[0].isalpha() and nx[0].lower() not in _VOWELS + "n":
                if nx.startswith("ch") and opt.system in ("hepburn", "traditional-hepburn"):
                    seq[ti][1][pi] = "t"
                else:
                    seq[ti][1][pi] = nx[0].lower()
            else:
                seq[ti][1][pi] = ""  # final っ (glottal stop): unwritten
        elif m.kana == "ン":
            nx = next_piece(k, same_word=True)
            first = nx[:1].lower()
            if first and unicodedata.normalize("NFD", first)[0] in _VOWELS + "y":
                seq[ti][1][pi] = "n-" if opt.system == "traditional-hepburn" else "n'"
            elif first in ("b", "m", "p") and opt.system == "traditional-hepburn":
                seq[ti][1][pi] = "m"
    # 3. words, spacing, punctuation and capitalisation
    words: list[_Word] = []
    prev_tok: Token | None = None
    for tok, pieces, _m in seq:
        text = "".join(pieces)
        if not text:
            continue
        is_p = tok.pos1 == "補助記号" or all(not c.isalnum() for c in text)
        if is_p:
            words.append(_Word(text, "", punct=True))
            prev_tok = None if text.strip() in ("“", "(") else tok
            continue
        j = _attaches(tok, prev_tok)
        if not opt.hyphenate_honorifics and j == "-":
            j = ""
        words.append(_Word(text, j, proper=tok.pos2 == "固有名詞"))
        prev_tok = tok
    out = ""
    sentence_start = True
    for w in words:
        t = w.text
        if w.punct:
            if t in ("“", "(") or t.startswith("“"):
                out += (" " if out and not out.endswith((" ", "“", "(")) else "") + t
            else:
                out = out.rstrip() + t
            if t.strip() and t.strip()[-1] in ".!?":
                sentence_start = True
            elif t.strip() in ("”", ")"):
                sentence_start = False  # 「いいの？」って… continues the sentence
            continue
        if opt.capitalize and (sentence_start or w.proper):
            t = t[:1].upper() + t[1:]
        sentence_start = False
        if not out or out.endswith(("“", "(", " ")):
            out += t
        elif w.joiner == " ":
            out += " " + t
        else:
            out += w.joiner + t
    out = out.replace(" ,", ",").replace("  ", " ")
    # space after sentence punctuation when the next word follows directly
    fixed = []
    for i, c in enumerate(out):
        fixed.append(c)
        if c in ",.!?" and i + 1 < len(out) and out[i + 1].isalpha():
            fixed.append(" ")
    return "".join(fixed).strip()


def kana_line(tokens: list[Token], script: str = "hiragana", spaced: bool = False) -> str:
    parts = []
    for t in tokens:
        r = t.reading if t.reading and t.reading != "*" else t.surface
        if t.pos1 == "補助記号":
            r = t.surface
        parts.append(r)
    joined = (" " if spaced else "").join(parts)
    return to_hiragana(joined) if script == "hiragana" else to_katakana(joined)


def furigana(tokens: list[Token]) -> list[tuple[str, str | None]]:
    """(surface, hiragana reading or None) — reading only where the surface has kanji."""
    out = []
    for t in tokens:
        has_kanji = any("一" <= c <= "鿿" or c in "々〆ヶ" for c in t.surface)
        r = to_hiragana(t.reading) if (has_kanji and t.reading and t.reading != "*") else None
        out.append((t.surface, r))
    return out


# --- romaji → katakana (for names from online sources, e.g. "Kirika" → キリカ) ------------------

_R2K = {
    "kya": "キャ", "kyu": "キュ", "kyo": "キョ", "gya": "ギャ", "gyu": "ギュ", "gyo": "ギョ",
    "sha": "シャ", "shu": "シュ", "sho": "ショ", "she": "シェ", "shi": "シ",
    "ja": "ジャ", "ju": "ジュ", "jo": "ジョ", "je": "ジェ", "ji": "ジ", "jya": "ジャ", "jyu": "ジュ", "jyo": "ジョ",
    "cha": "チャ", "chu": "チュ", "cho": "チョ", "che": "チェ", "chi": "チ",
    "nya": "ニャ", "nyu": "ニュ", "nyo": "ニョ", "hya": "ヒャ", "hyu": "ヒュ", "hyo": "ヒョ",
    "bya": "ビャ", "byu": "ビュ", "byo": "ビョ", "pya": "ピャ", "pyu": "ピュ", "pyo": "ピョ",
    "mya": "ミャ", "myu": "ミュ", "myo": "ミョ", "rya": "リャ", "ryu": "リュ", "ryo": "リョ",
    "tsu": "ツ", "dzu": "ヅ", "fu": "フ", "fa": "ファ", "fi": "フィ", "fe": "フェ", "fo": "フォ",
    "ti": "ティ", "di": "ディ", "tu": "トゥ", "du": "ドゥ", "wi": "ウィ", "we": "ウェ", "wo": "ヲ", "va": "ヴァ",
    "vi": "ヴィ", "vu": "ヴ", "ve": "ヴェ", "vo": "ヴォ",
}
for _c, _row in (("", "アイウエオ"), ("k", "カキクケコ"), ("g", "ガギグゲゴ"), ("s", "サ?スセソ"), ("z", "ザジズゼゾ"),
                 ("t", "タ?テト"), ("d", "ダ?デド"), ("n", "ナニヌネノ"), ("h", "ハヒ?ヘホ"), ("b", "バビブベボ"),
                 ("p", "パピプペポ"), ("m", "マミムメモ"), ("y", "ヤ?ユ?ヨ"), ("r", "ラリルレロ"), ("w", "ワ???")):
    _vowels = "aiueo" if _c != "t" and _c != "d" else "aeo"
    _chars = [ch for ch in _row if ch != "?"] if _c in ("t", "d") else list(_row)
    for _v, _k in zip(_vowels, _chars):
        if _k != "?":
            _R2K.setdefault(_c + _v, _k)
_R2K.update({"ta": "タ", "te": "テ", "to": "ト", "da": "ダ", "de": "デ", "do": "ド"})
_MACRONS = {"ā": "aa", "ī": "ii", "ū": "uu", "ē": "ee", "ō": "ou", "â": "aa", "î": "ii", "û": "uu", "ê": "ee", "ô": "ou"}


def romaji_to_katakana(text: str) -> str | None:
    """Hepburn (or close) romaji → katakana; None when it cannot be read as Japanese.

    "Kirika" → キリカ, "Tennouji" → テンノウジ, "Kazuki" → カズキ, "Shin'ichi" → シンイチ, "Ippei" → イッペイ.
    """
    s = "".join(_MACRONS.get(c, c) for c in text.strip().lower())
    s = s.replace("'", "'").replace("-", "")
    out, i = [], 0
    while i < len(s):
        c = s[i]
        if c == "'":
            i += 1
            continue
        if c == "n" and (i + 1 == len(s) or s[i + 1] not in "aiueoy" or s[i + 1:i + 2] == "'"):
            out.append("ン")
            i += 1
            continue
        if c == "m" and i + 1 < len(s) and s[i + 1] in "bmp":  # Hepburn "Kemmochi", "Sampei"
            out.append("ン")
            i += 1
            continue
        if i + 1 < len(s) and c == s[i + 1] and c not in "aiueon":  # double consonant → ッ
            out.append("ッ")
            i += 1
            continue
        if c == "t" and s[i + 1:i + 3] == "ch":  # "Hatchi"
            out.append("ッ")
            i += 1
            continue
        for n in (3, 2, 1):
            k = _R2K.get(s[i:i + n])
            if k:
                out.append(k)
                i += n
                break
        else:
            return None
    return "".join(out) or None
