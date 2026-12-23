"""Optional cast lookup (AniList) for the series name glossary.

This is the only place Kotowanko contacts the internet, and only when you say so (the app asks once per series,
before its first recognition, or you start it from Names…): the request
carries the series title you search for (or the AniList id you picked), nothing else — no media,
subtitles, file paths or account data. Results are untrusted text: they are cleaned, length-limited
and only ever used as glossary entries you can review, switch off or override.

AniList covers anime (and manga). Live-action dramas and films are not in it.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from .. import __version__
from . import glossary as G

ENDPOINT = "https://graphql.anilist.co"
HOST = "graphql.anilist.co"
TIMEOUT = 20

_SEARCH = """query ($search: String) { Page(perPage: 8) { media(search: $search, type: ANIME) {
  id title { romaji english native } format seasonYear episodes siteUrl } } }"""
_CHARS = """query ($id: Int, $page: Int) { Media(id: $id, type: ANIME) {
  id title { romaji english native } siteUrl description(asHtml: false) genres
  characters(page: $page, perPage: 50, sort: [ROLE, RELEVANCE]) { pageInfo { hasNextPage }
    edges { role node { siteUrl gender name { full native first last alternative } } } } } }"""


class LookupError_(RuntimeError):
    pass


@dataclass
class Show:
    id: int
    romaji: str = ""
    english: str = ""
    native: str = ""
    format: str = ""
    year: int | None = None
    episodes: int | None = None
    url: str = ""
    description: str = ""  # synopsis, plain text: context for the review pass (services/review.py)
    genres: list = field(default_factory=list)

    def label(self) -> str:
        names = " / ".join(dict.fromkeys(t for t in (self.english, self.romaji, self.native) if t))
        extra = ", ".join(str(x) for x in (self.format, self.year, f"{self.episodes} ep" if self.episodes else None) if x)
        return f"{names} ({extra})" if extra else names


@dataclass
class Character:
    role: str
    full: str = ""
    native: str = ""
    first: str = ""
    last: str = ""
    alternative: list = field(default_factory=list)
    url: str = ""
    gender: str = ""


_CTRL = re.compile(r"[\x00-\x1f\x7f<>|{}\\]")


def _clean(text, limit: int = 40) -> str:
    """Untrusted strings from the internet: no control or markup characters, bounded length."""
    if not isinstance(text, str):
        return ""
    text = _CTRL.sub("", text).strip()
    return text if len(text) <= limit else ""


_TAGS = re.compile(r"<[^>]*>")
_SOURCE_NOTE = re.compile(r"\(\s*Source:[^)]*\)\s*$", re.I)


def _synopsis(text, limit: int = 1200) -> str:
    """Untrusted synopsis: plain text, no markup or control characters, bounded."""
    if not isinstance(text, str):
        return ""
    text = _TAGS.sub(" ", text.replace("<br>", "\n"))
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", text)
    text = _SOURCE_NOTE.sub("", re.sub(r"[ \t]+", " ", text)).strip()
    if len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0] + "…"
    return text


def _post(query: str, variables: dict) -> dict:
    body = json.dumps({"query": query, "variables": variables}).encode()
    req = urllib.request.Request(ENDPOINT, body, {"Content-Type": "application/json", "Accept": "application/json",
                                                  "User-Agent": f"Kotowanko/{__version__}"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            data = json.load(r)
    except urllib.error.HTTPError as exc:
        if exc.code == 429:
            raise LookupError_("AniList asked us to slow down (rate limit); try again in a minute") from exc
        raise LookupError_(f"AniList returned HTTP {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as exc:
        raise LookupError_(f"could not reach AniList: {exc}") from exc
    if data.get("errors"):
        raise LookupError_("AniList: " + "; ".join(str(e.get("message", e)) for e in data["errors"])[:300])
    return data.get("data") or {}


def search(title: str) -> list[Show]:
    """Shows matching ``title`` (the title is the only thing sent)."""
    title = title.strip()
    if not title:
        return []
    media = (_post(_SEARCH, {"search": title}).get("Page") or {}).get("media") or []
    out = []
    for m in media:
        t = m.get("title") or {}
        out.append(Show(int(m["id"]), _clean(t.get("romaji"), 200), _clean(t.get("english"), 200),
                        _clean(t.get("native"), 200), _clean(m.get("format")), m.get("seasonYear"),
                        m.get("episodes"), _clean(m.get("siteUrl"), 200)))
    return out


def characters(show_id: int, max_pages: int = 6) -> tuple[Show, list[Character]]:
    chars: list[Character] = []
    show = Show(int(show_id))
    for page in range(1, max_pages + 1):
        media = _post(_CHARS, {"id": int(show_id), "page": page}).get("Media") or {}
        t = media.get("title") or {}
        show = Show(int(show_id), _clean(t.get("romaji"), 200), _clean(t.get("english"), 200),
                    _clean(t.get("native"), 200), url=_clean(media.get("siteUrl"), 200),
                    description=_synopsis(media.get("description")),
                    genres=[g for g in (_clean(x, 30) for x in media.get("genres") or []) if g][:8])
        conn = media.get("characters") or {}
        for edge in conn.get("edges") or []:
            node = edge.get("node") or {}
            n = node.get("name") or {}
            chars.append(Character(_clean(edge.get("role")), _clean(n.get("full")), _clean(n.get("native")),
                                   _clean(n.get("first")), _clean(n.get("last")),
                                   [a for a in (_clean(x, 60) for x in n.get("alternative") or []) if a],
                                   _clean(node.get("siteUrl"), 200), _clean(node.get("gender"), 20)))
        if not (conn.get("pageInfo") or {}).get("hasNextPage"):
            break
    return show, chars


# --- turning a cast list into glossary entries --------------------------------------------------

_ALT = re.compile(r"^(?P<latin>[^()（）]+?)\s*[（(](?P<native>[^()（）]+)[)）]$")


def _spell(romaji: str) -> str:
    """AniList spelling → the glossary's subtitle style (Tennouji → Tennoji, Kokuryuu → Kokuryu)."""
    from ..japanese.names import romanize_name
    from ..japanese.romaji import romaji_to_katakana
    parts = []
    for word in romaji.split():
        kana = romaji_to_katakana(word)
        parts.append(romanize_name(kana) if kana else word)
    return " ".join(parts)


def _reading(text: str) -> str:
    from ..japanese import morph
    from ..japanese.romaji import is_kana, to_katakana
    out = []
    for t in morph.tokenize(text):
        r = t.kana or (t.surface if is_kana(t.surface) else "")
        if not r:
            return ""
        out.append(to_katakana(r))
    return "".join(out)


def _split_native(native: str, last: str) -> tuple[str, str] | None:
    """黒龍キリカ + "Kokuryuu" → (黒龍, キリカ): the prefix whose reading spells the family name.

    Not before a suffix the analyser attaches to the prefix unless the prefix spells the name exactly:
    帝野太郎 + "Mikadono" split as 帝 (ミカド, close to Mikadono) / 野太郎 and gave a whole family a
    wrong given name; 帝|野 is one name with a suffix, 佐々木|暦 (exact) is a real split."""
    from ..japanese import morph
    from ..japanese.names import romanize_name, similarity
    from ..japanese.romaji import romaji_to_katakana
    want = romaji_to_katakana(last) if last else None
    if not want or len(native) < 2:
        return None
    target = romanize_name(want)
    from ..japanese.romaji import is_kana, to_katakana
    try:
        toks = morph.tokenize(native)
    except morph.MorphUnavailable:
        toks = []
    suffix_at = {t.offset for t in toks if t.pos1 == "接尾辞" and t.offset >= 0}
    # at a word boundary, the readings the words have in the whole name: 下 is シタ in 縁ノ下ハナ, モト alone
    in_context, acc = {}, ""
    for t in toks:
        r = t.kana or (t.surface if is_kana(t.surface) else "")
        if t.offset < 0 or acc is None or not r:
            acc = None
            continue
        acc += to_katakana(r)
        in_context[t.offset + len(t.surface)] = acc
    best, best_score = None, 0.85
    for k in range(1, len(native)):
        if native[k] in "々ゝゞヽヾー":  # never split before an iteration mark or long-vowel sign
            continue
        # either reading may be the name's: 縁ノ下 needs the context (シタ), others the word alone
        score = max((similarity(romanize_name(r), target) for r in (in_context.get(k), _reading(native[:k])) if r),
                    default=0.0)
        if k in suffix_at and score < 0.95:
            continue
        if score > best_score:  # best match wins; on a tie the shorter prefix stays
            best, best_score = (native[:k], native[k:]), score
    return best


def _given_first(c: Character) -> list[str]:
    """ロイ・ハートマン / Roy Hartmann: a foreign name is said given name first. Its pieces, or [] for the
    Japanese order (テンノウジ ハル / Haru Tennouji): the first piece must sound more like the given name."""
    from ..japanese.names import romanize_name, similarity
    parts = [x for x in re.split(r"[\s・･＝=]+", c.native) if x]
    if len(parts) < 2 or not (c.first and c.last) or not re.fullmatch(r"[ァ-ヺー]+", parts[0]):
        return []
    heard = romanize_name(parts[0]).lower()
    first, last = (similarity(heard, x.split()[0].lower()) for x in (c.first, c.last))
    return parts if first > last else []


_KANJI = re.compile(r"[㐀-鿿々]")


def is_hiragana(text: str) -> bool:
    return bool(text) and all("ぁ" <= ch <= "ゖ" or ch == "ー" for ch in text)


def _common_word(surface: str) -> bool:
    """Names that are also ordinary words, which a glossary would mistranslate: 桜 (cherry blossom),
    黒龍, トレーナー, ホストクラブ店長. Katakana spellings of Japanese names (ハル, ガク) are not."""
    from ..japanese import morph
    if len(surface) == 1:
        return True
    toks = morph.tokenize(surface)
    if any("-" in (t.lemma or "") for t in toks):  # UniDic loanword lemmas: トレーナー-trainer
        return True
    if len(toks) == 1:  # the whole name is one ordinary dictionary word: 桜, 黒龍, わたし (a heroine's "name")
        t = toks[0]
        return not t.unk and t.pos2 != "固有名詞" and (bool(_KANJI.search(surface)) or is_hiragana(surface)
                                                       or t.pos1 == "代名詞")
    return False  # names built from several pieces (桐姫, 斜森) are names


def _description(native: str) -> bool:
    """広告代理店の男 (has a particle), 神社長 / ホストクラブ店長 (ends in a title): a role, not a name."""
    from ..japanese import morph
    from ..japanese.names import TITLES
    toks = morph.tokenize(native.replace(" ", ""))
    # a particle joining two words (代理店|の|男); not a name's last kana read as one (桜川ヒナ|カ, 黒崎か|よ)
    # or a kanji 乃 (綾乃): those dropped main characters
    if any(t.pos1 == "助詞" and is_hiragana(t.surface) and i + 1 < len(toks) and toks[i + 1].pos1 == "名詞"
           for i, t in enumerate(toks)):
        return True
    return len(toks) > 1 and (toks[-1].surface in TITLES or toks[-1].surface in ("店長", "男", "女", "さん"))


_HONORIFIC_SUFFIX = ("先生", "先輩", "さん", "くん", "ちゃん", "さま", "様")
_LATIN_HONORIFIC = re.compile(r"[- ](?:sensei|senpai|san|kun|chan|sama)$", re.I)


def _without_honorific(c: Character) -> Character:
    """田中先生 / "Tanaka-sensei": the cast lists the name with its honorific; dialogue says 田中先生 or 田中."""
    for h in _HONORIFIC_SUFFIX:
        if c.native.endswith(h) and len(c.native) - len(h) >= 2:
            strip = lambda x: _LATIN_HONORIFIC.sub("", x or "")  # noqa: E731
            return Character(c.role, strip(c.full), c.native[:-len(h)], strip(c.first), strip(c.last),
                             c.alternative, c.url, c.gender)
    return c


def _nickname_kana(alt: str) -> str:
    """A Latin nickname as speech recognition would write it (Hoshiken → ホシケン), or "" when it is an
    English word, an ordinary Japanese word (Okashi-chan → オカシ: お菓子) or too short to trust."""
    from ..japanese import morph
    from ..japanese.romaji import romaji_to_katakana
    word = _LATIN_HONORIFIC.sub("", alt.strip())
    if not re.fullmatch(r"[A-Za-z]+", word):
        return ""
    from ..japanese.romaji import to_hiragana
    kana = romaji_to_katakana(word) or ""
    if len(kana) < 3 or kana.endswith(("サマ", "サン", "クン", "チャン", "センセイ", "センパイ")):
        return ""  # Kamisama: a title, not a name
    try:
        toks = morph.tokenize(to_hiragana(kana))
    except morph.MorphUnavailable:
        return ""
    if len(toks) == 1 and not toks[0].unk and toks[0].pos2 != "固有名詞":
        return ""  # one ordinary word in hiragana: おかし
    return kana


def entries_from_cast(show: Show, chars: list[Character]) -> list[G.Entry]:
    from ..japanese.romaji import is_kana, romaji_to_katakana
    out: dict[str, G.Entry] = {}

    gender = ""

    def add(source: str, target: str, why: str, url: str, role: str = "", reading: str = "") -> None:
        source, target = source.replace(" ", "").replace("・", "").strip(), target.strip()
        if not source or not target or source in out or source.isascii():
            return
        risky = _common_word(source)
        out[source] = G.Entry(source=source, target=target, kind="person", confidence="online",
                              reason=f"AniList: {why}" + ("; also an ordinary word, so off until you switch it on"
                                                          if risky else ""),
                              enabled=not risky, origin="online", ref=url or show.url, role=role,
                              reading=source if is_kana(source) else reading, gender=gender)

    for c in chars:
        c = _without_honorific(c)
        if not c.native or re.search(r"[A-Za-z]", c.native) or _description(c.native):
            continue  # "BXTV社長", "広告代理店の男", "神社長": role descriptions, not names
        if c.role not in ("MAIN", "SUPPORTING") and not (c.first and c.last):
            continue  # background extras are listed by description ("Idol", "Trainer")
        role = {"MAIN": "main character", "SUPPORTING": "supporting character"}.get(c.role, "character")
        gender = c.gender
        if parts := _given_first(c):
            add(c.native, c.full, f"{c.full} ({role})", c.url, c.role)
            if " " not in c.first:
                add(parts[0], c.first, f"given name of {c.full}", c.url, c.role)
            if " " not in c.last and re.fullmatch(r"[ァ-ヺー]+", parts[-1]):
                add(parts[-1], c.last, f"family name of {c.full}", c.url, c.role)
            continue
        first, last = _spell(c.first) if c.first else "", _spell(c.last) if c.last else ""
        full = " ".join(x for x in (last, first) if x) or _spell(c.full)  # Japanese order, as the dialogue says it
        # AniList's romanised names spell the readings (Hanekawa → ハネカワ), where the dictionary only guesses
        # a kanji name's reading (羽川 → ハガワ)
        kl = romaji_to_katakana(c.last) if c.last else None
        kf = romaji_to_katakana(c.first) if c.first else None
        whole = (kl or "") + (kf or "") if (kl or kf) and (bool(kl) == bool(c.last)) and (bool(kf) == bool(c.first)) else ""
        add(c.native, full, f"{c.full} ({role})", c.url, c.role, whole)
        split = _split_native(c.native.replace(" ", ""), c.last) if c.last and c.first else None
        if split:
            add(split[0], last, f"family name of {c.full}", c.url, c.role, kl or "")
            add(split[1], first, f"given name of {c.full}", c.url, c.role, kf or "")
        # as speech recognition often writes names: in katakana (the forms measured as hotwords)
        if kf:
            add(kf, first, f"given name of {c.full}, as speech recognition writes it", c.url, c.role)
        if kl and c.first:
            add(kl, last, f"family name of {c.full}, as speech recognition writes it", c.url, c.role)
        for alt in c.alternative:
            m = _ALT.match(alt)
            if m and not m.group("native").isascii():
                nick = m.group("native").replace(" ", "")
                if len(nick) <= 8:  # not an epithet (鉄血にして熱血にして…)
                    # no role: a nickname is never a recognition hotword (only full cast names were measured)
                    add(nick, _spell(m.group("latin")), f"nickname of {c.full}", c.url)
            elif kana := _nickname_kana(alt):
                # never a recognition hotword (no role): only the full cast names were measured as hotwords
                add(kana, _spell(_LATIN_HONORIFIC.sub("", alt.strip())), f"nickname of {c.full}", c.url)
    return list(out.values())


def fetch_cast(show_id: int) -> tuple[Show, list[G.Entry], int]:
    """The show, its glossary entries and how many characters it lists; nothing is saved."""
    show, chars = characters(show_id)
    return show, entries_from_cast(show, chars), len(chars)


def store_cast(series: str, show: Show, entries: list[G.Entry], listed: int) -> G.Glossary:
    return G.apply_online(series, entries, {"source": "AniList", "id": show.id, "title": show.label(), "url": show.url,
                                            "characters": listed, "description": show.description,
                                            "genres": show.genres})


def import_cast(series: str, show_id: int) -> tuple[G.Glossary, Show, int]:
    show, entries, listed = fetch_cast(show_id)
    return store_cast(series, show, entries, listed), show, len(entries)


# --- asking once per series ---------------------------------------------------------------------

_SEASON = re.compile(r"[\s\-–—]+(?:\(?(?:19|20)\d\d\)?|S\d{1,2}|Season\s*\d{1,2}|第\s*\d+\s*期)\s*$", re.I)


def should_ask(series: str) -> bool:
    """True until the series has a looked-up cast or you said no."""
    if not series or series == "untitled":
        return False
    g = G.load(series)
    return not g.online and g.options.get("cast_lookup") != "no"


def decline(series: str) -> None:
    """Never ask about this series again (Names… still offers the lookup)."""
    G.set_option(series, "cast_lookup", "no")


def search_title(series: str) -> str:
    """The title to suggest for the search: AniList finds nothing for "Show S2" or "Show (2019)"."""
    title = series.strip()
    while (shorter := _SEASON.sub("", title).strip()) and shorter != title:
        title = shorter
    return title
