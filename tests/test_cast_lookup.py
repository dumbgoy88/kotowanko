"""Online cast lookup: offline tests with a fake AniList (no network)."""

import json

import pytest

from kotowanko.japanese.romaji import romaji_to_katakana
from kotowanko.project.store import Project
from kotowanko.services import cast_lookup as CL
from kotowanko.services import glossary as G
from kotowanko.services.importer import import_text
from kotowanko.services.translate import set_manual_translation

from .conftest import needs_unidic

pytestmark = needs_unidic


def char(role, full, native, first, last, alt=()):
    return CL.Character(role, full, native, first, last, list(alt), "https://anilist.co/character/1")


CAST = [
    char("MAIN", "Haru Tennouji", "天王寺陽", "Haru", "Tennouji", ["Haru (ハル)"]),
    char("MAIN", "Manabu Taira", "平学", "Manabu", "Taira", ["Gaku (ガク)"]),
    char("SUPPORTING", "Kirika Kokuryuu", "黒龍キリカ", "Kirika", "Kokuryuu", ["Kirihime (桐姫)"]),
    char("SUPPORTING", "Sakura", "桜", "Sakura", ""),
    char("SUPPORTING", "Ad Man", "広告代理店の男", "", ""),
    char("BACKGROUND", "Idol", "アイドル", "Idol", ""),
    char("BACKGROUND", "BXTV Shachou", "BXTV社長", "", ""),
]


@pytest.mark.parametrize("romaji, kana", [("Kirika", "キリカ"), ("Tennouji", "テンノウジ"), ("Shin'ichi", "シンイチ"),
                                          ("Ippei", "イッペイ"), ("Kemmochi", "ケンモチ"), ("John", None)])
def test_romaji_to_katakana(romaji, kana):
    assert romaji_to_katakana(romaji) == kana


def test_entries_from_cast():
    es = {e.source: e for e in CL.entries_from_cast(CL.Show(1, url="https://anilist.co/anime/1"), CAST)}
    assert es["天王寺陽"].target == "Tennoji Haru" and es["天王寺陽"].enabled  # Japanese order, subtitle spelling
    assert es["ハル"].target == "Haru" and es["ハル"].enabled and es["ハル"].role == "MAIN"
    assert es["ガク"].target == "Gaku" and es["桐姫"].target == "Kirihime"  # nicknames
    assert es["キリカ"].target == "Kirika" and es["黒龍キリカ"].target == "Kokuryu Kirika"
    assert "黒龍キ" not in es and "リカ" not in es  # the split takes the best-matching family name
    assert not es["桜"].enabled and "ordinary word" in es["桜"].reason  # cherry blossom
    assert not es["陽"].enabled
    assert "広告代理店の男" not in es and "アイドル" not in es and "BXTV社長" not in es  # descriptions, extras
    assert all(e.origin == "online" and e.ref for e in es.values())


def test_import_keeps_user_entries_and_survives_rebuild(monkeypatch, tmp_path):
    G.set_entry("Show", "ガク", "Gakkun")
    monkeypatch.setattr(CL, "characters", lambda show_id, max_pages=6: (CL.Show(show_id, "Show"), CAST))
    g, show, n = CL.import_cast("Show", 7)
    assert g.get("ガク").target == "Gakkun" and g.get("ガク").origin == "user"
    assert g.get("ハル").origin == "online" and g.online["id"] == 7
    rebuilt = G.build("Show", [])
    assert rebuilt.get("ハル").origin == "online" and rebuilt.get("ガク").target == "Gakkun"
    # a second lookup replaces the previous online entries
    monkeypatch.setattr(CL, "characters", lambda show_id, max_pages=6: (CL.Show(show_id), CAST[:1]))
    g2, _, _ = CL.import_cast("Show", 8)
    assert g2.get("キリカ") is None and g2.get("ハル") is not None


def test_search_sends_only_the_title(monkeypatch):
    sent = []

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"data": {"Page": {"media": [
                {"id": 5, "title": {"romaji": "Show", "english": "SHOW", "native": "ショー"}, "format": "TV",
                 "seasonYear": 2024, "episodes": 12, "siteUrl": "https://anilist.co/anime/5"}]}}}).encode()

    def fake_urlopen(req, timeout):
        sent.append((req.full_url, json.loads(req.data)))
        return Resp()

    monkeypatch.setattr(CL.urllib.request, "urlopen", fake_urlopen)
    shows = CL.search("Show")
    assert shows[0].id == 5 and "SHOW" in shows[0].label()
    url, body = sent[0]
    assert url == CL.ENDPOINT and body["variables"] == {"search": "Show"}


def test_untrusted_text_is_cleaned():
    assert CL._clean("Haru<|plamo:tag|>") == "Haruplamo:tag"
    assert CL._clean("x" * 500) == ""
    assert CL._clean(None) == ""


def _episode(lines, english=None):
    path = import_text("\n".join(lines), title="ep").project
    with Project.open(path) as p:
        G.set_series(p, "Toggle")
        for seg, en in zip(p.segments(), english or []):
            if en:
                set_manual_translation(p, seg.id, "en", en)
    return path


def test_romanize_kanji_toggle():
    # 一輝 is a dictionary person name used with an honorific; nobody has translated it yet
    path = _episode(["一輝さん", "一輝さん、待って", "一輝さんは？"])
    off = G.build("Toggle", [path])
    assert not off.get("一輝").target and not off.get("一輝").enabled  # default: no guess
    on = G.build("Toggle", [path], romanize_kanji=True)
    e = on.get("一輝")
    assert e.target and e.enabled and "guess" in e.reason
    assert G.load("Toggle").options["romanize_kanji"] is True  # saved per series
    assert G.build("Toggle", [path]).get("一輝").enabled  # stays on without passing it again


def test_romanize_kanji_guess_blocked_when_translator_disagrees():
    # the translator wrote "Gaku" for 岳 in every line: a "Takeshi" reading guess must not be switched on
    path = _episode(["岳さん", "岳さん、行くぞ"], ["Gaku!", "Gaku, let's go."])
    e = G.build("Toggle", [path], romanize_kanji=True).get("岳")
    if e is not None and e.target and not e.english:
        assert not e.enabled and "never wrote it" in e.reason
