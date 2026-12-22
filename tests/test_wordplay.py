"""Wordplay notes with a tiny synthetic dictionary (UniDic from the suite, read-only)."""
from types import SimpleNamespace

import pytest

from kotowanko.japanese import dictionary, idioms
from kotowanko.services import wordplay

from .conftest import needs_unidic

pytestmark = needs_unidic

TABLE = [("目に入れても痛くない", "dote on someone", False), ("お鉢が回る", "one's turn comes", False),
         ("早起きは三文の徳", "the early bird gets the worm", False), ("人畜無害", "harmless", True)]


@pytest.fixture(autouse=True)
def tiny_dictionary(monkeypatch):
    by_kanji = {}
    for n, (k, _g, _y) in enumerate(TABLE):
        for ch in set(wordplay.KANJI.findall(k)):
            by_kanji.setdefault(ch, set()).add(n)
    monkeypatch.setattr(wordplay, "_idioms", lambda: (TABLE, by_kanji))
    homophones = {("至福", "シフク"): ("私服", "plain clothes")}
    monkeypatch.setattr(wordplay, "_homophone", lambda surface, reading: homophones.get((surface, reading)))
    monkeypatch.setattr(dictionary, "lookup", lambda text, limit=20: [
        SimpleNamespace(senses=[SimpleNamespace(glosses=["bliss"])])] if text == "至福" else [])
    # the idiom said as it is, conjugated: what idioms.find reports from the real dictionary
    monkeypatch.setattr(idioms, "find", lambda text, kinds=(): [SimpleNamespace(form="お鉢が回る")]
                        if "お鉢が回って" in text else [])


def test_called_out_pun_and_twisted_proverb():
    lines = ["ここは至福の瞬間ということで", "そのダジャレはともかく", "普通の話", "目に入れてもかわいくない痛い妹なのね"]
    notes = dict(wordplay.find(lines))
    assert notes[0] == "pun: 至福 (bliss) / 私服 (plain clothes), both read シフク"
    assert notes[3].startswith("near 目に入れても痛くない")
    assert set(notes) == {0, 3}


def test_plain_uses_are_not_wordplay():
    lines = ["こっちにお鉢が回ってきた", "やっぱし早起きは三文の得", "今日もおしゃれだね", "目に入れても痛くない"]
    assert wordplay.find(lines) == []


def test_half_of_a_four_character_idiom_said_just_before():
    notes = wordplay.find(["彼は人畜無害だよ", "人畜さんって呼ぼう"])
    assert notes == [(1, "plays on 人畜無害 (harmless), said just before")]
