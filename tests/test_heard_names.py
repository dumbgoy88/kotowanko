"""Names from the strongly hinted decode go only where something that sounds like them was heard (invented names)."""
import pytest

from kotowanko.services import heard_names as H

from .conftest import needs_unidic

pytestmark = needs_unidic
NAMES = ["アララタ", "篠ノ目", "シノノメ", "ハル", "ナガラ", "高森"]


def words(text, start=0.0):
    return [{"start": start + i * 0.1, "end": start + i * 0.1 + 0.1, "text": c} for i, c in enumerate(text)]


def run(*pairs, names=NAMES):
    events = [{"text": a, "words": words(a, 10 * i), **({"hinted": {"text": b, "words": words(b, 10 * i)}} if b else {})}
              for i, (a, b) in enumerate(pairs)]
    H.put_names(events, names)
    assert not any("hinted" in e for e in events) and all(e["text"] == "".join(w["text"] for w in e["words"]) for e in events)
    return [e["text"] for e in events]


@pytest.mark.parametrize("plain, hinted, want", [
    ("ねえ、荒田君、聞いて", "ねえ、アララタ、聞いて", "ねえ、アララタ君、聞いて"),  # the title stays though the hints lost it
    ("今日は荒田と会う", "アララタは荒田と会う", "今日は荒田と会う"),  # nothing alike there
    ("歩きながら話す", "歩きナガラ話す", "歩きながら話す"),  # grammar is not a name
    ("春が来た", "ハルが来た", "春が来た"),  # an everyday word …
    ("ねえ、春。", "ねえ、ハル。", "ねえ、ハル。"),  # … unless somebody is called
    ("春ちゃんが来た", "ハルちゃんが来た", "ハルちゃんが来た"),
    ("ハルが来た", "ハルが来たハル", "ハルが来た"),
    ("はい", "", "はい"),
])
def test_only_the_name_and_only_where_it_sounds_alike(plain, hinted, want):
    assert run((plain, hinted)) == [want]


def test_the_name_closest_to_what_was_heard():
    # the hints wrote the full name; only the family name was said
    assert run(("篠原さん", "シノハラハルさん"), names=["シノハラハル", "シノハラ"]) == ["シノハラさん"]


def test_the_same_person_all_through_the_episode():
    twice = ("ねえ、荒田君", "ねえ、アララタ君")
    assert run(twice, twice, ("荒田君はどこ?", ""), ("荒田という町", "")) == [
        "ねえ、アララタ君", "ねえ、アララタ君", "アララタ君はどこ?", "荒田という町"]
    assert run(twice, ("荒田君はどこ?", ""))[1] == "荒田君はどこ?"  # once is not enough


def test_times_stay():
    ev = {"text": "、荒田君", "words": [{"start": 1.0, "end": 1.1, "text": "、荒"}, {"start": 1.4, "end": 1.6, "text": "田君"}],
          "hinted": {"text": "", "words": [{"start": 1.0, "end": 1.6, "text": "アララタ君"}]}}
    assert H.put_names([ev], NAMES) == 1
    assert [(w["text"], w["start"], w["end"]) for w in ev["words"]] == [("、", 1.0, 1.1), ("アララタ", 1.0, 1.6), ("君", 1.4, 1.6)]


def test_without_a_dictionary_nothing_changes(monkeypatch):
    def none(_text):
        raise H.morph.MorphUnavailable("no UniDic")
    monkeypatch.setattr(H.morph, "tokenize", none)
    H._reading.cache_clear()
    assert run(("荒田君", "アララタ君")) == ["荒田君"]
