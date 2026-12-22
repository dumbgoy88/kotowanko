import pytest

from kotowanko.japanese import morph, names

from .conftest import needs_unidic


@needs_unidic
def test_honorifics_count_occurrences_and_distinct_lines():
    lines = ["ハルくん、ハルくん！", "  ", "ハルくん！"]
    c = names.extract(lines)["ハル"]
    assert (c.kind, c.reading) == ("person", "ハル")
    assert (c.count, c.lines, c.honorific) == (3, 2, 3)
    assert c.examples == [lines[0], lines[2]]
    assert names.classify(c)[0] == "high"


@needs_unidic
def test_common_forms_of_address_and_single_kana():
    assert names.extract(["お母さん", "皆さん", "お客さん", "アくん"]) == {}


@needs_unidic
def test_family_and_given_name():
    # The copula disambiguates 学 from the suffix meaning a field of study.
    line = "平学です。"
    family, given, *_ = morph.tokenize(line)
    assert (family.surface, family.pos3, family.pos4, family.unk) == ("平", "人名", "姓", False)
    assert (given.surface, given.pos3, given.pos4, given.unk) == ("学", "人名", "名", False)
    found = names.extract([line, "大学"])
    for key in ("平学", "平", "学"):
        c = found[key]
        assert (c.kind, c.proper, c.count) == ("person", 1, 1)
    assert found["平学"].reading == family.kana + given.kana
    assert names.count_at_boundaries("大学", "学") == 0
    assert names.count_at_boundaries("平学と大学", "学") == 1


@needs_unidic
def test_unknown_katakana():
    word = "ゾルピャント"
    token, = morph.tokenize(word)
    assert token.unk
    c = names.extract([word] * 3)[word]
    assert (c.unknown, c.reading, c.count) == (3, word, 3)
    assert names.classify(c)[0] == "medium"


@pytest.mark.parametrize("candidate, label", [
    (names.Candidate("平", proper=3, count=3), "high"),
    (names.Candidate("平", proper=2, count=2), "medium"),
    (names.Candidate("平", proper=1, count=1), "low"),
    (names.Candidate("ハル", honorific=1, count=1), "medium"),
    (names.Candidate("猫", honorific=2, count=2), "low"),
    (names.Candidate("猫", honorific=3, count=3), "medium"),
])
def test_heuristic_confidence(candidate, label):
    confidence, reason = names.classify(candidate)
    assert confidence == label
    assert reason


@pytest.mark.parametrize("reading, expected", [
    ("テンノウジ", "Tennoji"), ("ユウキ", "Yuki"), ("ショウ", "Sho"),
    ("シンイチ", "Shinichi"), ("オオノ", "Ono"), ("ハル", "Haru"), ("", ""),
])
def test_subtitle_spelling(reading, expected):
    assert names.romanize_name(reading) == expected


def test_kana_name():
    assert names.is_kana_name("ゆうき")
    assert names.is_kana_name("ジョー")
    assert not names.is_kana_name("陽")
    assert not names.is_kana_name("")


def test_english_spelling_evidence():
    assert names.similarity("Tennōji", "Tennouji") == 1
    assert names.similarity("", "") == 0
    assert names.english_mentions("Haru-kun, Yuki-San!") == ["Haru", "Yuki"]
    assert names.best_mention("Haru", "Haru-kun, wait!") == "Haru"
    bank = names.romanize_name("ドラゴンバンク")
    assert names.best_mention(bank, "Welcome to Dragon Bank.") == "Dragon Bank"
    assert names.best_mention("Haru", "Good morning!") is None


@pytest.mark.parametrize("surface, expected", [
    ("300", True), ("are", True), ("ABC", True), ("エリッ", True), ("ニャッ", True), ("クフフ", True),
    ("ハハ", True), ("クロガネ", False), ("ククル", False), ("森田", False), ("ヒロ", False), ("ヒフミ", False),
])
def test_not_a_name(surface, expected):
    assert names.not_a_name(surface) is expected


def test_suggest_only():
    assert names.suggest_only(names.Candidate("ラヨーグルト", unknown=5, count=5))
    assert not names.suggest_only(names.Candidate("キグ", unknown=5, honorific=1, count=5))
    assert names.suggest_only(names.Candidate("ゴー", proper=5, count=5))
    assert not names.suggest_only(names.Candidate("ミオ", honorific=2, count=2))
    common = names.Candidate("荒野", honorific=21, count=21)
    assert names.suggest_only(common, episodes=1) and not names.suggest_only(common, episodes=2)
    assert not names.suggest_only(names.Candidate("森田", proper=3, honorific=3, count=3))


def test_possessive_is_not_part_of_the_name():
    assert "Sakuragawa" in names.english_mentions("I'm Sakuragawa's Hinaka.")
    assert names.best_mention("Sakuragawa", "Sakuragawa's Hinaka") == "Sakuragawa"
