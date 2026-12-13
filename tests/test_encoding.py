import pytest

from kotowanko.text.encoding import decode_bytes, preview

BASE = "こんにちは。日本語の字幕です。"
FULL = BASE + "〜①髙～ｶﾅ"


@pytest.mark.parametrize("codec,text,detected,confidence", [
    ("utf-8", FULL, "utf-8", "strict"),
    ("utf-8-sig", FULL, "utf-8-sig", "bom"),
    ("utf-16", FULL, "utf-16", "bom"),
    ("cp932", BASE + "①髙～ｶﾅ", "cp932", "strict"),
    ("shift_jis", BASE + "ｶﾅ", "cp932", "strict"),
    ("euc_jp", BASE + "〜ｶﾅ", "euc_jp", "strict"),
    ("iso2022_jp", BASE + "〜", "iso2022_jp", "strict"),
])
def test_detect(codec, text, detected, confidence):
    d = decode_bytes(text.encode(codec))
    assert (d.text, d.encoding, d.confidence) == (text, detected, confidence)


def test_shared_wave_dash_bytes():
    data = (BASE + "〜").encode("shift_jis")
    assert data == (BASE + "～").encode("cp932")
    assert decode_bytes(data).text == BASE + "～"
    assert decode_bytes(data, "shift_jis").text == BASE + "〜"


def test_ambiguous_kana_override():
    # Both strict decoders succeed. A heuristic cannot know which was intended.
    data = "ｱｲ".encode("cp932")
    assert data == "渦".encode("euc_jp")
    d = decode_bytes(data)
    assert d.confidence == "heuristic"
    assert {d.encoding, *d.alternatives} == {"cp932", "euc_jp"}
    for enc, text in [("cp932", "ｱｲ"), ("euc_jp", "渦")]:
        chosen = decode_bytes(data, override=enc)
        assert (chosen.text, chosen.encoding, chosen.confidence) == (text, enc, "override")


def test_preview():
    result = preview(BASE.encode("cp932"), ["cp932", "utf-8"], chars=3)
    assert result == {"cp932": "こんに", "utf-8": "(invalid at byte 0)"}
