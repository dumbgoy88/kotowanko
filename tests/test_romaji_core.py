"""Core romaji regressions (lead-owned; Codex extends coverage in test_romaji_*.py)."""
import pytest

from kotowanko.japanese.romaji import Options

from .conftest import needs_unidic


@needs_unidic
@pytest.mark.parametrize("ja,opt,want", [
    ("昨日、学校に行かなかった。", Options(), "Kinō, gakkō ni ikanakatta."),  # brief regression case
    ("僕は本を読む。", Options(), "Boku wa hon o yomu."),
    ("僕は本を読む。", Options("traditional-hepburn"), "Boku wa hon wo yomu."),
    ("僕は本を読む。", Options("nihon"), "Boku ha hon wo yomu."),
    ("東京へ行こう！", Options("kunrei", "circumflex"), "Tôkyô e ikô!"),
    ("思うよ", Options(), "Omou yo"),
    ("新聞を読んだ", Options("traditional-hepburn"), "Shimbun wo yonda"),
    ("原因は何？", Options(), "Gen'in wa nan?"),
    ("抹茶を飲みたい", Options(), "Matcha o nomitai"),
    ("ハル君だっけ", Options(), "Haru-kun dakke"),
    ("先生、お姉さんはコーヒーが好きです。", Options(), "Sensei, onē-san wa kōhī ga suki desu."),
    ("大阪の通りは多い", Options(long_vowels="ascii"), "Osaka no tori wa oi"),
    ("昨日、学校に行かなかった。", Options(long_vowels="expanded"), "Kinou, gakkou ni ikanakatta."),
    ("金曜日に会おう", Options(), "Kin'yōbi ni aō"),
])
def test_romaji_regressions(ja, opt, want):
    from kotowanko.services.romanize import romanize_text
    assert romanize_text(ja, opt) == want


@needs_unidic
@pytest.mark.parametrize("ja,overrides,want", [
    ("こんにちは。", None, "Konnichiwa."),
    ("こんばんは。", None, "Konbanwa."),
    ("あっ待って！", None, "A matte!"),
    ("猫が2匹いる。", None, "Neko ga 2hiki iru."),
    ("二匹", None, "Nihiki"),
    ("三匹", None, "Sanpiki"),
    ("金曜日", {"0:金曜日": "きんようにち"}, "Kin'younichi"),
    ("日が沈む。\n日が沈む。", {"6:日": "にち"}, "Hi ga shizumu.\nNichi ga shizumu."),
    ("行っちゃう", None, "Itchau"),
])
def test_codex_found_regressions(ja, overrides, want):
    from kotowanko.services.romanize import romanize_text
    assert romanize_text(ja, overrides=overrides) == want


def test_negative_override_offset_rejected(tmp_path):
    from kotowanko.project.store import Project
    from kotowanko.services.romanize import set_reading_override

    from .test_store import _seed
    with Project.create(tmp_path / "p.koto") as p:
        ids = _seed(p, 1)
        with pytest.raises(ValueError):
            set_reading_override(p, ids[0], -1, "0", "ぜろ")
