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
