"""Hand-built moras and dialogue checked against the installed UniDic."""
import re

import pytest

from kotowanko.japanese.romaji import Options, Token, furigana, kana_line, romanize_tokens
from kotowanko.services.romanize import romanize_text

from .conftest import needs_unidic


@pytest.mark.parametrize("system,expected", [
    ("hepburn", "matcha sha cha ja ja ji zu ti fa va she"),
    ("traditional-hepburn", "matcha sha cha ja ja ji zu ti fa va she"),
    ("kunrei", "mattya sya tya zya zya zi zu ti fa va sye"),
    ("nihon", "mattya sya tya zya dya di du ti fa va sye"),
])
def test_mora_tables(system, expected):
    tokens = [Token(k, k) for k in "マッチャ シャ チャ ジャ ヂャ ヂ ヅ ティ ファ ヴァ シェ".split()]
    assert romanize_tokens(tokens, Options(system, capitalize=False)) == expected


def test_final_sokuon():
    assert romanize_tokens([Token("あっ", "アッ")]) == "A"


@pytest.mark.parametrize("system,expected", [
    ("hepburn", "gen'in kon'ya shinbun gunma sanpo hon o hon yomu"),
    ("traditional-hepburn", "gen-in kon-ya shimbun gumma sampo hon wo hon yomu"),
    ("kunrei", "gen'in kon'ya sinbun gunma sanpo hon o hon yomu"),
    ("nihon", "gen'in kon'ya sinbun gunma sanpo hon wo hon yomu"),
])
def test_syllabic_n(system, expected):
    tokens = [Token(k, k) for k in "ゲンイン コンヤ シンブン グンマ サンポ ホン".split()]
    tokens.extend([Token("を", "ヲ", pos1="助詞"), Token("本", "ホン"), Token("読む", "ヨム")])
    assert romanize_tokens(tokens, Options(system, capitalize=False)) == expected


@pytest.mark.parametrize("system,joined", [("hepburn", "shin'an"), ("traditional-hepburn", "shin-an")])
def test_n_before_vowel_across_token_boundary(system, joined):
    opt = Options(system, capitalize=False)
    an = Token("案", "アン")
    assert romanize_tokens([Token("新", "シン", pos1="接頭辞"), an], opt) == joined
    assert romanize_tokens([Token("本", "ホン"), an], opt) == "hon an"


@pytest.mark.parametrize("style,expected", [
    ("macron", "Kōhī Tōkyō"),
    ("circumflex", "Kôhî Tôkyô"),
    ("expanded", "Koohii Toukyou"),
    ("ascii", "Kohi Tokyo"),
])
def test_written_and_pronounced_length(style, expected):
    tokens = [Token("コーヒー", "コーヒー"), Token("東京", "トウキョウ", "トーキョー", "名詞", "固有名詞")]
    assert romanize_tokens(tokens, Options(long_vowels=style)) == expected


@pytest.mark.parametrize("kana,pron,expected", [
    ("コウ", "コー", "kō"), ("オオ", "オー", "ō"), ("クウ", "クー", "kū"),
    ("アア", "アー", "ā"), ("ネエ", "ネー", "nē"), ("セイ", "セー", "sei"),
    ("イイ", "イー", "ii"), ("オモウ", "オモウ", "omou"), ("コウ", "コーイ", "kou"),
])
def test_pron_alignment(kana, pron, expected):
    assert romanize_tokens([Token(kana, kana, pron)], Options(capitalize=False)) == expected


def test_irregular_pronunciation_keeps_spelling():
    assert romanize_tokens([Token("言う", "イウ", "ユー")], Options(capitalize=False)) == "iu"


@pytest.mark.parametrize("system,expected", [
    ("hepburn", "wa e o"), ("traditional-hepburn", "wa e wo"),
    ("kunrei", "wa e o"), ("nihon", "ha he wo"),
])
def test_particles(system, expected):
    tokens = [Token(s, k, p, "助詞") for s, k, p in zip("はへを", "ハヘヲ", "ワエオ")]
    assert romanize_tokens(tokens, Options(system, capitalize=False)) == expected


def test_punctuation_and_sentence_starts():
    yes = Token("はい", "ハイ")

    def mark(s):
        return Token(s, "", pos1="補助記号")

    tokens = [mark("「"), yes, mark("、"), yes, mark("？"), yes, mark("！"), mark("」"),
              mark("…"), yes, mark("。"), yes]
    assert romanize_tokens(tokens) == "“Hai, hai? Hai!”... Hai. Hai"


@pytest.mark.parametrize("hyphen,expected", [(True, "Yā Tanaka-san"), (False, "Yā Tanakasan")])
def test_name_inside_sentence(hyphen, expected):
    tokens = [Token("やあ", "ヤア", "ヤー"), Token("田中", "タナカ", pos2="固有名詞"),
              Token("さん", "サン", pos1="接尾辞")]
    assert romanize_tokens(tokens, Options(hyphenate_honorifics=hyphen)) == expected


def test_unknown_surfaces():
    assert romanize_tokens([Token("謎", "*"), Token("123", ""), Token("iOS", "")]) == "謎 123 iOS"


@pytest.mark.parametrize("options", [Options(system="other"), Options(long_vowels="other")])
def test_bad_options(options):
    with pytest.raises(ValueError):
        romanize_tokens([Token("か", "カ")], options)


def test_kana_and_furigana():
    tokens = [Token("猫", "ネコ"), Token("と", "ト"), Token("イヌ", "イヌ"),
              Token("遊ぶ", "アソブ"), Token("。", "", pos1="補助記号")]
    assert kana_line(tokens, "hiragana") == "ねこといぬあそぶ。"
    assert kana_line(tokens, "katakana") == "ネコトイヌアソブ。"
    assert furigana(tokens) == [("猫", "ねこ"), ("と", None), ("イヌ", None),
                                ("遊ぶ", "あそぶ"), ("。", None)]


@needs_unidic
@pytest.mark.parametrize("ja,expected", [
    ("おはよう。", "Ohayō."),
    ("ありがとう！", "Arigatō!"),
    ("さようなら。", "Sayōnara."),
    ("元気ですか？", "Genki desu ka?"),
    ("猫がいる。", "Neko ga iru."),
    ("犬が好きだ。", "Inu ga suki da."),
    ("水を飲む。", "Mizu o nomu."),
    ("ご飯を食べた。", "Gohan o tabeta."),
    ("駅へ行く。", "Eki e iku."),
    ("本を買った。", "Hon o katta."),
    ("今日は暑いね。", "Kyō wa atsui ne."),
    ("雨が降っている。", "Ame ga futte iru."),
    ("空が青い。", "Sora ga aoi."),
    ("海が見える。", "Umi ga mieru."),
    ("月がきれいだ。", "Tsuki ga kirei da."),
    ("花が咲いた。", "Hana ga saita."),
    ("早く来て！", "Hayaku kite!"),
    ("待って！", "Matte!"),
    ("逃げろ！", "Nigero!"),
    ("危ない！", "Abunai!"),
    ("助けて！", "Tasukete!"),
    ("負けないぞ！", "Makenai zo!"),
    ("絶対に勝つ！", "Zettai ni katsu!"),
    ("君を守る。", "Kimi o mamoru."),
    ("誰だ？", "Dare da?"),
    ("何だと？", "Nan da to?"),
    ("信じてくれ。", "Shinjite kure."),
    ("大丈夫だよ。", "Daijōbu da yo."),
    ("もういいよ。", "Mō ii yo."),
    ("すごいじゃん！", "Sugoi jan!"),
    ("いいじゃん。", "Ii jan."),
    ("食べちゃうよ。", "Tabechau yo."),
    ("行っちゃうの？", "Itchau no?"),
    ("知ってるよ。", "Shitteru yo."),
    ("行かなきゃ。", "Ikanakya."),
    ("急がなきゃ！", "Isoganakya!"),
    ("やった！", "Yatta!"),
    ("頑張れ！", "Ganbare!"),
    ("大好きだよ。", "Daisuki da yo."),
    ("田中さんは先生です。", "Tanaka-san wa sensei desu."),
    ("山田くんが来た。", "Yamada-kun ga kita."),
    ("佐藤さんに会った。", "Satō-san ni atta."),
    ("鈴木さん、元気？", "Suzuki-san, genki?"),
    ("京都へ行く。", "Kyōto e iku."),
    ("大阪に住んでいる。", "Ōsaka ni sunde iru."),
    ("東京は広い。", "Tōkyō wa hiroi."),
    ("北海道は寒い。", "Hokkaidō wa samui."),
    ("コーヒーを飲む。", "Kōhī o nomu."),
    ("ケーキを食べる。", "Kēki o taberu."),
    ("タクシーに乗る。", "Takushī ni noru."),
    ("スーパーへ行く。", "Sūpā e iku."),
    ("パーティーが始まる。", "Pātī ga hajimaru."),
    ("ゲームをしよう。", "Gēmu o shiyō."),
    ("ラーメンを食べたい。", "Rāmen o tabetai."),
    ("テレビを見る。", "Terebi o miru."),
    ("バスが来た。", "Basu ga kita."),
    ("スマホはどこ？", "Sumaho wa doko?"),
    ("電車に乗った。", "Densha ni notta."),
    ("新幹線は速い。", "Shinkansen wa hayai."),
    ("病院へ行った。", "Byōin e itta."),
    ("映画を見よう。", "Eiga o miyō."),
    ("英語を話す。", "Eigo o hanasu."),
    ("数字は123です。", "Sūji wa 123 desu."),
    ("一緒に帰ろう。", "Issho ni kaerō."),
    ("新聞を買う。", "Shinbun o kau."),
    ("金曜日は休みだ。", "Kin'yōbi wa yasumi da."),
    ("今夜は満月だ。", "Kon'ya wa mangetsu da."),
])
def test_hepburn_dialogue(ja, expected):
    assert romanize_text(ja) == expected


@needs_unidic
@pytest.mark.parametrize("ja,pattern", [
    ("私は学生です。", r"Wata(?:ku)?shi wa gakusei desu[.]"),
    ("何してるの？", r"Nani? shiteru no[?]"),
    ("今は3時です。", r"Ima wa 3 ?ji desu[.]"),
    ("100円です。", r"100 ?en desu[.]"),
])
def test_dialogue_variants(ja, pattern):
    # Allow different readings of 私 and 何, and optional spacing before counters.
    assert re.fullmatch(pattern, romanize_text(ja))
