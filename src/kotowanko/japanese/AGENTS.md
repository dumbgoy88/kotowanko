# Japanese text

`morph.py` (fugashi + full UniDic 3.1: tokens, readings, pronunciations), `romaji.py` (Hepburn variants,
Kunrei, Nihon-shiki, kana), `dictionary.py` (offline JMdict/KANJIDIC2/JMnedict SQLite index), `names.py`
(name candidates, heuristic confidence), `idioms.py` (notes for the review pass), `numbers.py` (digits read
aloud: 20 → ニジュウ, 3つ → ミッツ).

## Rules and lessons
- UniDic and the dictionary are optional installs (`kotowanko models get-unidic`, `kotowanko dict install`);
  code must say what is missing, not crash. Tests that need UniDic use the `needs_unidic` marker.
- Regression case: 昨日、学校に行かなかった。 → `Kinō, gakkō ni ikanakatta.`
- `morph.tokenize` tokenizes each chunk between ASCII spaces on its own: MeCab otherwise joins words across a
  space (ホラ 蓋 → 法螺貝 "horagai"). A full-width space stays a token.
- Particles は/へ/を read as wa/e/o from UniDic's pronunciation (`pron`), not the spelling.
- Romanising kanji names is off by default (saved per series); a written proper name must survive export
  (an Anki bug once replaced it with a kana lemma).

## Tests
`test_romaji_core`, `test_romaji_systems`, `test_numbers`, `test_dictionary`, `test_names`, `test_idioms`,
`test_unidic_install`, `test_encoding` (text/ encodings: UTF-8/16, CP932, EUC-JP, ISO-2022-JP).
