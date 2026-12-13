from kotowanko.asr.flags import review_flags


def codes(*a, **k):
    return {f["code"] for f in review_flags(*a, **k)}


def test_flags_are_heuristic_and_catch_common_failures():
    fl = review_flags("ご視聴ありがとうございました", 0, 2, {}, [])
    assert fl and all(f["heuristic"] for f in fl)
    assert "suspect_phrase" in codes("ご視聴ありがとうございました", 0, 2, {}, [])
    assert "loop" in codes("んんんんんんんんんんんん", 0, 3, {}, [])
    assert "loop" in codes("あ", 0, 1, {"compression_ratio": 3.1}, [])
    assert "silence" in codes("はい", 0, 1, {"no_speech_prob": 0.9, "avg_logprob": -1.2}, [])
    assert "language" in codes("This is English text", 0, 3, {}, [])
    assert "density" in codes("あ", 0, 8, {}, [])
    assert "weak_words" in codes("元金で", 0, 1, {}, [{"text": "元金", "prob": 0.1}])


def test_normal_line_not_flagged():
    assert codes("じゃあ高く売れるねそれ", 0, 1.8, {"avg_logprob": -0.2, "no_speech_prob": 0.01,
                                              "compression_ratio": 1.1}, []) == set()
