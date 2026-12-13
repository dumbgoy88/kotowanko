"""fuse_text: replace only acoustic disagreements where the primary model was unsure."""
import pytest

from .conftest import needs_unidic


@needs_unidic
@pytest.mark.parametrize("primary,probs,candidate,want", [
    ("お支払いは元金で", [0.9] * 5 + [0.12, 0.6, 0.9], "お支払いはげ現金で", "お支払いは現金で"),  # mishearing fixed
    ("お支払いは元金で", [0.9] * 8, "お支払いはげ現金で", "お支払いは元金で"),  # primary confident: keep
    ("視覚だった", [0.2, 0.3, 0.9, 0.9, 0.9], "しかくだった", "視覚だった"),  # same sound: spelling variant
    ("なんだてめえ", [0.3] * 6, "なんだてめー", "なんだてめえ"),  # long-vowel notation only
    ("ガクっつったっけ", [0.3] * 8, "がくっつったっけ", "ガクっつったっけ"),  # kana/katakana only
    ("ガク行くぞ", [0.2] * 5, "ク行くぞ", "ガク行くぞ"),  # truncated at window edge
])
def test_fuse_text(primary, probs, candidate, want):
    from kotowanko.services.crosscheck import fuse_text
    assert fuse_text(primary, probs, candidate)[0] == want
