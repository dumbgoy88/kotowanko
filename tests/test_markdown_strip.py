import pytest

from kotowanko.translate.providers import _strip_markdown


@pytest.mark.parametrize("raw, want", [
    ("I'll take you *and* the company", "I'll take you and the company"),
    ("*click-clack-click*", "click-clack-click"),
    ("**Run!**", "Run!"),
    ("__really__ now", "really now"),
    ("snake_case_name", "snake_case_name"),
    ("5 * 3 = 15", "5 * 3 = 15"),
    ("a * b * c", "a * b * c"),
    ("⟦0⟧*Hey*⟦1⟧", "⟦0⟧Hey⟦1⟧"),
])
def test_strip_markdown(raw, want):
    assert _strip_markdown(raw) == want
