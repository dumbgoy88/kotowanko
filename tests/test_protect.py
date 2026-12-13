import pytest

from kotowanko.translate.protect import protect, restore
from kotowanko.translate.validate import check_batch, check_line


def test_peeled_and_inline_formatting():
    source = r"{\an8}{\b1}前{\i1}中{\i0}\N次\h<i>強</i>後{\b0}{\r}"
    p = protect(source)
    assert (p.prefix, p.suffix) == (r"{\an8}{\b1}", r"{\b0}{\r}")
    assert p.has_inline
    assert p.tokens == [r"{\i1}", r"{\i0}", r"\N", r"\h", "<i>", "</i>"]
    assert p.body == "前⟦0⟧中⟦1⟧ ⟦2⟧ 次⟦3⟧⟦4⟧強⟦5⟧後"
    assert restore(p, p.body) == (source, [])


def test_tags_only():
    tags = r"{\an8}<i></i>{\r}"
    p = protect(tags)
    assert not p.body and not p.has_inline
    assert restore(p, "") == (tags, [])


@pytest.mark.parametrize("br", [r"\N", r"\n"])
def test_break_spacing(br):
    p = protect("前" + br + "後")
    assert restore(p, "  before \t ⟦0⟧   after  ") == ("before" + br + "after", [])


@pytest.mark.parametrize("text,problem", [
    ("hello", r"lost formatting tokens: \h"),
    ("a⟦0⟧b⟦0⟧", "duplicated or invented"),
    ("a⟦0⟧b⟦9⟧", "duplicated or invented"),
])
def test_bad_placeholders(text, problem):
    _, problems = restore(protect(r"前\h後"), text)
    assert any(problem in issue for issue in problems)


@pytest.mark.parametrize("output,issues", [
    ("Hello", []), (" \t", ["blank"]), ("こんにちは", ["identical", "mostly Japanese"]),
    ("日本語 OK", ["mostly Japanese"]), ("go " * 6, ["loop"]),
    ("Hello <|plamo:tag|>", ["control text"]), ("</s>", ["control text"]),
])
def test_check_line(output, issues):
    problems = check_line("こんにちは", output)
    assert len(problems) == len(issues)
    for issue in issues:
        assert any(issue in p for p in problems)


@pytest.mark.parametrize("rows,ok,changes", [
    ([("a", "A"), ("b", "B")], ["a", "b"], {}),
    ([("b", "B")], ["b"], {"missing": ["a"]}),
    ([("a", "A"), ("a", "A"), ("b", "B")], ["b"], {"duplicate": ["a"]}),
    ([("a", "A"), ("b", "B"), ("x", "X")], ["a", "b"], {"invented": ["x"]}),
    ([("b", "B"), ("a", "A")], ["a", "b"], {"reordered": True}),
    ([("a", " "), ("b", "B")], ["b"], {"blank": ["a"]}),
    ([("", "A"), ("b", "B")], ["b"], {"missing": ["a"], "invented": [""]}),
])
def test_check_batch(rows, ok, changes):
    assert check_batch(["a", "b"], rows) == {
        "ok": ok, "missing": [], "duplicate": [], "invented": [],
        "reordered": False, "blank": [], **changes,
    }
