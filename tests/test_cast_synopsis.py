"""Offline synopsis handling for cast imports."""

from kotowanko.services import cast_lookup, glossary


def test_plain_text_synopsis():
    raw = "<i>One</i>   day...<br>Tw\x00o\x1b\x7f. (Source: Publisher)  "
    assert cast_lookup._synopsis(raw) == "One day...\nTwo."
    assert cast_lookup._synopsis(None) == ""


def test_synopsis_limit():
    assert cast_lookup._synopsis("One two three", limit=10) == "One two…"
    assert cast_lookup._synopsis("One two", limit=7) == "One two"


def test_cast_persists_show_context(monkeypatch):
    def post(query, variables):
        assert "description" in query and "genres" in query
        assert variables == {"id": 9, "page": 1}
        return {"Media": {
            "title": {"english": "Show"},
            "description": "<b>Two friends</b> meet again.<br>Years later. (Source: Studio)",
            "genres": ["Drama", "Comedy"],
            "characters": {"edges": [], "pageInfo": {"hasNextPage": False}},
        }}

    monkeypatch.setattr(cast_lookup, "_post", post)
    cast_lookup.import_cast("Series", 9)
    online = glossary.load("Series").online
    assert online["description"] == "Two friends meet again.\nYears later."
    assert online["genres"] == ["Drama", "Comedy"]
