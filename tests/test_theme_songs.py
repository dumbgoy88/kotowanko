import numpy as np

from kotowanko.project.store import Project
from kotowanko.services import export, theme_songs as T
from kotowanko.services.importer import import_file
from kotowanko.services.translate import TranslateRequest, translate_project

from .fake_llm import fake_llm  # noqa: F401  (fixture)


def tones(seconds: float, seed: int) -> np.ndarray:
    """A stand-in for audio: a new random chord every 0.3 s."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(0.3 * T.SR)) / T.SR
    parts = [sum(np.sin(2 * np.pi * f * t) for f in rng.uniform(300, 2000, 3)) for _ in range(int(seconds / 0.3))]
    return np.concatenate(parts).astype(np.float32)


def test_shared_audio_is_found_where_it_is():
    song = tones(30, seed=1)
    a = np.concatenate([tones(10, 2), song, tones(20, 3)])
    b = np.concatenate([tones(40, 4), song, tones(5, 5)])
    c = tones(60, 6)  # an episode without the song
    fa, fb, fc = (T.fingerprint_audio(x) for x in (a, b, c))
    (start, end), = T._spans(T.shared_frames(fa, fb))
    assert abs(start - 10) < 1.5 and abs(end - 40) < 1.5
    assert not T.shared_frames(fa, fc).any()


def test_where_a_recording_starts_in_another():
    song = tones(40, seed=1)
    for more in (0, 64, 128, 200):  # anywhere between two fingerprints
        lead = tones(12, 4)[more:]
        late = T.fingerprint_audio(np.concatenate([lead, song, tones(5, 5)]))
        assert abs(T.position(song, late) - len(lead) / T.SR) < 0.02
    assert abs(T.position(song, T.fingerprint_audio(song[15 * T.SR:])) + 15) < 0.02  # the other one starts later
    assert T.position(song, T.fingerprint_audio(tones(60, 6))) is None


def test_two_unrelated_episodes_share_nothing():
    fa, fb = T.fingerprint_audio(tones(60, 7)), T.fingerprint_audio(tones(60, 8))
    assert not T.shared_frames(fa, fb).any()


def test_song_lines_are_marked_skipped_and_shown_as_a_note(tmp_path, monkeypatch, fake_llm):
    src = tmp_path / "Show 01.ja.srt"
    src.write_text("1\n00:00:01,000 --> 00:00:03,000\nうたのことば\n\n"
                   "2\n00:00:31,000 --> 00:00:33,000\nこんにちは\n", encoding="utf-8")
    project = import_file(src).project
    monkeypatch.setattr(T, "theme_spans", lambda media, others=None: ([(0.0, 30.0)], ["Show 02", "Show 03"]))
    translate_project(TranslateRequest(project))  # translated before the songs were known
    result = T.mark(project, src)
    assert result.marked == 1 and result.spans == [(0.0, 30.0)]
    assert translate_project(TranslateRequest(project)).translated == 0
    with Project.open(project) as p:
        song, speech = p.segments()
        assert T.is_theme(song) and not T.is_theme(speech)
        assert not (song.translations.get("en") or {}).get("text")  # never sent to the translator
        assert speech.translations["en"]["text"] == "Hello"
        out = export.export(p, "srt", tmp_path / "out.en.srt", "en")
    assert "untranslated" not in out.detail
    assert "♪" in out.path.read_text() and "Hello" in out.path.read_text()


def test_needs_two_other_episodes(tmp_path):
    media = tmp_path / "Show 01.mkv"
    media.write_bytes(b"")
    (tmp_path / "Show 02.mkv").write_bytes(b"")
    (tmp_path / "Other 01.mkv").write_bytes(b"")
    assert [p.name for p in T.siblings(media)] == ["Show 02.mkv"]
    assert T.theme_spans(media) == ([], ["Show 02.mkv"])
