"""Synthetic second-listen events, real project edits, and offline integration checks."""

from types import SimpleNamespace

import pytest

from kotowanko.project.store import Project, Segment, new_id
from kotowanko.services import glossary, pipeline, second_listen as sl, transcribe, translate
from kotowanko.timebase import TimeBase
from kotowanko.translate.server import TranslatorModel

from .fake_llm import batch_reply, payload


def test_english(monkeypatch):
    assert sl.is_english("Hello!")
    for text in ("A", "123", "Hello世界", "Helloかな", "Helloカナ"):
        assert not sl.is_english(text)
    monkeypatch.setattr(sl, "english_lexicon", lambda: {"tell", "stop", "please"})
    assert sl.english_sentence("Jeff, tell Kim to stop!")  # 3/5
    assert not sl.english_sentence("Jeff, tell Kim to pause!")  # 2/5
    assert not sl.english_sentence("Stop!")
    assert not sl.english_sentence("¡Please stop!")
    monkeypatch.setattr(sl, "english_lexicon", set)
    assert sl.english_sentence("Can Jeff swim?")
    for text in ("Please stop", "Go!", "¿Can Jeff swim?", "Goよ now"):
        assert not sl.english_sentence(text)


@pytest.mark.parametrize("text", [
    "", "Thanks for watching!", "ご視聴ありがとうございました。", "SUBTITLES BY A",
    "안녕", "Привет", "あ안녕", "a-a-a", "...",
])
def test_unusable_text(text):
    assert not sl.whisper_usable(text, None, None)


def test_romanised_noise():
    assert not sl.whisper_usable("Mm-mm-mm", -0.2, 0.1)


@pytest.mark.parametrize("lp, ns, usable", [
    (None, None, True), (-1, 0.599, True), (-1.001, 0, False), (0, 0.6, False),
])
def test_confidence(lp, ns, usable):
    assert sl.whisper_usable("まって", lp, ns) is usable
    assert sl._usable_word((0, 1, " go", lp, ns)) is usable


def test_add_words_and_join():
    event = _whisper((0, 0.5, " We"), (0.5, 1, " go!"))
    words = []
    sl._add_words(event, 2, words)
    assert words == [(2, 2.5, " We", -0.2, 0.1), (2.5, 3, " go!", -0.2, 0.1)]
    assert sl._join(words[::-1]) == "We go!"
    del event["words"]
    words = []
    sl._add_words(event, 2, words)
    assert words == [(2, 3, "We go!", -0.2, 0.1)]


def _line(start_ms, end_ms, text, **kwargs):
    return Segment(new_id(), "source", 1, start_ms, end_ms, 1, 1000, text, **kwargs)


def test_thin():
    assert not sl.thin(_line(0, 999, "あ"))
    assert sl.thin(_line(0, 1000, "あ い、うー！？"))
    assert not sl.thin(_line(0, 2500, "あいうえ"))
    assert sl.thin(_line(0, 2501, "あいうえ"))


def test_katakana_heavy():
    assert sl.katakana_heavy(_line(0, 800, "ノー、スです！"))
    assert not sl.katakana_heavy(_line(0, 799, "ノースト"))
    assert not sl.katakana_heavy(_line(0, 800, "ノース！"))
    assert not sl.katakana_heavy(_line(0, 800, "ノーですよ"))


def _recognition(p, **settings):
    rid = p.start_run(source_id=p.sources()[0]["id"], stream_index=1, range_start_ticks=0,
                      range_end_ticks=None, tb=TimeBase(1, 1000), engine="fake", model="fake",
                      preset="fake", settings=settings, audio={})
    p.finish_run(rid, "done")
    return rid


@pytest.fixture
def project(tmp_path):
    def create(*lines):
        path = tmp_path / "test.koto"
        source = tmp_path / "source"
        source.touch()
        with Project.create(path) as p:
            sid = p.add_source(source, "synthetic", {"kind": "text"})
            rid = _recognition(p)
            for line in lines:
                line.source_id, line.run_id = sid, rid
                p.insert_segment(line)
        return path
    return create


def _whisper(*words, lp=-0.2):
    return dict(event="segment", start=words[0][0], end=words[-1][1],
                text="".join(w[2] for w in words), avg_logprob=lp, no_speech_prob=0.1,
                words=[dict(start=a, end=b, text=text) for a, b, text in words])


@pytest.fixture
def audio(tmp_path, monkeypatch):
    # Worker seconds and VAD samples are relative to a one-second source offset.
    track = SimpleNamespace(sample_rate=16000, origin=1, path=tmp_path / "audio", stream_index=1)
    fake = SimpleNamespace(spans=[], whisper=[], reazon=[], requests=[])

    def vad(audio, settings, cancel=None):
        fake.vad.append((audio, settings))
        return [(int(a * track.sample_rate), int(b * track.sample_rate)) for a, b in fake.spans]

    def worker(python, engine, request, emit, cancel):
        fake.requests.append((engine, request))
        clips = request.get("clip_timestamps")
        for event in {"faster-whisper": fake.whisper, "reazonspeech-k2": fake.reazon}[engine]:
            # Whisper hears only the clips it is given
            if clips is None or any(a <= event["start"] < b for a, b in zip(clips[::2], clips[1::2])):
                emit(event)

    fake.vad = []
    monkeypatch.setattr(sl, "source_audio", lambda p, sid, cancel=None: (p.sources()[0], track))
    monkeypatch.setattr(transcribe, "run_vad", vad)
    monkeypatch.setattr(sl, "run_worker", worker)
    monkeypatch.setattr(sl.engines, "engine", lambda name: SimpleNamespace(
        available=True, python="fake", worker=name))
    monkeypatch.setattr(sl.engines, "find_model", lambda name: SimpleNamespace(path=name, files=[]))
    monkeypatch.setattr(sl, "english_lexicon", set)
    return fake


def _protected_lines():
    return [_line(5000, 6000, "あ", review_state="edited"),
            _line(6000, 7000, "い", review_state="approved"),
            _line(7000, 8000, "う", locks=["text_ja"]),
            _line(8000, 9000, "え", formatting={"lang": "ja"})]


def test_find_targets(project, audio):
    thin = _line(2000, 3000, "あ")
    kata = _line(3000, 3900, "ストップ")
    path = project(thin, kata, _line(4000, 5000, "聞こえますか"), *_protected_lines())
    audio.spans = [(0, 1.25), (1, 2), (2, 3), (3, 4), (4, 8), (8, 8.25), (9, 10)]
    with Project.open(path) as p:
        gaps, lines, _ = sl.find_targets(p)
    assert gaps == [(1, 2), (10, 11)]  # the parts no line covers (3.9–4 is too short)
    assert [s.id for s in lines] == [thin.id, kata.id]
    assert [settings for _audio, settings in audio.vad] == [sl.SENSITIVE_VAD]


def test_sentence_beside_a_line_is_a_gap(project, audio):
    # the detector hears one stretch: a line, then a sentence nobody recognised
    path = project(_line(2000, 4000, "聞こえますか"))
    audio.spans = [(1, 5.5)]
    with Project.open(path) as p:
        gaps, _, _ = sl.find_targets(p)
    assert gaps == [(4, 6.5)]


def test_vocals_first_recognition_is_heard_on_the_vocals(project, audio, tmp_path, monkeypatch):
    path = project(_line(2000, 4000, "聞こえますか"))
    with Project.open(path) as p:
        _recognition(p, audio_variant="vocals")
    vocals = SimpleNamespace(sample_rate=16000, origin=1, path=tmp_path / "vocals", stream_index=1)
    from kotowanko.media import probe
    from kotowanko.services import variants
    monkeypatch.setattr(variants, "available", lambda v: True)
    monkeypatch.setattr(variants, "extract_variant", lambda *a, **k: vocals if a[4] == "vocals" else None)
    monkeypatch.setattr(probe, "probe", lambda path: SimpleNamespace(stream=lambda i: i))
    with Project.open(path) as p:
        _, _, (_, heard) = sl.find_targets(p)
    assert heard is vocals
    assert audio.vad == [(vocals, sl.VOCALS_VAD)]


def _flagged(line):
    assert line.review_state == "flagged"
    assert any(f["code"] == "second_listen" and f["heuristic"] for f in line.flags)


def test_gap_evidence_and_pending(project, audio):
    path = project(_line(10000, 11000, "聞こえますか"))
    audio.spans = [(0, 1), (2, 3), (4, 5), (6, 7)]
    audio.whisper = [
        _whisper((0, 0.5, "まっ"), (0.5, 1, "て！")),
        _whisper((4, 4.5, " We"), (4.5, 5, " go!")),
        _whisper((6, 6.3, " Thanks"), (6.3, 6.6, " for"), (6.6, 7, " watching!")),
    ]
    audio.reazon = [dict(event="segment", start=0, end=1, text="まって"),
                    dict(event="segment", start=2, end=3, text="うん")]
    assert sl.pending(path)
    result = sl.run(path)
    assert (result.gaps, result.added, result.english, result.skipped_noise) == (4, 2, 1, 2)
    assert "ReazonSpeech" in result.details[0]["why"]
    # ReazonSpeech heard real words at 1–2: Whisper is asked only about the other gaps
    (_, rz), (_, fw) = audio.requests
    assert len(rz["spans"]) == 4 and fw["clip_timestamps"] == [1.8, 3.2, 3.8, 5.2, 5.8, 7.2]
    assert not sl.pending(path)
    with Project.open(path) as p:
        ja, en, original = p.segments()
        assert (ja.start, ja.end, ja.text_ja) == (1, 2, "まって")
        assert ja.formatting["candidates"] == []
        assert (en.start, en.end, en.text_ja, en.formatting["lang"]) == (5, 6, "We go!", "en")
        _flagged(ja)
        _flagged(en)
        assert p.undo() == "Second listen"
        assert p.segments() == [original]
        _recognition(p, candidate_only=True)
    assert not sl.pending(path)
    with Project.open(path) as p:
        _recognition(p)
    assert sl.pending(path)


def test_replace_offer_protect_and_undo(project, audio):
    path = project(_line(1000, 3000, "ワン", translations={"en": {"text": "One", "stale": False}}),
                   _line(3000, 5000, "え"), *_protected_lines())
    with Project.open(path) as p:
        before = p.segments()
    audio.whisper = [_whisper((0, 1, " We"), (1, 2, " go!")),
                     _whisper((2, 3, " You"), (3, 4, " go!"), lp=-0.85)]
    audio.whisper.extend(_whisper((i + 0.25, i + 0.5, " We"), (i + 0.5, i + 1, " go!")) for i in range(4, 8))
    result = sl.run(path)
    assert (result.thin_lines, result.replaced, result.english) == (2, 1, 1)
    with Project.open(path) as p:
        replaced, unsure, *protected = p.segments()
        assert protected == before[2:]
        assert replaced.text_ja == "We go!" and replaced.formatting["lang"] == "en"
        assert replaced.formatting["candidates"][0]["text"] == "ワン"
        assert replaced.translations["en"] == {"text": "One", "stale": True}
        _flagged(replaced)
        assert unsure.text_ja == "え" and "lang" not in unsure.formatting
        assert unsure.review_state == "new" and not unsure.flags
        assert [c["text"] for c in unsure.formatting["candidates"]] == ["You go!"]
        assert p.undo() == "Second listen"
        assert p.segments() == before


@pytest.mark.parametrize("start", [
    1.25,
    1.0,
])
def test_adjacent_targets(project, audio, start):
    path = project(_line(1000, 2000, "あ"), _line(2000, 3000, "い"))
    audio.whisper = [_whisper((0, 0.4, " We"), (0.4, 1, " go."), (start, start + 0.1, " You"),
                              (1.5, 2, " stay."))]
    sl.run(path)
    (engine, request), = audio.requests
    assert engine == "faster-whisper"
    assert request["clip_timestamps"] == [0, 2.2]
    assert request["word_timestamps"] and request["multilingual"]
    with Project.open(path) as p:
        assert [s.text_ja for s in p.segments()] == ["We go.", "You stay."]


def test_no_targets_finishes_pass(project, audio):
    path = project(_line(1000, 2000, "聞こえますか"))
    sl.run(path)
    assert not audio.requests
    assert not sl.pending(path)


def test_recover_first_line(project, audio):
    path = project()
    audio.spans = [(0, 1)]
    audio.whisper = [_whisper((0, 0.5, " We"), (0.5, 1, " go!"))]
    assert sl.run(path).added == 1


def test_pipeline_runs_once_when_pending(project, audio, tmp_path):
    path = project(_line(1000, 2000, "あ"))
    audio.whisper = [_whisper((0, 0.5, " We"), (0.5, 1, " go!"))]
    job = pipeline.SubtitleJob(tmp_path / "source", project=path, languages=("ja",),
                               output_dir=tmp_path / "out", overwrite=True, names="off")
    job.output_dir.mkdir()
    first = pipeline.make_subtitles(job)
    assert first.backend["second_listen"]["replaced"] == 1
    assert pipeline.subtitle_path(job.media, "ja", job.output_dir).read_text().count("We go!") == 1
    assert "second_listen" not in pipeline.make_subtitles(job).backend
    assert len(audio.requests) == 1


def test_translation_keeps_spoken_english(project):
    en = _line(1000, 2000, "We go!", formatting={"lang": "en"})
    ja = _line(3000, 4000, "こんにちは")
    path = project(en, ja)
    requests = []

    def chat(messages, **kwargs):
        body = {"messages": messages}
        requests.extend(payload(body)["translate"])
        return batch_reply(body)

    session = translate.TranslationSession(TranslatorModel("fake", "endpoint", "json-batch"))
    session.endpoint = SimpleNamespace(chat=chat)
    try:
        translate.translate_project(translate.TranslateRequest(path, names="off"), session=session)
    finally:
        session.close()
    assert requests == [{"id": ja.id, "ja": ja.text_ja}]
    with Project.open(path) as p:
        tr = p.get_segment(en.id).translations["en"]
        assert (tr["text"], tr["state"], tr["stale"]) == (en.text_ja, "kept", False)
        assert p.get_segment(ja.id).translations["en"]["text"] == "Hello"


def test_spoken_english_with_memory_match(project, monkeypatch):
    en = _line(1000, 2000, "We go!", formatting={"lang": "en"})
    path = project(en)
    hit = glossary.MemoryEntry("Let's go.", path.with_name("other.koto"), "other", True)
    monkeypatch.setattr(glossary, "translation_memory", lambda *args: {glossary.memory_key(en.text_ja): hit})
    translate.translate_project(translate.TranslateRequest(path, names="off", series="test"))
    with Project.open(path) as p:
        tr = p.get_segment(en.id).translations["en"]
        assert (tr["text"], tr["state"]) == (en.text_ja, "kept")


def test_save_project_commits_before_checkpoint(project, tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("KOTOWANKO_NO_MPV", "1")
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from kotowanko.gui import theme
    from kotowanko.gui.main_window import TranscribePage

    app = QApplication.instance() or QApplication([])
    path = project(_line(1000, 2000, "あ"))
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    page = TranscribePage(theme.colors("light"), settings)
    checkpoints, messages = [], []
    checkpoint = Project.checkpoint

    def observe(p):
        checkpoints.append(p.segments()[0].text_ja)
        checkpoint(p)

    try:
        page.open_project(path)
        page.table.selectRow(0)
        app.processEvents()
        assert page.editor.toPlainText() == "あ"
        page.editor.setPlainText("行こう")
        page.en_editor.setPlainText("Let's go.")
        page.status.connect(messages.append)
        monkeypatch.setattr(Project, "checkpoint", observe)
        page.save_project()
        assert checkpoints == ["行こう"]
        assert any("Saved" in msg and path.name in msg for msg in messages)
        with Project.open(path) as p:
            line, = p.segments()
            assert line.text_ja == "行こう"
            assert line.translations["en"]["text"] == "Let's go."
    finally:
        page.shutdown()
        page.close()


def test_gap_repeating_a_neighbour_is_not_added(project, audio):
    # the line's own timing came out short: the gap re-hears its sentence
    path = project(_line(2000, 3000, "おそくなってごめんね"))
    audio.spans = [(0, 4)]
    audio.reazon = [dict(event="segment", start=2.1, end=3.6, text="おそくなってごめん"),
                    dict(event="segment", start=0.1, end=0.9, text="みんなでさがそう")]
    result = sl.run(path)
    assert (result.added, result.skipped_duplicate) == (1, 1)
    with Project.open(path) as p:
        assert [s.text_ja for s in p.segments()] == ["みんなでさがそう", "おそくなってごめんね"]


def test_short_unheard_gaps_skip_whisper(project, audio):
    path = project(_line(5000, 6000, "聞こえますか"))
    audio.spans = [(0, 0.9)]  # ReazonSpeech heard nothing in 0.9 s: no English sentence fits
    assert sl.run(path).added == 0
    assert [engine for engine, _ in audio.requests] == ["reazonspeech-k2"]
