"""Synthetic second-listen events, real project edits, and offline integration checks."""

from dataclasses import replace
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
    from kotowanko.services import speech_models
    for installed, settings in ((False, sl.VOCALS_VAD), (True, sl.TEN_VOCALS_VAD)):  # TEN when its pack is there
        monkeypatch.setattr(speech_models, "installed", lambda pack, on=installed: on and pack == "ten-vad")
        audio.vad.clear()
        with Project.open(path) as p:
            _, _, (_, heard) = sl.find_targets(p)
        assert heard is vocals
        assert audio.vad == [(vocals, settings)]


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


def test_foreign_text_is_not_english(monkeypatch):
    # Whisper drifted into Spanish on a Japanese line; en/beta/hall are dictionary gloss words
    monkeypatch.setattr(sl, "english_lexicon", lambda: {"en", "beta", "hall", "time", "good", "morning"})
    assert not sl.english_sentence("Tiempo en el Beta Hall.")
    assert not sl.english_sentence("Good morning time hall")  # four words, no function word
    assert sl.english_sentence("Good morning")


def test_gap_text_goes_to_the_gap_the_worker_heard(project, audio):
    # the padded clip of a gap starts inside the thin line before it; the worker's span index decides
    path = project(_line(2000, 3000, "あ"))
    audio.spans = [(2, 3)]  # the gap is 3–4 s (one-second origin)
    audio.reazon = [dict(event="segment", start=1.8, end=3.2, text="みんなでさがそう", span=0)]
    result = sl.run(path)
    assert result.added == 1
    with Project.open(path) as p:
        assert [s.text_ja for s in p.segments()] == ["あ", "みんなでさがそう"]


def _tone_wav(path, seconds, loud, sr=16000):
    """16 kHz mono WAV: quiet noise, with a 200 Hz tone over the ``loud`` (start, end) stretches."""
    import wave

    import numpy as np
    t = np.arange(int(seconds * sr)) / sr
    x = 0.001 * np.random.default_rng(0).standard_normal(len(t))
    for a, b in loud:
        on = (t >= a) & (t < b)
        x[on] += 0.3 * np.sin(2 * np.pi * 200 * t[on])
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((x * 32767).astype("<i2").tobytes())
    return path


def test_plan_sweep(tmp_path):
    pcm, sr = sl._pcm(_tone_wav(tmp_path / "a.wav", 40, [(1, 3), (6, 9), (14, 26), (30, 31)]))
    windows = sl.plan_sweep(pcm, sr, [(1, 3)])
    # the line at 1–3 s is covered; 30–31 s alone is too short a stretch to be a window on its own
    assert windows[0][0] == pytest.approx(3.3)
    assert all(sl.SWEEP_MIN - 0.01 <= b - a <= sl.SWEEP_MAX + 0.01 for a, b in windows)
    assert not any(a < 3.3 and b > 0.7 for a, b in windows)
    quiet = [w for w in windows if 10 < w[0] and w[1] < 13.9]
    assert not quiet  # nothing but faint noise there
    assert any(a <= 14 and b >= 15 for a, b in windows) and any(a <= 25 and b >= 25.5 for a, b in windows)
    for (a1, b1), (a2, b2) in zip(windows, windows[1:]):
        assert a2 >= b1 - sl.SWEEP_OVERLAP - 1e-6


def test_sweep_accepts():
    assert sl.sweep_accepts("そっちいったぞ", "そっちいったぞー")
    assert not sl.sweep_accepts("そっちいったぞ", "")  # heard on one input only
    assert not sl.sweep_accepts("あああ", "あああ")  # too few different sounds
    assert not sl.sweep_accepts("そっちいったぞ", "もうかえろうかな")  # two different hearings


def test_sweep_adds_agreeing_lines_on_vocals_first_recognition(project, audio, tmp_path, monkeypatch):
    path = project(_line(2000, 4000, "聞こえますか"))
    with Project.open(path) as p:
        _recognition(p, audio_variant="vocals")
    # vocals: the line at 1–3 s of the file (one-second origin) and two undetected shouts at 6–8 and 12–14 s
    vocals = SimpleNamespace(sample_rate=16000, origin=1, stream_index=1,
                             path=_tone_wav(tmp_path / "vocals.wav", 20, [(1, 3), (6, 8), (12, 14)]))
    mix = SimpleNamespace(sample_rate=16000, origin=1, stream_index=1, path=tmp_path / "mix.wav")
    monkeypatch.setattr(sl, "source_audio", lambda p, sid, cancel=None: (p.sources()[0], mix))
    monkeypatch.setattr(sl, "listening_audio", lambda p, sid=None, cancel=None: (p.sources()[0], vocals, True))
    texts = {"vocals.wav": {6: "そっちいったぞ", 12: "まってよおねえちゃん"},
             "mix.wav": {6: "そっちいったぞー", 12: "もうかえろうかな"}}

    def worker(python, engine, request, emit, cancel):
        audio.requests.append((engine, request))
        for k, (a, b) in enumerate(request["spans"]):
            for at, text in texts[request["audio"].rsplit("/", 1)[1]].items():
                if a / 16000 <= at < b / 16000:
                    emit(dict(event="segment", start=a / 16000, end=b / 16000, text=text, span=k,
                              words=[dict(start=at + 0.2), dict(start=at + 1.5)]))
    monkeypatch.setattr(sl, "run_worker", worker)
    result = sl.run(path)
    assert result.swept >= 2 and (result.added, result.sweep_added) == (1, 1)
    with Project.open(path) as p:
        old, new = p.segments()
        assert new.text_ja == "そっちいったぞー"  # the full mix's words; the vocals' are an alternative
        assert (float(new.start), float(new.end)) == (pytest.approx(7.1), pytest.approx(9.1))  # first word − 0.1, last + 0.6
        assert new.formatting["candidates"][0]["text"] == "そっちいったぞ"
        _flagged(new)
        outcomes = {round(e["a"]): e["outcome"] for e in p.get_meta("second_listen_log")["sweep"]}
    assert not sl.pending(path)
    assert outcomes[next(k for k in outcomes if k <= 7 <= k + 8)] == "added"
    assert "the two hearings differ" in outcomes.values()  # 12–14 s: two different sentences


def test_diagnose_tells_why_a_line_is_missing(project, audio, tmp_path, monkeypatch, capsys):
    from kotowanko import cli
    from kotowanko.services.diagnose import diagnose
    path = project(_line(10000, 11000, "聞こえますか"))
    audio.spans = [(0, 1), (2, 3)]  # gaps at 1–2 s and 3–4 s (one-second origin)
    audio.reazon = [dict(event="segment", start=0, end=1, text="まって", span=0),
                    dict(event="segment", start=2, end=3, text="うん", span=1)]
    assert not diagnose(path, 3.5).second_listen_ran
    sl.run(path)
    added = diagnose(path, 1.5)
    assert added.verdict.startswith("a line covers this time: まって")
    dropped = diagnose(path, 3.5)
    assert dropped.second_listen_ran and not dropped.lines[:0]
    gap, = [e for e in dropped.second_listen if e["a"] <= 3.5 <= e["b"]]
    assert (gap["kind"], gap["outcome"], gap["reazonspeech"]) == ("gaps", "only a filler or noise heard", "うん")
    assert "only a filler or noise heard" in dropped.verdict and "'うん'" in dropped.verdict
    assert "did not listen here again" in diagnose(path, 7).verdict
    assert cli.main(["diagnose", str(path), "--at", "0:03.5"]) == 0
    assert "only a filler or noise heard" in capsys.readouterr().out
    assert cli.main(["diagnose", str(path), "--at", "soon"]) == 2
    with Project.open(path) as p:
        _recognition(p)  # recognised again: the record describes lines that are gone
    assert not diagnose(path, 3.5).second_listen_ran


def test_only_the_recognised_stretches_are_listened_to(tmp_path, audio):
    # two runs covered 0–5 s and 10–20 s of the media: speech detected at 7–8 s is not a missed line
    path = tmp_path / "ranges.koto"
    (tmp_path / "media").touch()
    with Project.create(path) as p:
        sid = p.add_source(tmp_path / "media", "synthetic", {"kind": "text"})
        for a, b in ((0, 5000), (10000, 20000), (12000, 15000)):
            rid = p.start_run(source_id=sid, stream_index=1, range_start_ticks=a, range_end_ticks=b,
                              tb=TimeBase(1, 1000), engine="fake", model="fake", preset="fake", settings={}, audio={})
            p.finish_run(rid, "done")
        assert sl.heard_ranges(p, sid) == [(0, 5), (10, 20)]
    audio.spans = [(2, 3), (6, 7), (11, 12)]  # 3–4, 7–8 and 12–13 s (one-second origin)
    with Project.open(path) as p:
        gaps, _, _ = sl.find_targets(p)
    assert gaps == [(3, 4), (12, 13)]


def test_plan_sweep_skips_blocked_stretches(tmp_path):
    pcm, sr = sl._pcm(_tone_wav(tmp_path / "a.wav", 30, [(1, 3), (6, 9), (20, 25)]))
    assert any(a < 22 < b for a, b in sl.plan_sweep(pcm, sr, [(1, 3)]))
    assert not any(b > 15 for a, b in sl.plan_sweep(pcm, sr, [(1, 3)], blocked=[(15, 30)]))


def test_voiced_span_finds_the_voice_in_a_window(tmp_path):
    pcm, sr = sl._pcm(_tone_wav(tmp_path / "a.wav", 12, [(1, 2), (6, 8)]))
    floor = sl.speech_floor(pcm, sr, [(1, 2)])
    a, b = sl.voiced_span(pcm, sr, 3.0, 10.0, floor)
    assert a == pytest.approx(6.0, abs=0.11) and b == pytest.approx(8.0, abs=0.11)
    assert sl.voiced_span(pcm, sr, 3.0, 5.5, floor) is None


def test_pipeline_recheck_is_optional_and_never_fails_the_subtitles(project, audio, tmp_path, monkeypatch):
    from kotowanko.services import consensus
    path = project(_line(1000, 2000, "あ"))
    job = pipeline.SubtitleJob(tmp_path / "source", project=path, languages=("ja",),
                               output_dir=tmp_path / "out", overwrite=True, names="off", second_listen=False)
    job.output_dir.mkdir()
    monkeypatch.setattr(consensus, "available", lambda: (False, "no pack"))
    assert pipeline.make_subtitles(job).backend["consensus"] == {"skipped": "no pack"}
    monkeypatch.setattr(consensus, "available", lambda: (True, ""))
    monkeypatch.setattr(consensus, "pending", lambda p: True)

    def broken(*a, **k):
        raise RuntimeError("worker died")
    monkeypatch.setattr(consensus, "run", broken)
    res = pipeline.make_subtitles(job)
    assert res.backend["consensus"] == {"error": "worker died"} and res.files
    assert "consensus" not in pipeline.make_subtitles(replace(job, consensus=False)).backend
