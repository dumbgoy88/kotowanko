"""Precise karaoke timing: romaji per kana sound, CTC forced alignment, the guard, and the refinement of pasted
lyrics (the aligner itself is faked: the real one needs the optional pack)."""

import importlib.util
from pathlib import Path

import numpy as np

from kotowanko.project.store import Project
from kotowanko.services import karaoke_timing as K
from kotowanko.services import lyric_align as A

from .conftest import needs_unidic
from .test_lyric_align import _song

WORKER = Path(K.__file__).resolve().parent.parent / "workers" / "karaoke_align_worker.py"


def _worker():
    spec = importlib.util.spec_from_file_location("karaoke_align_worker", WORKER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_romaji_per_sound_spells_the_line():
    cases = {"キャ": ["k", "ya"], "シュ": ["sh", "u"], "ジョ": ["j", "o"], "チャ": ["ch", "a"],
             "ノック": ["no", "k", "ku"], "マッチ": ["ma", "t", "chi"], "ファ": ["f", "a"], "ティ": ["t", "i"],
             "ホン": ["ho", "n"], "ヲ": ["o"], "ツ": ["tsu"]}
    for kana, want in cases.items():
        assert K.unit_romaji(list(kana)) == want, kana


def test_not_installed_means_off():
    assert not K.installed() and not K.enabled()


def test_ctc_align_finds_each_letter():
    w = _worker()
    blank, a, b = 0, 1, 2
    logp = np.full((10, 3), -9.0)
    logp[:, blank] = -0.1
    for t in (2, 3):
        logp[t] = [-9, -0.1, -9]
    logp[6] = [-9, -9, -0.1]
    assert w.ctc_align(logp, [a, b], blank) == [(2, 3), (6, 6)]
    # the same letter twice needs a blank between: "aa" in 2 frames cannot fit
    assert w.ctc_align(logp[:2], [a, a], blank) is None
    spans = w.ctc_align(logp, [a, a], blank)
    assert spans[0][1] < spans[1][0]


def test_the_whole_song_is_listened_to(monkeypatch):
    import kotowanko.asr.runner as R
    sent = {}
    done = {"lines": [{"times": [10.2], "ends": [10.4], "end": 11.9, "score": -1.0}], "others": [[20.0, 30.0]]}
    monkeypatch.setattr(R, "run_worker", lambda py, script, req, *a, **k: sent.update(req) or done)
    assert K.listen(Path("v.wav"), [["a"]], "ja") == (done["lines"], [[20.0, 30.0]])
    assert sent["pad"] > 1000 and sent["wildcard"] and sent["lines"][0]["units"] == ["a"]


def _aligner(monkeypatch, found, others=()):
    """``found``: per line (start, score) or None; every sound is 0.3 s."""
    sent = []

    def listen(audio, lines, language, progress=None, cancel=None):
        sent.append((language, lines))
        return [f and {"times": [f[0] + 0.3 * i for i in range(len(x))], "end": f[0] + 0.3 * len(x), "score": f[1]}
                for f, x in zip(found, lines)], list(others)
    monkeypatch.setattr(K, "enabled", lambda language="ja": True)
    monkeypatch.setattr(K, "listen", listen)
    monkeypatch.setattr(A, "_vocals", lambda proj, runs, sid: (Path("v.wav"), 0.0))
    return sent


def _spoken(text, start, step):
    return text, [(c, start + step * i, start + step * (i + 1)) for i, c in enumerate(text)]


@needs_unidic
def test_pasted_lines_go_where_the_aligner_hears_them(tmp_path, monkeypatch):
    path = _song(tmp_path, [_spoken("ゆめのなかで", 10, 0.4), _spoken("そらへとぶ", 20, 0.5), _spoken("しずかなよる", 40, 0.4)])
    sent = _aligner(monkeypatch, [(10.25, -0.5), (15.0, -0.8), (29.0, -0.6), (44.0, -3.0)], [(31.0, 38.0), (50.0, 51.0)])
    res = A.align_lyrics(path, "夢の中で\nKNOCK KNOCK\n空へ飛ぶ\n静かな夜\n")
    assert sent[0][0] == "ja" and sent[0][1][0] == ["yu", "me", "no", "na", "ka", "de"] and len(sent[0][1]) == 4
    assert res.refined == 3 and not res.fine_timing_error
    with Project.open(path) as p:
        segs = p.segments()
    # sure ones move, even one our alignment put 9 s away and a chant the recogniser never heard; an unsure one 4 s off
    # stays where it was heard
    assert [round(float(s.start), 2) for s in segs] == [10.25, 15.0, 29.0, 40.0]
    assert not any(s.flags for s in segs) and res.guessed == 0
    times = segs[0].formatting["char_times"]
    assert times == sorted(times) and abs(times[0] - 10.25) < 0.02
    assert [(x["start"], x["end"]) for x in res.unlisted] == [(31.0, 38.0)]  # a second of humming is no missing verse


@needs_unidic
def test_a_line_nobody_places_stays_between_its_neighbours(tmp_path, monkeypatch):
    path = _song(tmp_path, [_spoken("ゆめのなかで", 10, 0.4), _spoken("しずかなよる", 14, 0.4)])
    _aligner(monkeypatch, [(30.0, -0.5), (5.0, -4.0), (36.0, -0.5)])
    res = A.align_lyrics(path, "夢の中で\nKNOCK KNOCK\n静かな夜\n")
    with Project.open(path) as p:
        segs = p.segments()
    assert [s.text_ja for s in segs] == ["夢の中で", "KNOCK KNOCK", "静かな夜"] and res.guessed == 1
    assert 31.8 <= float(segs[1].start) < float(segs[1].end) <= 36.0
    assert segs[1].flags[0]["code"] == "lyric_timing_guess"


def test_guesses_never_pass_their_neighbours():
    line = lambda s, e: (s, e, [s], False)  # noqa: E731
    timed = [line(10.0, 12.0), line(3.0, 4.0), line(50.0, 51.0), line(12.1, 13.0)]
    A._between(["あ", "い", "うう", "え"], timed, {0, 3})
    starts = [t[0] for t in timed]
    assert starts == sorted(starts) and timed[2][1] <= 12.1 + 1e-6 and timed[1][3] and timed[2][3]
    kept = [line(10.0, 12.0), line(11.5, 14.0), line(15.0, 16.0)]
    A._between(["あ", "い", "う"], kept, {0, 2})
    assert kept[1] == line(11.5, 14.0)  # in its place already


@needs_unidic
def test_aligner_failure_keeps_our_timing(tmp_path, monkeypatch):
    path = _song(tmp_path, [_spoken("ゆめのなかで", 10, 0.4)])
    _aligner(monkeypatch, [])

    def broken(*a, **k):
        raise RuntimeError("worker failed: out of memory")
    monkeypatch.setattr(K, "listen", broken)
    res = A.align_lyrics(path, "夢の中で\n")
    assert res.refined == 0 and "out of memory" in res.fine_timing_error
    with Project.open(path) as p:
        assert abs(float(p.segments()[0].start) - 10.0) < 0.05


def test_an_older_environment_gets_what_it_lacks(tmp_path, monkeypatch):
    env = K.env_dir()
    env.mkdir(parents=True)
    (env / K.READY).write_text(f"{K.TORCH} transformers>=5,<6 numpy\n")
    assert K.gpu_python() is None
    for name in K.MODELS["en"].files:
        K.model_dir("en").mkdir(parents=True, exist_ok=True)
        (K.model_dir("en") / name).write_bytes(b"x")
    monkeypatch.setattr(K, "MODELS", {"en": K.Model(**{**K.MODELS["en"].__dict__,
                                                       "files": {n: (1, "") for n in K.MODELS["en"].files}})})
    assert not K.installed("en")
    ran = []
    monkeypatch.setattr(K, "_run", lambda cmd, cancel: ran.append(cmd))
    K.install(language="en")
    assert len(ran) == 1 and ran[0][-1] == "onnxruntime-webgpu"  # only that, not PyTorch again
    assert K.installed("en") and K.gpu_python() == K.python()


def test_time_units_gives_each_unit_a_start_and_an_end():
    w = _worker()
    vocab = {"a": 1, "b": 2}
    logp = np.full((50, 3), -9.0)
    logp[:, 0] = -0.1
    for t, letter in ((10, 1), (11, 1), (20, 2), (21, 2), (30, 1)):
        logp[t] = -9
        logp[t, letter] = -0.1
    lines = [{"start": 0.3, "end": 0.5, "units": ["ab", "?", "a"]}]
    (r,), others = w.time_units(logp, lines, 1.0, vocab, 0)
    assert r["times"] == [0.2, None, 0.6] and r["ends"] == [0.44, None, 0.62] and r["end"] == 0.62
    assert r["score"] == -0.1 and others == []


def test_singing_missing_from_the_lyrics_passes_between_the_lines():
    w = _worker()
    vocab = {"a": 1, "b": 2, "c": 3}
    logp = np.full((200, 4), -9.0)
    logp[:, 0] = -0.05
    for start, letter in ((10, 1), (14, 2), *((40 + 4 * k, 3) for k in range(25)), (160, 1), (164, 2)):
        logp[start:start + 3] = -9
        logp[start:start + 3, letter] = -0.05  # "ab", two seconds of "ccc…", "ab"
    lines = [{"start": 0, "end": 4, "units": ["ab"]}, {"start": 0, "end": 4, "units": ["ab"]}]
    (a, b), others = w.time_units(logp, lines, 4.0, vocab, 0, wildcard=0.5)
    assert a["times"] == [0.2] and b["times"] == [3.2]
    long = [x for x in others if x[1] - x[0] > 1]
    assert len(long) == 1 and 0.7 < long[0][0] < 0.9 and 2.7 < long[0][1] < 2.9
