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


def test_guard_drops_unsure_and_far_lines(monkeypatch):
    import kotowanko.asr.runner as R
    lines = [{"start": 10.0, "end": 12.0, "units": ["ア"]}, {"start": 20.0, "end": 22.0, "units": ["カ"]},
             {"start": 30.0, "end": 32.0, "units": ["サ"]}, {"start": 40.0, "end": 42.0, "units": ["タ"]}]
    done = {"lines": [{"times": [10.2], "end": 11.9, "score": -1.0},
                      {"times": [23.0], "end": 23.5, "score": -2.0},  # moved 3 s, not sure: keep ours
                      {"times": [30.1], "end": 31.0, "score": -20.0},  # unsure
                      {"times": [49.0], "end": 50.0, "score": -0.6}]}  # moved 9 s but sure (ours was in silence)
    sent = {}
    monkeypatch.setattr(R, "run_worker", lambda py, script, req, *a, **k: sent.update(req) or done)
    got = K.refine(Path("v.wav"), lines)
    assert got[0]["times"] == [10.2] and got[1] is None and got[2] is None and got[3]["times"] == [49.0]
    assert [x["units"] for x in sent["lines"]] == [["a"], ["ka"], ["sa"], ["ta"]]


@needs_unidic
def test_refine_moves_heard_lines_and_keeps_guesses(tmp_path, monkeypatch):
    heard = [("ゆめのなかで", [(c, 10 + 0.4 * i, 10.4 + 0.4 * i) for i, c in enumerate("ゆめのなかで")]),
             ("そらへとぶ", [(c, 20 + 0.5 * i, 20.5 + 0.5 * i) for i, c in enumerate("そらへとぶ")])]
    path = _song(tmp_path, heard)
    sent = []

    def fake_refine(audio, lines, progress=None, cancel=None):
        sent.extend(lines)
        # every sound 0.25 s later than the lyric alignment put the line
        return [{"times": [x["start"] + 0.25 + 0.3 * i for i in range(len(x["units"]))], "end": x["end"] + 0.2,
                 "score": -1.0} for x in lines]

    monkeypatch.setattr(K, "enabled", lambda language="ja": True)
    monkeypatch.setattr(K, "refine", fake_refine)
    monkeypatch.setattr(A, "_vocals", lambda proj, runs, sid: (Path("v.wav"), 0.0))
    res = A.align_lyrics(path, "夢の中で\nKNOCK KNOCK\n空へ飛ぶ\n")
    assert res.refined == 2 and not res.fine_timing_error
    assert len(sent) == 3  # the unheard chant goes to the aligner too, so its sounds are not matched elsewhere
    with Project.open(path) as p:
        segs = p.segments()
    assert abs(float(segs[0].start) - 10.25) < 0.02 and abs(float(segs[2].start) - 20.25) < 0.02
    assert segs[1].flags[0]["code"] == "lyric_timing_guess"
    assert abs(float(segs[1].start) - sent[1]["start"]) < 0.02  # the guess keeps its estimate
    times = segs[0].formatting["char_times"]
    assert times == sorted(times) and abs(times[0] - 10.25) < 0.02


@needs_unidic
def test_aligner_failure_keeps_our_timing(tmp_path, monkeypatch):
    heard = [("ゆめのなかで", [(c, 10 + 0.4 * i, 10.4 + 0.4 * i) for i, c in enumerate("ゆめのなかで")])]
    path = _song(tmp_path, heard)

    def broken(*a, **k):
        raise RuntimeError("worker failed: out of memory")

    monkeypatch.setattr(K, "enabled", lambda language="ja": True)
    monkeypatch.setattr(K, "refine", broken)
    monkeypatch.setattr(A, "_vocals", lambda proj, runs, sid: (Path("v.wav"), 0.0))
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
