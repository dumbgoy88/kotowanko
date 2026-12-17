"""Precise karaoke timing (optional pack): refines the syllable times of pasted lyrics with a karaoke-tuned
forced aligner — NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn, the model behind Japan7's yohane.

Our kana alignment (services/lyric_align.py) still decides which line is sung where; this only moves the
syllables inside each heard line, and leaves lines flagged ``lyric_timing_guess`` (not heard, e.g. shouted
English) as they are. The aligner reads romaji, so every kana sound of a line is spelled in romaji here and
each romaji syllable maps straight back to its character — no second reading of the lyrics.

Measured on one 5-minute song against vocal onsets (BENCHMARKS.md): syllables 86 → 40 ms median distance
with yohane alone. The model is licensed CC BY-NC-SA 4.0 (non-commercial), so it is never bundled: the pack
downloads it from Hugging Face and builds a CPU-only PyTorch environment for it (~2.3 GB together).
Turn it off with ``"lyrics": {"fine_timing": false}`` in config.json.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
from pathlib import Path

from .. import paths
from .speech_models import Asset, _download

REPO = "NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn"
REVISION = "2ab2b5f46539ee284703c281f286b01d2410ee12"
_HF = f"https://huggingface.co/{REPO}/resolve/{REVISION}/"
FILES = {
    "config.json": (2034, "665dbd5be3a170d0b53f86e702a4f65f755471a2d81c1e0cf35ba566a72bf382"),
    "processor_config.json": (299, "8bc3c8d6d97ea61524d5c15d8554b4baf072d2264c0bda1839bc7a822c200d66"),
    "tokenizer_config.json": (1364, "b96525cd12d87182b9edd1613b47bc691f64184ad9d37c8a2f8b44a5fb3b8043"),
    "vocab.json": (331, "26dc928520b2bde28e1c9e7fd425aae6b4eb40cd992bcb0bcc16ca6fada46491"),
    "added_tokens.json": (30, "ad6e3518e1ac75c1f277c3af874f8d73e62efe8bfb9ed78ff1745e6cffdd8318"),
    "model.safetensors": (1261938632, "4d1d6fbb543534ab32bcceac5f5a42052c7fde3d16a83cbbce858473d5735042"),
}
TORCH = "torch==2.15.0"  # CPU wheels from download.pytorch.org; the GPU builds are several GB more
TORCH_INDEX = "https://download.pytorch.org/whl/cpu"
PIP = ["transformers>=5,<6", "numpy"]
ENV_MIB = 1100
LICENSE = "CC BY-NC-SA 4.0 (non-commercial; base model facebook/mms-300m: CC BY-NC 4.0)"
WORKER = Path(__file__).resolve().parent.parent / "workers" / "karaoke_align_worker.py"
READY = "kotowanko-ready"  # written last: a half-built environment never counts as installed
PAD = 2.0  # seconds of audio before the first line and after the last that the syllables may move into
MAX_SHIFT = 1.5  # a line whose new start is further than this from the lyric alignment's keeps the old timing
MIN_SCORE = -6.0  # mean log-probability of the aligned letters below which a line keeps our timing
# a line the aligner is this sure of may move further: the lyric alignment had put its start in silence (an
# instrumental bridge) or in sung parts missing from the sheet (measured: right lines -0.3…-0.8, while unheard
# chants and lines pulled into unlisted singing scored -1.8…-3.7)
TRUSTED_SCORE = -1.2


def model_dir() -> Path:
    return paths.data_dir() / "models" / "karaoke-timing"


def env_dir() -> Path:
    return paths.data_dir() / "runtime" / "karaoke-timing"


def python() -> Path:
    return env_dir() / "bin" / "python"


def installed() -> bool:
    d = model_dir()
    return (env_dir() / READY).is_file() and all((d / f).is_file() and (d / f).stat().st_size == size
                                      for f, (size, _sha) in FILES.items())


def enabled() -> bool:
    return installed() and (paths.load_config().get("lyrics") or {}).get("fine_timing", True) is not False


def install(progress=None, cancel: threading.Event | None = None) -> Path:
    """Download the model (pinned revision, checksums) and build the CPU PyTorch environment."""
    progress = progress or (lambda f, s: None)
    d = model_dir()
    d.mkdir(parents=True, exist_ok=True)
    total = sum(size for size, _ in FILES.values())
    done = 0
    for name, (size, sha) in FILES.items():
        target = d / name
        if not (target.is_file() and target.stat().st_size == size):
            _download(Asset("", name, size, sha, href=_HF + name), target,
                      lambda f, s, base=done, size=size: progress(0.7 * (base + f * size) / total, s), cancel)
        done += size
    (d / "SOURCE.txt").write_text(f"https://huggingface.co/{REPO} (revision {REVISION})\nLicense: {LICENSE}\n",
                                  encoding="utf-8")
    if not (env_dir() / READY).is_file():
        _make_env(progress, cancel)
    progress(1.0, "installed")
    return d


def _run(cmd: list[str], cancel: threading.Event | None) -> None:
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail = []
    for line in proc.stdout:
        tail = (tail + [line.rstrip()])[-20:]
        if cancel is not None and cancel.is_set():
            proc.kill()
            raise InterruptedError("cancelled")
    if proc.wait() != 0:
        raise RuntimeError(f"{Path(cmd[0]).name} failed:\n" + "\n".join(tail))


def _make_env(progress, cancel) -> None:
    env = env_dir()
    shutil.rmtree(env, ignore_errors=True)  # a venv records its own path, so it is built in place
    env.parent.mkdir(parents=True, exist_ok=True)
    uv = shutil.which("uv")
    progress(0.72, "making the PyTorch environment (CPU)")
    try:
        if uv:
            _run([uv, "venv", "--quiet", "--python", "3.13", str(env)], cancel)
            pip = [uv, "pip", "install", "--quiet", "--python", str(python())]
        else:
            _run([shutil.which("python3") or "python3", "-m", "venv", str(env)], cancel)
            pip = [str(python()), "-m", "pip", "install", "--quiet"]
        progress(0.75, "downloading PyTorch for the CPU (~200 MB)")
        _run(pip + ["--index-url", TORCH_INDEX, TORCH], cancel)
        progress(0.9, "downloading transformers")
        _run(pip + PIP, cancel)
    except BaseException:
        shutil.rmtree(env, ignore_errors=True)
        raise
    (env / READY).write_text(f"{TORCH} {' '.join(PIP)}\n", encoding="utf-8")


def pack():
    from .installers import Pack
    mib = sum(size for size, _ in FILES.values()) / 2**20
    return Pack("karaoke-timing", "Precise karaoke timing (yohane's aligner)",
                "Pasted lyrics: times each syllable to the singing (on a test song about twice as close to the "
                "sung onsets). Builds its own CPU PyTorch environment; needs ~8 GB of free memory for a "
                "5-minute song while it runs (~40 s). Non-commercial license.",
                f"huggingface.co/{REPO} · PyTorch (CPU) from download.pytorch.org · transformers from PyPI",
                mib + 300, mib + ENV_MIB, LICENSE, installed,
                lambda progress=None, cancel=None: install(progress, cancel))


# ---- romaji for each kana sound -----------------------------------------------------------------------------

_BASE = {}
for _row, _cons in (("アイウエオ", ["a", "i", "u", "e", "o"]),
                    ("カキクケコ", ["ka", "ki", "ku", "ke", "ko"]), ("ガギグゲゴ", ["ga", "gi", "gu", "ge", "go"]),
                    ("サシスセソ", ["sa", "shi", "su", "se", "so"]), ("ザジズゼゾ", ["za", "ji", "zu", "ze", "zo"]),
                    ("タチツテト", ["ta", "chi", "tsu", "te", "to"]), ("ダヂヅデド", ["da", "ji", "zu", "de", "do"]),
                    ("ナニヌネノ", ["na", "ni", "nu", "ne", "no"]), ("ハヒフヘホ", ["ha", "hi", "fu", "he", "ho"]),
                    ("バビブベボ", ["ba", "bi", "bu", "be", "bo"]), ("パピプペポ", ["pa", "pi", "pu", "pe", "po"]),
                    ("マミムメモ", ["ma", "mi", "mu", "me", "mo"]), ("ラリルレロ", ["ra", "ri", "ru", "re", "ro"]),
                    ("ヤユヨ", ["ya", "yu", "yo"]), ("ワヲヮヵヶヴ", ["wa", "o", "wa", "ka", "ke", "vu"])):
    _BASE.update(zip(_row, _cons))
_SMALL_Y = {"ャ": "a", "ュ": "u", "ョ": "o"}
_SMALL_V = {"ァ": "a", "ィ": "i", "ゥ": "u", "ェ": "e", "ォ": "o"}


def unit_romaji(units: list[str]) -> list[str]:
    """Romaji for each kana sound (one katakana each, as ``lyric_align._kana`` gives them), split so that
    joining them spells the line: キ+ャ → k+ya, シ+ョ → sh+o, フ+ァ → f+a, ッ+ク → k+ku, ン → n."""
    out = [_BASE.get(u, "n" if u == "ン" else "") for u in units]
    for i, u in enumerate(units):
        prev = out[i - 1] if i else ""
        if u in _SMALL_Y and prev.endswith("i"):
            if prev[:-1] in ("sh", "ch", "j"):
                out[i - 1], out[i] = prev[:-1], _SMALL_Y[u]
            else:
                out[i - 1], out[i] = prev[:-1], "y" + _SMALL_Y[u]
        elif u in _SMALL_Y:
            out[i] = "y" + _SMALL_Y[u]
        elif u in _SMALL_V:
            out[i] = _SMALL_V[u]
            if prev and prev[-1] in "aiueo" and len(prev) > 1:
                out[i - 1] = prev[:-1]
    for i, u in enumerate(units):  # ッ doubles the consonant that follows
        if u == "ッ":
            nxt = next((r for r in out[i + 1:] if r), "")
            out[i] = "t" if nxt.startswith("ch") else (nxt[0] if nxt and nxt[0] not in "aiueon" else "")
    return out


def refine(audio: Path, lines: list[dict], progress=None, cancel: threading.Event | None = None) -> list[dict | None]:
    """``lines``: {"start", "end", "units": [kana…]}. Returns per line {"times": [s or None per unit],
    "end": s, "score": …} or None where the aligner gave up or was unsure (keep the old timing there)."""
    from ..asr.runner import run_worker
    req = {"audio": str(audio), "model": str(model_dir()), "pad": PAD, "threads": os.cpu_count() or 4,
           "lines": [{"start": x["start"], "end": x["end"], "units": unit_romaji(x["units"])} for x in lines]}
    done = run_worker(str(python()), str(WORKER), req,
                      lambda ev: progress(float(ev.get("fraction", 0)), ev.get("stage", ""))
                      if progress and ev.get("event") == "progress" else None, cancel, nice=10)
    out = []
    for x, r in zip(lines, done["lines"]):
        first = next((t for t in (r or {}).get("times", []) if t is not None), None)
        score = r.get("score", -99) if r else -99
        ok = first is not None and score >= MIN_SCORE and (abs(first - x["start"]) <= MAX_SHIFT
                                                           or score >= TRUSTED_SCORE)
        out.append(r if ok else None)
    return out
