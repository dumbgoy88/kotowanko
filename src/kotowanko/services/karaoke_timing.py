"""Precise karaoke timing (optional packs): refines the syllable times of lyrics with a karaoke-tuned forced
aligner. One pack per language, sharing one PyTorch environment: Japanese uses
NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn, the model behind Japan7's yohane; English uses
hcX02/echora-mms-300m-multilingual-lyrics-forced-aligner (services/english_song.py).

Japanese: our kana alignment (services/lyric_align.py) still decides which line is sung where; this only moves the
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
from dataclasses import dataclass
from pathlib import Path

from .. import paths
from .speech_models import Asset, _download


@dataclass(frozen=True)
class Model:
    """An aligner's weights: a wav2vec2 CTC model whose labels are the letters a–z."""
    pack: str  # pack id, and the folder under models/
    title: str
    purpose: str
    repo: str
    revision: str
    license: str
    files: dict  # name → (size, sha256)


_JA_FILES = {
    "config.json": (2034, "665dbd5be3a170d0b53f86e702a4f65f755471a2d81c1e0cf35ba566a72bf382"),
    "processor_config.json": (299, "8bc3c8d6d97ea61524d5c15d8554b4baf072d2264c0bda1839bc7a822c200d66"),
    "tokenizer_config.json": (1364, "b96525cd12d87182b9edd1613b47bc691f64184ad9d37c8a2f8b44a5fb3b8043"),
    "vocab.json": (331, "26dc928520b2bde28e1c9e7fd425aae6b4eb40cd992bcb0bcc16ca6fada46491"),
    "added_tokens.json": (30, "ad6e3518e1ac75c1f277c3af874f8d73e62efe8bfb9ed78ff1745e6cffdd8318"),
    "model.safetensors": (1261938632, "4d1d6fbb543534ab32bcceac5f5a42052c7fde3d16a83cbbce858473d5735042"),
}
_EN_FILES = {
    "config.json": (2080, "ee3ec56cbfd5a0ad3fdbfdce5a947d3c235bf2c3318397ac663aded7054b9f40"),
    "vocab.json": (331, "26dc928520b2bde28e1c9e7fd425aae6b4eb40cd992bcb0bcc16ca6fada46491"),
    "model.safetensors": (1262070000, "ac97765319ad0f94f42e665adeae668c605ed8b119369586d2e5caaf2f4ead6d"),
}
TORCH = "torch==2.15.0"  # CPU wheels from download.pytorch.org; the GPU builds are several GB more
TORCH_INDEX = "https://download.pytorch.org/whl/cpu"
# onnxruntime-webgpu (23 MB) runs the RoFormer vocal separation on the graphics card (services/variants.py)
PIP = ["transformers>=5,<6", "numpy", "onnxruntime-webgpu"]
ENV_MIB = 1100
MODELS = {
    "ja": Model(
        "karaoke-timing", "Precise karaoke timing (yohane's aligner)",
        "Pasted Japanese lyrics: times each syllable to the singing (on a test song about twice as close to the "
        "sung onsets).",
        "NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn", "2ab2b5f46539ee284703c281f286b01d2410ee12",
        "CC BY-NC-SA 4.0 (non-commercial; base model facebook/mms-300m: CC BY-NC 4.0)", _JA_FILES),
    "en": Model(
        "karaoke-timing-en", "Precise karaoke timing, English songs (Echora's aligner)",
        "English songs: times each syllable to the singing, pasted lyrics or recognised ones.",
        "hcX02/echora-mms-300m-multilingual-lyrics-forced-aligner", "701595f1be1125cce835d4e32fd432358ea8ed9f",
        "personal, non-commercial use only (base model facebook/mms-300m: CC BY-NC 4.0)", _EN_FILES),
}
WORKER = Path(__file__).resolve().parent.parent / "workers" / "karaoke_align_worker.py"
READY = "kotowanko-ready"  # written last: a half-built environment never counts as installed
PAD = 2.0  # seconds of audio before the first line and after the last that the syllables may move into
MAX_SHIFT = 1.5  # a line whose new start is further than this from the lyric alignment's keeps the old timing
MIN_SCORE = -6.0  # mean log-probability of the aligned letters below which a line keeps our timing
# a line the aligner is this sure of may move further: the lyric alignment had put its start in silence (an
# instrumental bridge) or in sung parts missing from the sheet (measured: right lines -0.3…-0.8, while unheard
# chants and lines pulled into unlisted singing scored -1.8…-3.7)
TRUSTED_SCORE = -1.2


def model_dir(language: str = "ja") -> Path:
    return paths.data_dir() / "models" / MODELS[language].pack


def env_dir() -> Path:
    return paths.data_dir() / "runtime" / "karaoke-timing"


def python() -> Path:
    return env_dir() / "bin" / "python"


def installed(language: str = "ja") -> bool:
    d = model_dir(language)
    if language == "en" and gpu_python() is None:
        return False  # an environment from before English songs: installing the pack adds what is missing
    return (env_dir() / READY).is_file() and all((d / f).is_file() and (d / f).stat().st_size == size
                                                 for f, (size, _sha) in MODELS[language].files.items())


def enabled(language: str = "ja") -> bool:
    return installed(language) and (paths.load_config().get("lyrics") or {}).get("fine_timing", True) is not False


def install(progress=None, cancel: threading.Event | None = None, language: str = "ja") -> Path:
    """Download the model (pinned revision, checksums) and build the CPU PyTorch environment."""
    progress = progress or (lambda f, s: None)
    m, d = MODELS[language], model_dir(language)
    d.mkdir(parents=True, exist_ok=True)
    total = sum(size for size, _ in m.files.values())
    done = 0
    for name, (size, sha) in m.files.items():
        target = d / name
        if not (target.is_file() and target.stat().st_size == size):
            href = f"https://huggingface.co/{m.repo}/resolve/{m.revision}/{name}"
            _download(Asset("", name, size, sha, href=href), target,
                      lambda f, s, base=done, size=size: progress(0.7 * (base + f * size) / total, s), cancel)
        done += size
    (d / "SOURCE.txt").write_text(f"https://huggingface.co/{m.repo} (revision {m.revision})\nLicense: {m.license}\n",
                                  encoding="utf-8")
    if not (env_dir() / READY).is_file():
        _make_env(progress, cancel)
    elif _missing():
        progress(0.9, "adding " + " ".join(_missing()))
        _run(_pip() + _missing(), cancel)
        _mark_ready()
    progress(1.0, "installed")
    return d


def _missing() -> list[str]:
    """What an environment made by an earlier version lacks (its marker lists what was installed)."""
    have = (env_dir() / READY).read_text(encoding="utf-8")
    return [p for p in PIP if p not in have]


def _mark_ready() -> None:
    (env_dir() / READY).write_text(f"{TORCH} {' '.join(PIP)}\n", encoding="utf-8")


def gpu_python() -> Path | None:
    """The environment's Python when it can run ONNX models on the graphics card."""
    ready = env_dir() / READY
    return python() if ready.is_file() and "onnxruntime-webgpu" in ready.read_text(encoding="utf-8") else None


def _pip() -> list[str]:
    uv = shutil.which("uv")
    return [uv, "pip", "install", "--quiet", "--python", str(python())] if uv else \
        [str(python()), "-m", "pip", "install", "--quiet"]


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
        else:
            _run([shutil.which("python3") or "python3", "-m", "venv", str(env)], cancel)
        progress(0.75, "downloading PyTorch for the CPU (~200 MB)")
        _run(_pip() + ["--index-url", TORCH_INDEX, TORCH], cancel)
        progress(0.9, "downloading transformers")
        _run(_pip() + PIP, cancel)
    except BaseException:
        shutil.rmtree(env, ignore_errors=True)
        raise
    _mark_ready()


def packs() -> list:
    from .installers import Pack
    out = []
    env_ready = (env_dir() / READY).is_file()  # shared: the second pack needs only its weights
    for language, m in MODELS.items():
        mib = sum(size for size, _ in m.files.values()) / 2**20
        out.append(Pack(m.pack, m.title, m.purpose + " Runs in its own CPU PyTorch environment"
                        + (" (already here)" if env_ready else "") + "; needs ~8 GB of free memory for a 5-minute "
                        "song while it runs (~40 s). Non-commercial license.",
                        f"huggingface.co/{m.repo}" + ("" if env_ready else " · PyTorch (CPU) from "
                                                      "download.pytorch.org · transformers from PyPI"),
                        mib + (0 if env_ready else 300), mib + (0 if env_ready else ENV_MIB), m.license,
                        lambda language=language: installed(language),
                        lambda progress=None, cancel=None, language=language: install(progress, cancel, language)))
    return out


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


def listen(audio: Path, lines: list[dict], language: str, progress=None, cancel: threading.Event | None = None,
           pad: float = PAD, wildcard: float | None = None) -> tuple[list[dict | None], list[list[float]]]:
    """``lines``: {"start", "end", "units": [letters a–z of each syllable]}, all of the song's. Returns per line
    {"times": [s or None per unit], "ends": [the same for its last letter], "end": s, "score": mean log-probability of
    its letters}, or None. ``pad``: how far before
    the first line and after the last one the singing may be. ``wildcard``: let singing that is in none of the lines
    pass between them (the second result: [start, end] of each such stretch)."""
    from ..asr.runner import run_worker
    req = {"audio": str(audio), "model": str(model_dir(language)), "pad": pad, "wildcard": wildcard, "threads": os.cpu_count() or 4,
           "lines": [{"start": x["start"], "end": x["end"], "units": x["units"]} for x in lines]}
    done = run_worker(str(python()), str(WORKER), req,
                      lambda ev: progress(float(ev.get("fraction", 0)), ev.get("stage", ""))
                      if progress and ev.get("event") == "progress" else None, cancel, nice=10)
    return done["lines"], done.get("others") or []


def refine(audio: Path, lines: list[dict], progress=None, cancel: threading.Event | None = None) -> list[dict | None]:
    """The same for Japanese: "units" are kana, and lines the aligner gave up on or was unsure of are None (keep the
    old timing there)."""
    spelled = [dict(x, units=unit_romaji(x["units"])) for x in lines]
    out = []
    for x, r in zip(lines, listen(audio, spelled, "ja", progress, cancel)[0]):
        first = next((t for t in (r or {}).get("times", []) if t is not None), None)
        score = r.get("score", -99) if r else -99
        ok = first is not None and score >= MIN_SCORE and (abs(first - x["start"]) <= MAX_SHIFT
                                                           or score >= TRUSTED_SCORE)
        out.append(r if ok else None)
    return out
