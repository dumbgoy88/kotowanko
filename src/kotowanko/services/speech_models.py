"""Small sherpa-onnx model packs for diarization, speech enhancement and vocal separation.

Installed only on request (see services/installers.py), from the official k2-fsa/sherpa-onnx GitHub
releases, into ``$XDG_DATA_HOME/kotowanko/models/sherpa/<pack>``. Sizes (and SHA-256 where the
release publishes one) are checked; archives are extracted with path checks.
"""

from __future__ import annotations

import hashlib
import shutil
import tarfile
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .. import __version__, paths

BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download"


@dataclass(frozen=True)
class Asset:
    tag: str
    name: str
    size: int
    sha256: str = ""
    member: str = ""  # file wanted inside a .tar.bz2 (relative path)
    href: str = ""  # full download URL when not a sherpa-onnx release asset

    @property
    def url(self) -> str:
        return self.href or f"{BASE}/{self.tag}/{self.name}"


PACKS: dict[str, dict] = {
    "diarization": {
        "title": "Speaker diarization (who speaks when)",
        "purpose": "Labels lines by speaker; the translator sees who talks to whom.",
        "license": "pyannote segmentation 3.0: MIT · 3D-Speaker CAM++: Apache-2.0",
        "assets": {
            "segmentation": Asset("speaker-segmentation-models", "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
                                  6958444, member="sherpa-onnx-pyannote-segmentation-3-0/model.onnx"),
            "embedding": Asset("speaker-recongition-models",
                               "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx", 28281165,
                               "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b"),
        },
    },
    "enhancement": {
        "title": "Speech enhancement (denoise)",
        "purpose": "Cleaner audio variants for hard-to-hear lines (\"try harder\" on a line).",
        "license": "GTCRN: MIT · DPDFNet: Apache-2.0 (Ceva)",
        "assets": {
            "gtcrn": Asset("speech-enhancement-models", "gtcrn_simple.onnx", 535638),
            "dpdfnet": Asset("speech-enhancement-models", "dpdfnet2.onnx", 10249356,
                             "ce35d6025fc71df0ef10d1540e1b7916837bbfe5f6896deb744508d2cad487a9"),
        },
    },
    "separation": {
        "title": "Vocal separation (Spleeter 2 stems)",
        "purpose": "Separates voices from music before recognition: lyrics mode, and one-step subtitles "
                   "(ReazonSpeech), where it halved the dialogue missed under music on anime (~1 min an episode).",
        "license": "Spleeter (Deezer): MIT",
        "assets": {
            "vocals": Asset("source-separation-models", "sherpa-onnx-spleeter-2stems-fp16.tar.bz2", 35271738,
                            member="sherpa-onnx-spleeter-2stems-fp16/vocals.fp16.onnx"),
            "accompaniment": Asset("source-separation-models", "sherpa-onnx-spleeter-2stems-fp16.tar.bz2", 35271738,
                                   member="sherpa-onnx-spleeter-2stems-fp16/accompaniment.fp16.onnx"),
        },
    },
    "separation-hq": {
        "title": "Vocal separation, high quality (Mel-Band RoFormer)",
        "purpose": "Lyrics mode, optional: cleaner vocals than Spleeter, but on a test song it didn't improve "
                   "the final lyrics and took ~9 min on the CPU (vs ~1). Turn on with \"lyrics\": "
                   "{\"separator\": \"roformer\"} in config.json.",
        "license": "MIT (weights: Kimberley Jensen \"Kim Vocal 2\"; ONNX conversion: audiojs/mel-roformer)",
        "host": "huggingface.co/audiojs/mel-roformer",
        "assets": {
            "model": Asset("", "mel-roformer.fp16.onnx", 464050097,
                           "adcbbb826f12453fbb86652b503242d565a9c81cdef1bca2fe0e54752eba91ef",
                           href="https://huggingface.co/audiojs/mel-roformer/resolve/main/mel-roformer.fp16.onnx"),
        },
    },
    "ten-vad": {
        "title": "TEN VAD (voice detection)",
        "purpose": "A voice detector for second listen: on the separated voices it finds missed speech better than "
                   "the bundled Silero. On eight anime episodes, missed lines 458 → 423 and fewer misheard sounds.",
        "license": "Apache-2.0 with extra conditions from Agora (TEN-framework/ten-vad): not to be deployed in a way "
                   "that competes with Agora's offerings; for your own application and its direct users. "
                   "\"Powered by ten-vad\". Kotowanko does not ship it: you download it here.",
        "host": "github.com/k2-fsa/sherpa-onnx (asr-models release: TEN's model with sherpa-onnx metadata)",
        "assets": {"model": Asset("asr-models", "ten-vad.onnx", 332211,
                                  "718cb7eef47e3cf5ddbe7e967a7503f46b8b469c0706872f494dfa921b486206")},
    },
    "anime-whisper": {
        "title": "anime-whisper (consensus recognition)",
        "purpose": "A Whisper model fine-tuned on anime and game voices. `kotowanko consensus` hears every line with "
                   "it and with Whisper large-v3 and keeps the version the recognisers agree on: on eight anime "
                   "episodes, misheard sounds fell from 17.6% to 14.7% (lines cut at the captions). Slow: "
                   "about 20 CPU-minutes an episode.",
        "license": "MIT (litagin/anime-whisper; CTranslate2 conversion: quantumcookie/anime-whisper-ct2-fp16)",
        "host": "huggingface.co/quantumcookie/anime-whisper-ct2-fp16",
        "assets": {role: Asset("", name, size, sha, href="https://huggingface.co/quantumcookie/anime-whisper-ct2-fp16/"
                                                          "resolve/8ad0b0053dd0af6e108eea290e6f50a3aea49008/" + name)
                   for role, name, size, sha in [
                       ("model", "model.bin", 1512927867,
                        "3a20db4ea35c80e0e4302565560de93af7191b24c9e4dcfa67411ce33bc67d7e"),
                       ("config", "config.json", 2394,
                        "a9306624f5ec14270a014b647e5c316b6e03a662c369758d1b90697a7b0655b9"),
                       ("tokenizer", "tokenizer.json", 2481381,
                        "f70c9740a90657b489cf05b0fa0605c1d497db542f11a70a8cc80a025c94c7d8"),
                       ("vocabulary", "vocabulary.json", 1068114,
                        "c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1"),
                       ("preprocessor", "preprocessor_config.json", 340,
                        "7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711")]},
    },
}


def pack_dir(pack: str) -> Path:
    return paths.data_dir() / "models" / "sherpa" / pack


def model_paths(pack: str) -> dict[str, Path]:
    """Installed files of a pack (raises FileNotFoundError if missing)."""
    d = pack_dir(pack)
    out = {}
    for role, a in PACKS[pack]["assets"].items():
        p = d / (Path(a.member).name if a.member else a.name)
        if not p.is_file():
            raise FileNotFoundError(f"{PACKS[pack]['title']} is not installed (Models page → Data packs, or "
                                    f"`kotowanko models install {pack}`)")
        out[role] = p
    return out


def installed(pack: str) -> bool:
    try:
        model_paths(pack)
        return True
    except FileNotFoundError:
        return False


def _download(a: Asset, dest: Path, progress=None, cancel: threading.Event | None = None) -> Path:
    part = dest.with_suffix(dest.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have > a.size:
        part.unlink()
        have = 0
    if have < a.size:
        req = urllib.request.Request(a.url, headers={"User-Agent": f"Kotowanko/{__version__}",
                                                     **({"Range": f"bytes={have}-"} if have else {})})
        with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab" if have else "wb") as f:
            if have and r.status != 206:  # server ignored the range: start over
                f.truncate(0)
                have = 0
            while True:
                if cancel is not None and cancel.is_set():
                    raise InterruptedError("cancelled")
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                have += len(chunk)
                if progress:
                    progress(min(1.0, have / a.size), f"downloading {a.name}")
    if part.stat().st_size != a.size:
        raise OSError(f"{a.name}: got {part.stat().st_size} bytes, expected {a.size}")
    if a.sha256:
        h = hashlib.sha256()
        with open(part, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        if h.hexdigest() != a.sha256:
            part.unlink()
            raise OSError(f"{a.name}: checksum mismatch")
    part.replace(dest)
    return dest


def _extract_member(archive: Path, member: str, dest: Path) -> None:
    with tarfile.open(archive, "r:bz2") as tf:
        info = tf.getmember(member)
        if not info.isfile() or ".." in Path(member).parts or Path(member).is_absolute():
            raise OSError(f"unexpected archive entry {member}")
        src = tf.extractfile(info)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        with open(tmp, "wb") as out:
            shutil.copyfileobj(src, out)
        tmp.replace(dest)


def install(pack: str, progress=None, cancel: threading.Event | None = None) -> dict[str, Path]:
    d = pack_dir(pack)
    d.mkdir(parents=True, exist_ok=True)
    fetched: dict[str, Path] = {}
    assets = PACKS[pack]["assets"]
    for role, a in assets.items():
        target = d / (Path(a.member).name if a.member else a.name)
        if target.is_file():
            continue
        if a.name not in fetched:
            dl = d / a.name
            fetched[a.name] = dl if dl.is_file() and dl.stat().st_size == a.size else _download(a, dl, progress, cancel)
        if a.member:
            _extract_member(fetched[a.name], a.member, target)
    for name, p in fetched.items():  # archives are not needed after extraction
        if name.endswith(".tar.bz2"):
            p.unlink(missing_ok=True)
    (d / "SOURCE.txt").write_text("\n".join(f"{a.url}  ({a.size} bytes)" for a in assets.values()) +
                                  f"\nLicense: {PACKS[pack]['license']}\n", encoding="utf-8")
    return model_paths(pack)


def packs():
    from .installers import Pack
    out = []
    for pid, p in PACKS.items():
        sizes = {a.name: a.size for a in p["assets"].values()}
        mib = sum(sizes.values()) / 2**20
        out.append(Pack(pid, p["title"], p["purpose"], p.get("host", "github.com/k2-fsa/sherpa-onnx releases"), mib, mib,
                        p["license"], lambda pid=pid: installed(pid),
                        lambda progress=None, cancel=None, pid=pid: install(pid, progress, cancel)))
    return out
