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
        "purpose": "Songs: cleaner vocals to hear and time the lyrics, and the music without the singer for karaoke "
                   "videos. Under a minute a song on the graphics card with a karaoke timing pack, else about twice the "
                   "song's length on the CPU.",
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


# Haas-ja: the weights (Hugging Face) and the few files of its own ONNX runtime (GitHub), both at fixed revisions
_HAAS_WEIGHTS = "https://huggingface.co/third-intelligence/Haas-ja-v1.5-ONNX/resolve/c456bae7792f550169e40c6141ce311f112795c7/Haas-ja-v1.5-int8/"
_HAAS_CODE = "https://raw.githubusercontent.com/third-intelligence/Haas-ASR/e8764a8b01a3db66b1260eb43b424c3a3536828a/"
_HAAS_FILES = [
    ("config.json", 829,
     "e3ccbbed7eb0e69088bfe80bf33a5daa1784875af8fda99095614c22bcd5c7b9"),
    ("decoder.bin", 25019004,
     "204b6001f3b2e7b7bd0e1092f74b2ce65eac72ba6fb7016ea93a9c59aa74a02a"),
    ("encoder.onnx", 1046376,
     "b273cdd8d185dfcac1814fde5bf7065af3f0f98fd699ddc6eb796c31fbbd80a1"),
    ("encoder_weights.bin", 655100928,
     "5bdc29727071800d5164282b04024703d8bda5e4eeae5b8d5db9a57f3fc9072d"),
    ("mel_filterbank.f32", 131584,
     "eb5cf9eb93b8038062ebc849b14ec85098abe1c915bc22262be8ad336bcf563a"),
    ("mel_window.f32", 1600,
     "6a66c2c694505b41b8987c4885a618e1a32612b43a4935a208a3c9c956b22d02"),
    ("tokenizer.json", 405686,
     "84b89b105a1fad5df41331da14326f3edb80ecb9970a9bda5f1892b5c278a832"),
    ("vocab.json", 23661,
     "156c91933e9297a962ace483cf6a82af744e973c68ed6087b9b283ea0ed5c0d0"),
]
_HAAS_RUNTIME = [
    ("ondevice/common/__init__.py", 788,
     "8efedf7cca22143216192db5ce4d9a84c0929661b4320229e936efa9b7f058c0"),
    ("ondevice/common/decoder.py", 15280,
     "d7c02677fbb5dc9e6a0d5b8c962b2556bfaf9545b874a10936fc8418da753826"),
    ("ondevice/common/runtime.py", 11553,
     "3d34928b9ba0b6ae19716ef0d02dcaae875715b81e90c02f4bd0c5fd8da47922"),
    ("ondevice/onnx/__init__.py", 387,
     "df46d290b9a809759452e995f86bb0537172b5777817443fb47b30b543c29ade"),
    ("ondevice/onnx/boosting.py", 27143,
     "009bb56df26418d48680cfd9657e4dcedf4fc9e7f10baa2c02389875813b121a"),
    ("ondevice/onnx/decoder.py", 3916,
     "ed1e31134ce3836c4aa92a4486488d7ede44044093fac8f05fbaaa7750fea856"),
    ("ondevice/onnx/run.py", 27932,
     "ba2ff7a155cf991d4a767c4d722df0d0ea2b3bde24cd91967ea0b5e781688b3b"),
]
PACKS["haas-ja"] = {
    "title": "Haas-ja v1.5 (Japanese recognition)",
    "purpose": "The most accurate recogniser measured here, and fast (about a minute an episode): on eight anime "
               "episodes it misheard 14% of the sounds by itself, against 17.6% for ReazonSpeech and 14.7% for the "
               "slow three-recogniser recheck. Writes punctuation.",
    "license": "Apache-2.0 (third-intelligence/Haas-ja-v1.5)",
    "host": "huggingface.co/third-intelligence/Haas-ja-v1.5-ONNX and github.com/third-intelligence/Haas-ASR",
    "assets": {name: Asset("", name, size, sha, href=base + name)
               for base, files in ((_HAAS_WEIGHTS, _HAAS_FILES), (_HAAS_CODE, _HAAS_RUNTIME))
               for name, size, sha in files},
}


HAAS_WEIGHTS = tuple(name for name, *_ in _HAAS_FILES)  # what a folder of other weights for the same model must hold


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
            dl.parent.mkdir(parents=True, exist_ok=True)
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
