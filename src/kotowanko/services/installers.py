"""Optional data packs the user can install explicitly (never automatically).

Each pack states its source, download size, disk use and license before anything is fetched; the
GUI and CLI show that and ask first. Packs install into the XDG data directory.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Callable

ProgressFn = Callable[[float, str], None]


@dataclass
class Pack:
    id: str
    title: str
    purpose: str
    source: str
    download_mib: float
    disk_mib: float
    license: str
    installed: Callable[[], bool]
    install: Callable[[ProgressFn | None, threading.Event | None], object]

    def describe(self) -> str:
        return (f"{self.title}\n{self.purpose}\n\nSource: {self.source}\nDownload: about {_size(self.download_mib)} · "
                f"on disk about {_size(self.disk_mib)}\nLicense: {self.license}")


def _size(mib: float) -> str:
    return f"{mib:.0f} MiB" if mib >= 1 else f"{mib * 1024:.0f} KiB"


def _unidic_installed() -> bool:
    from ..japanese import morph
    return morph.available()[0]


def _unidic_install(progress=None, cancel=None):
    from ..japanese import morph
    return morph.install_unidic(progress=progress)


def _dict_installed() -> bool:
    from ..japanese import dictionary
    return dictionary.available()[0]


def _dict_install(progress=None, cancel=None):
    from ..japanese import dictionary
    return dictionary.install(progress=progress, cancel=cancel)


def packs() -> list[Pack]:
    from ..japanese import dictionary, morph
    info = morph.UNIDIC_INFO
    out = [
        Pack("unidic", "UniDic 3.1 (readings, romaji, names)", "Word segmentation and readings for romaji, kana, "
             "the name glossary and the words panel.", info["source"], info["download_bytes"] / 2**20,
             info["disk_mib"], info["license"], _unidic_installed, _unidic_install),
        Pack("dictionary", "Offline dictionary (JMdict, KANJIDIC2, JMnedict)", "Click a word for its meaning, "
             "kanji details, name readings; Anki export.", "EDRDG (ftp.edrdg.org/pub/Nihongo)",
             sum(size for _name, size in dictionary.SOURCES.values()) / 2**20, 235, "CC BY-SA 4.0 (EDRDG)",
             _dict_installed, _dict_install),
    ]
    try:
        from . import speech_models
        out += speech_models.packs()
    except ImportError:
        pass
    from . import karaoke_timing
    out.append(karaoke_timing.pack())
    return out


def get(pack_id: str) -> Pack:
    for p in packs():
        if p.id == pack_id:
            return p
    raise KeyError(f"unknown data pack {pack_id!r}; choose from {', '.join(p.id for p in packs())}")
