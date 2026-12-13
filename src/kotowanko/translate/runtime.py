"""Import an existing llama.cpp build into Kotowanko's private runtime dir.

Builds stored on NTFS can carry ntfs-3g "IntxLNK" symlink stubs that the
in-kernel ntfs3 driver shows as tiny regular files, and NTFS mounts may strip
exec bits.  We copy the real ELF files, rebuild the symlinks, record SHA-256
provenance, and never modify the source directory.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

from .. import paths

ELF = b"\x7fELF"
INTX = b"IntxLNK\x01"
WANTED = ("llama-server",)


def runtime_root() -> Path:
    return paths.data_dir() / "runtime"


def _read_intx(path: Path) -> str | None:
    data = path.read_bytes()[:4096]
    if not data.startswith(INTX):
        return None
    return data[len(INTX):].decode("utf-16-le").rstrip("\x00")


def _resolve(src_dir: Path, name: str, depth: int = 0) -> tuple[Path, list[str]]:
    """Follow real or Interix symlinks to an ELF file; return it and the alias chain."""
    p = src_dir / name
    if depth > 8:
        raise RuntimeError(f"symlink loop at {p}")
    if p.is_symlink():
        target = os.readlink(p)
        f, chain = _resolve(src_dir, Path(target).name, depth + 1)
        return f, [name, *chain]
    target = _read_intx(p)
    if target is not None:
        f, chain = _resolve(src_dir, Path(target).name, depth + 1)
        return f, [name, *chain]
    with p.open("rb") as fh:
        if fh.read(4) != ELF:
            raise RuntimeError(f"{p} is neither ELF nor a symlink")
    return p, [name]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def import_llama_build(src_dir: Path, name: str = "llama.cpp") -> Path:
    src_dir = Path(src_dir).resolve()
    if not (src_dir / "llama-server").exists():
        raise FileNotFoundError(f"no llama-server in {src_dir}")
    dest = runtime_root() / name
    tmp = dest.with_name(dest.name + ".importing")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    copied: dict[str, str] = {}
    links: dict[str, str] = {}
    for entry in sorted(src_dir.iterdir()):
        if not entry.is_file() and not entry.is_symlink():
            continue
        if not (entry.name.startswith("lib") and ".so" in entry.name) and entry.name not in WANTED:
            continue
        real, chain = _resolve(src_dir, entry.name)
        if real.name not in copied:
            shutil.copy2(real, tmp / real.name)
            copied[real.name] = _sha256(tmp / real.name)
        if entry.name != real.name:
            links[entry.name] = real.name
    for alias, target in links.items():
        (tmp / alias).symlink_to(target)
    os.chmod(tmp / "llama-server", 0o755)
    manifest = {
        "source": str(src_dir), "imported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": copied, "symlinks": links,
        "note": "copied from an existing local build; source left untouched",
    }
    (tmp / "kotowanko-runtime.json").write_text(json.dumps(manifest, indent=2))
    if dest.exists():
        shutil.rmtree(dest)
    tmp.rename(dest)
    return dest


def llama_server_path(name: str = "llama.cpp") -> Path | None:
    p = runtime_root() / name / "llama-server"
    return p if p.is_file() and os.access(p, os.X_OK) else None
