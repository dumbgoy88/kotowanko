"""XDG locations and the small user configuration file."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

APP = "kotowanko"


def _xdg(var: str, fallback: str) -> Path:
    value = os.environ.get(var)
    return Path(value) if value and Path(value).is_absolute() else Path.home() / fallback


def config_dir() -> Path:
    return _xdg("XDG_CONFIG_HOME", ".config") / APP


def data_dir() -> Path:
    return _xdg("XDG_DATA_HOME", ".local/share") / APP


def cache_dir() -> Path:
    return _xdg("XDG_CACHE_HOME", ".cache") / APP


def state_dir() -> Path:
    return _xdg("XDG_STATE_HOME", ".local/state") / APP


def audio_cache_dir() -> Path:
    return cache_dir() / "audio"


def projects_dir() -> Path:
    return data_dir() / "projects"


def videos_dir() -> Path:
    """The user's Videos folder, whatever it is called."""
    try:
        listed = (_xdg("XDG_CONFIG_HOME", ".config") / "user-dirs.dirs").read_text(encoding="utf-8")
    except OSError:
        listed = ""
    found = re.search(r'^XDG_VIDEOS_DIR="(.+)"', listed, re.M)
    path = Path(found[1].replace("$HOME", str(Path.home()))) if found else Path.home()
    return path if path.is_absolute() and path != Path.home() else Path.home() / "Videos"


def config_path() -> Path:
    return config_dir() / "config.json"


DEFAULT_CONFIG: dict = {
    # Existing interpreters reused as isolated workers (never modified by us).
    "workers": {
        "faster-whisper": {"python": "~/.venvs/whisper/bin/python"},
        "reazonspeech-k2": {"python": "~/.venvs/reazonspeech/bin/python"},
    },
    # Extra directories scanned for model weights in addition to the HF cache.
    "model_dirs": [],
    "hf_cache": "~/.cache/huggingface/hub",
    "cpu_threads": 0,  # 0 = auto (physical cores)
    "unknown_marker": "[聞き取り不能]",
    # Unload the translation model and close the GUI after this many hours unused (0 = never).
    "idle_hours": 3,
}


def load_config() -> dict:
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    path = config_path()
    if path.is_file():
        try:
            user = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            user = {}
        _merge(cfg, user)
    return cfg


def idle_seconds(cfg: dict | None = None) -> float | None:
    """Idle limit in seconds, or None when idle shutdown is disabled."""
    cfg = cfg or load_config()
    try:
        hours = float(cfg.get("idle_hours", 3))
    except (TypeError, ValueError):
        hours = 3.0
    return hours * 3600 if hours > 0 else None


def save_config(cfg: dict) -> None:
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _merge(base: dict, extra: dict) -> None:
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value


def expand(p: str | os.PathLike) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(p))))
