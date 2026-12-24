"""Discovery of installed recognition engines and weights.

Nothing here downloads anything.  Engines are existing Python environments we
drive as isolated worker processes; weights are found in the Hugging Face
cache and user-configured directories.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .. import paths

WORKER_DIR = Path(__file__).resolve().parent.parent / "workers"


@dataclass
class ModelEntry:
    id: str  # stable id, e.g. "fw:large-v3"
    engine: str
    name: str
    path: str
    format: str
    quantization: str
    size_bytes: int
    source: str  # where it was found
    license: str = "unknown"
    notes: str = ""
    files: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return asdict(self)


@dataclass
class EngineInfo:
    id: str
    label: str
    python: str
    worker: str
    available: bool
    reason: str = ""
    backends: list[str] = field(default_factory=list)


def _dir_size(p: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(p, followlinks=False):
        for f in files:
            fp = Path(root) / f
            try:
                total += fp.resolve().stat().st_size  # HF snapshots are symlinks to blobs
            except OSError:
                pass
    return total


def _hf_snapshots(cache: Path, repo_dir: str) -> list[Path]:
    snap = cache / repo_dir / "snapshots"
    if not snap.is_dir():
        return []
    return sorted((p for p in snap.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True)


def _ct2_quant(path: Path) -> str:
    try:
        cfg = json.loads((path / "config.json").read_text())
    except (OSError, json.JSONDecodeError):
        cfg = {}
    # CT2 stores the weight type in model.bin; converted Systran repos are float16.
    return cfg.get("quantization") or "float16 (converted; run as int8 on CPU)"


KNOWN_LICENSES = {
    "Systran/faster-whisper": "MIT (OpenAI Whisper weights)",
    "kotoba-tech/kotoba-whisper": "Apache-2.0",
    "reazon-research/reazonspeech-k2-v2": "Apache-2.0",
}


def _license_for(repo: str) -> str:
    for prefix, lic in KNOWN_LICENSES.items():
        if repo.startswith(prefix):
            return lic
    return "check model card"


def discover_models(cfg: dict | None = None) -> list[ModelEntry]:
    cfg = cfg or paths.load_config()
    cache = paths.expand(cfg.get("hf_cache", "~/.cache/huggingface/hub"))
    out: list[ModelEntry] = []
    seen: set[str] = set()
    if cache.is_dir():
        for repo_dir in sorted(p.name for p in cache.iterdir() if p.name.startswith("models--")):
            repo = repo_dir[len("models--"):].replace("--", "/")
            for snap in _hf_snapshots(cache, repo_dir)[:1]:
                files = {p.name for p in snap.iterdir()}
                if {"model.bin", "config.json"} <= files and ("tokenizer.json" in files or "vocabulary.txt" in files
                                                               or "vocabulary.json" in files):
                    name = repo.split("/")[-1].removeprefix("faster-whisper-")
                    mid = f"fw:{name}"
                    if mid in seen:
                        continue
                    seen.add(mid)
                    out.append(ModelEntry(
                        id=mid, engine="faster-whisper", name=f"Whisper {name} (CTranslate2)",
                        path=str(snap), format="CTranslate2", quantization=_ct2_quant(snap),
                        size_bytes=_dir_size(snap), source=f"HF cache: {repo}",
                        license=_license_for(repo)))
                elif "reazonspeech-k2" in repo and "tokens.txt" in files:
                    enc = next((f for f in files if f.startswith("encoder") and f.endswith(".onnx")
                                and "int8" not in f), None)
                    dec = next((f for f in files if f.startswith("decoder") and f.endswith(".onnx")
                                and "int8" not in f), None)
                    joi = next((f for f in files if f.startswith("joiner") and f.endswith(".onnx")
                                and "int8" not in f), None)
                    if enc and dec and joi:
                        out.append(ModelEntry(
                            id="reazon:k2-v2", engine="reazonspeech-k2", name="ReazonSpeech k2 v2",
                            path=str(snap), format="ONNX transducer", quantization="float32",
                            size_bytes=_dir_size(snap), source=f"HF cache: {repo}",
                            license=_license_for(repo),
                            files={"encoder": str(snap / enc), "decoder": str(snap / dec),
                                   "joiner": str(snap / joi), "tokens": str(snap / "tokens.txt")}))
    from ..services import speech_models
    if speech_models.installed("haas-ja"):
        pack = d = speech_models.pack_dir("haas-ja")
        name, source = "Haas-ja v1.5", "data pack haas-ja"
        if cfg.get("haas_weights"):  # the same model trained further: its weights, still run by the pack's own code
            own = paths.expand(cfg["haas_weights"])
            missing = [f for f in speech_models.HAAS_WEIGHTS if not (own / f).is_file()]
            if missing:
                name += f" (own weights unusable, {missing[0]} missing in {own}: the original)"
            else:
                d, name, source = own, "Haas-ja v1.5, own weights", "haas_weights in the settings"
        out.append(ModelEntry(id="haas:ja-v1.5", engine="haas", name=name, path=str(d),
                              format="ONNX transducer", quantization="int8", size_bytes=_dir_size(d),
                              source=source, license="Apache-2.0", files={"runtime": str(pack)}))
    for extra in cfg.get("model_dirs", []):
        root = paths.expand(extra)
        if not root.is_dir():
            continue
        for cand in [root, *[p for p in root.iterdir() if p.is_dir()]]:
            if (cand / "model.bin").is_file() and (cand / "config.json").is_file():
                mid = f"fw:{cand.name}"
                if mid not in seen:
                    seen.add(mid)
                    out.append(ModelEntry(id=mid, engine="faster-whisper", name=f"{cand.name} (CTranslate2)",
                                          path=str(cand), format="CTranslate2", quantization=_ct2_quant(cand),
                                          size_bytes=_dir_size(cand), source=f"model dir: {root}"))
    return out


def engines(cfg: dict | None = None) -> list[EngineInfo]:
    cfg = cfg or paths.load_config()
    result = []
    specs = [
        ("faster-whisper", "faster-whisper (CTranslate2)", "fw_worker.py", ["cpu-int8"]),
        ("reazonspeech-k2", "ReazonSpeech k2 (sherpa-onnx)", "reazon_worker.py", ["cpu"]),
        ("haas", "Haas-ja (ONNX Runtime)", "haas_worker.py", ["cpu"]),
    ]
    for eid, label, script, backends in specs:
        # Haas needs only onnxruntime and NumPy, which the Whisper environment has
        own = cfg["workers"].get(eid) or (cfg["workers"].get("faster-whisper", {}) if eid == "haas" else {})
        py = paths.expand(own.get("python", ""))
        ok = py.is_file() and os.access(py, os.X_OK)
        result.append(EngineInfo(id=eid, label=label, python=str(py), worker=str(WORKER_DIR / script),
                                 available=ok, reason="" if ok else f"interpreter not found: {py}",
                                 backends=backends))
    return result


def engine(eid: str, cfg: dict | None = None) -> EngineInfo:
    for e in engines(cfg):
        if e.id == eid:
            return e
    raise KeyError(eid)


def find_model(model_id: str, cfg: dict | None = None) -> ModelEntry:
    for m in discover_models(cfg):
        if m.id == model_id:
            return m
    raise KeyError(f"model {model_id} is not installed (see `kotowanko models list`)")
