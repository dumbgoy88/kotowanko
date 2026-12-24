"""Environment diagnostics with an optional small real inference."""

from __future__ import annotations

import ctypes.util
import glob
import os
import re
import shutil
import subprocess
import tempfile
import threading
import wave
from fractions import Fraction
from pathlib import Path

from . import paths
from .asr import engines
from .asr.runner import WorkerError, run_worker


def _run(cmd: list[str], timeout: int = 20) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                              encoding="utf-8", errors="replace").stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def gpu_info() -> dict:
    out = {"vulkan_devices": [], "drm": [], "rocm": None}
    summary = _run(["vulkaninfo", "--summary"]) if shutil.which("vulkaninfo") else ""
    for name, drv in re.findall(r"deviceName\s*=\s*(.+?)\n.*?driverName\s*=\s*(\S+)", summary, re.S):
        out["vulkan_devices"].append({"name": name.strip(), "driver": drv})
    for card in sorted(glob.glob("/sys/class/drm/card[0-9]")):
        dev = Path(card) / "device"
        try:
            total = int((dev / "mem_info_vram_total").read_text())
            used = int((dev / "mem_info_vram_used").read_text())
        except (OSError, ValueError):
            continue
        busy = None
        try:
            busy = int((dev / "gpu_busy_percent").read_text())
        except (OSError, ValueError):
            pass
        out["drm"].append({"card": Path(card).name, "vram_total_mb": total // 2**20,
                           "vram_used_mb": used // 2**20, "busy_percent": busy})
    rocm = [p for p in ("/opt/rocm", "/opt/rocm/bin/rocminfo") if Path(p).exists()]
    out["rocm"] = {"system_rocm": bool(rocm),
                   "note": "no system ROCm; ROCm PyTorch may exist inside other venvs" if not rocm else ""}
    return out


def memory_info() -> dict:
    info = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            if k in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
                info[k] = int(v.split()[0]) // 1024
    except OSError:
        pass
    return {k + "_mb": v for k, v in info.items()}


def ffmpeg_info() -> dict:
    ff = shutil.which("ffmpeg")
    if not ff:
        return {"ok": False, "error": "ffmpeg not found"}
    ver = _run([ff, "-hide_banner", "-version"]).splitlines()
    enc = _run([ff, "-hide_banner", "-encoders"])
    hw = sorted(set(re.findall(r"\s(\w+_(?:vaapi|amf|vulkan|qsv|nvenc))\s", enc)))
    return {"ok": True, "version": ver[0] if ver else "?", "ffprobe": bool(shutil.which("ffprobe")),
            "hw_encoders_compiled": hw,
            "note": "compiled-in encoders are not verified to work until a test encode runs"}


def libmpv_info() -> dict:
    name = ctypes.util.find_library("mpv")
    return {"ok": bool(name), "library": name}


def storage_info() -> dict:
    out = {}
    for label, p in (("data", paths.data_dir()), ("cache", paths.cache_dir())):
        probe = p
        while not probe.exists():
            probe = probe.parent
        st = os.statvfs(probe)
        out[label] = {"path": str(p), "free_gb": round(st.f_bavail * st.f_frsize / 2**30, 1)}
    return out


def _synthetic_wav(path: Path, seconds: float = 3.0) -> None:
    import math
    import struct
    sr = 16000
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        frames = bytearray()
        for i in range(int(sr * seconds)):
            v = 0.2 * math.sin(2 * math.pi * 220 * i / sr) * (1 if (i // 4000) % 2 == 0 else 0)
            frames += struct.pack("<h", int(v * 32767))
        w.writeframes(bytes(frames))


def inference_check(model_id: str, sample: Path | None = None, seconds: float = 10.0) -> dict:
    """Run the real worker on a short input and report what actually happened."""
    cfg = paths.load_config()
    model = engines.find_model(model_id, cfg)
    eng = engines.engine(model.engine, cfg)
    if not eng.available:
        return {"ok": False, "model": model_id, "error": eng.reason}
    with tempfile.TemporaryDirectory(prefix="kotowanko-doctor-") as td:
        wav = Path(td) / "probe.wav"
        if sample:
            from .media.extract import extract_audio
            from .media.probe import probe
            info = probe(sample)
            ex = extract_audio(info, info.default_audio(), Fraction(0), Fraction(seconds), out_dir=Path(td))
            wav = ex.path
            input_desc = f"first {seconds:g}s of {Path(sample).name}"
        else:
            _synthetic_wav(wav)
            input_desc = "3 s synthetic tone (not speech): measures loading and backend only"
        threads = max(1, (os.cpu_count() or 4) // 2)
        events: list[dict] = []
        if model.engine == "faster-whisper":
            req = {"mode": "transcribe", "audio": str(wav), "model": model.path, "language": "ja",
                   "compute_type": "int8", "device": "cpu", "beam_size": 1, "best_of": 1,
                   "temperature": [0.0], "vad": False, "word_timestamps": False, "threads": threads}
        elif model.engine == "haas":
            req = {"audio": str(wav), "model": model.path, "runtime": model.files.get("runtime"), "threads": threads}
        else:
            req = {"audio": str(wav), "model": model.files, "threads": threads,
                   "decoding_method": "greedy_search"}
        try:
            done = run_worker(eng.python, eng.worker, req, events.append, threading.Event(), threads=threads)
        except WorkerError as exc:
            return {"ok": False, "model": model_id, "error": str(exc), "stderr": exc.stderr_tail[-1500:]}
    usage = done.get("usage") or {}
    wall = usage.get("wall_s") or 1
    backend = done.get("backend") or {}
    texts = [e.get("text", "") for e in events if e.get("event") == "segment"]
    return {
        "ok": True, "model": model_id, "input": input_desc,
        "backend": backend,
        "gpu_offload": bool(backend.get("gpu")),
        "fallback": "CPU only — this engine build has no AMD GPU backend" if not backend.get("gpu") else "",
        "load_s": done.get("load_s"), "decode_s": done.get("decode_s"), "rtf": done.get("rtf"),
        "cpu_cores_busy_avg": round((usage.get("cpu_user_s", 0) + usage.get("cpu_sys_s", 0)) / wall, 2),
        "peak_rss_mb": usage.get("peak_rss_mb"), "threads": threads,
        "text": "".join(texts)[:200],
    }


def _morph_info() -> dict:
    from .japanese import morph
    ok, where = morph.available()
    info = {"ok": ok, "detail": where}
    if ok:
        from .services.romanize import romanize_text
        info["dictionary"] = morph.dictionary_version()
        info["sample"] = romanize_text("昨日、学校に行かなかった。")
        info["sample_ok"] = info["sample"] == "Kinō, gakkō ni ikanakatta."
    return info


def run_doctor(inference: bool = False, model_ids: list[str] | None = None,
               sample: Path | None = None) -> dict:
    cfg = paths.load_config()
    eng = [e.__dict__ for e in engines.engines(cfg)]
    models = [m.to_json() for m in engines.discover_models(cfg)]
    report = {
        "ffmpeg": ffmpeg_info(), "libmpv": libmpv_info(), "gpu": gpu_info(), "memory": memory_info(),
        "storage": storage_info(), "engines": eng, "models": models, "inference": [],
        "morphology": _morph_info(),
        "network": "Kotowanko makes no network requests; workers run with HF_HUB_OFFLINE=1",
    }
    if inference:
        ids = model_ids or [m["id"] for m in models]
        for mid in ids:
            report["inference"].append(inference_check(mid, sample))
    problems = []
    if not report["ffmpeg"].get("ok"):
        problems.append("ffmpeg missing")
    if not report["libmpv"]["ok"]:
        problems.append("libmpv missing (playback disabled)")
    if not any(e["available"] for e in eng):
        problems.append("no recognition engine available")
    if not models:
        problems.append("no recognition weights found")
    for inf in report["inference"]:
        if not inf.get("ok"):
            problems.append(f"inference failed for {inf.get('model')}")
    report["problems"] = problems
    report["ok"] = not problems
    return report
