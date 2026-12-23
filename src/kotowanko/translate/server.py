"""Translator models and a managed llama.cpp server (load on demand, unload after)."""

from __future__ import annotations

import glob
import os
import re
import signal
import socket
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from .. import paths
from .providers import Endpoint, JsonBatchTranslator, PlamoTranslator, ProviderError, Translator, wait_ready
from .runtime import runtime_root


@dataclass
class TranslatorModel:
    id: str
    # "gguf" (we start llama-server), "endpoint" (already running server), "cli" (hosted, see hosted.py) or
    # "vote" (several of the others in turn, services/vote.py)
    kind: str
    format: str  # "plamo" or "json-batch"
    gguf: str | None = None
    runtime: str = "llama.cpp-plamo"
    context: int = 8192
    url: str | None = None
    remote_model: str | None = None
    license: str = "check model card"
    label: str = ""
    n_cpu_moe: int = 0  # MoE models bigger than VRAM: keep the expert weights of the first N layers in RAM
    # models bigger than free VRAM: let llama-server put as much as fits on the GPU and the rest in RAM
    # (--fit). Loaded without mmap and with large batches: prompt reading went from 51 to ~2,500 tokens/s
    # for Qwen3-30B-A3B on a 16 GB card.
    fit_memory: bool = False
    lora: str | None = None  # a trained add-on for the weights (GGUF LoRA)
    server_args: list[str] = field(default_factory=list)  # more llama-server options, e.g. to switch thinking off
    voters: list[str] = field(default_factory=list)  # kind "vote": translator ids; the first wins ties

    def to_json(self) -> dict:
        d = asdict(self)
        if self.gguf:
            p = Path(self.gguf)
            d["present"] = p.is_file() and (not self.lora or Path(self.lora).is_file())
            d["size_bytes"] = p.stat().st_size if p.is_file() else None
        return d


def list_models(cfg: dict | None = None) -> list[TranslatorModel]:
    cfg = cfg or paths.load_config()
    out = []
    for mid, spec in (cfg.get("translation", {}).get("models") or {}).items():
        known = {f.name for f in fields(TranslatorModel)} - {"id"}
        # settings written by a newer Kotowanko are ignored, not fatal (an older AppImage still starts)
        spec = {k: v for k, v in dict(spec).items() if k in known}
        out.append(TranslatorModel(id=mid, **spec))
    return out


CLI_LABELS = {"claude": "Claude (Claude Code CLI; sends lines to Anthropic)",
              "codex": "Codex (Codex CLI; sends lines to OpenAI)"}


def hosted_model(model_id: str) -> TranslatorModel | None:
    """``claude``, ``claude:<model>``, ``codex`` or ``codex:<model>``: the user's own CLI as translator.

    Never in ``list_models`` (so never a silent default); only used when named.
    """
    from .hosted import HOSTED, split_id
    parts = split_id(model_id)
    if parts is None:
        return None
    name, alias = parts
    label = CLI_LABELS[name] if not alias else CLI_LABELS[name].replace(" (", f" {alias} (", 1)
    return TranslatorModel(id=model_id, kind="cli", format="json-batch", runtime="", context=0,
                           remote_model=alias, license=f"hosted: {HOSTED[name]}", label=label)


def get_model(model_id: str | None, cfg: dict | None = None) -> TranslatorModel:
    if model_id:
        hosted = hosted_model(model_id)
        if hosted:
            return hosted
    cfg = cfg or paths.load_config()
    models = list_models(cfg)
    if not models:
        raise KeyError("no translation model configured (see `kotowanko models add-translator`)")
    if model_id is None:
        model_id = cfg.get("translation", {}).get("default") or models[0].id
    for m in models:
        if m.id == model_id:
            return m
    raise KeyError(f"translation model {model_id} is not configured")


def add_model(model: TranslatorModel, make_default: bool = False) -> None:
    cfg = paths.load_config()
    tr = cfg.setdefault("translation", {})
    spec = asdict(model)
    spec.pop("id")
    tr.setdefault("models", {})[model.id] = {k: v for k, v in spec.items() if v is not None and v != []}
    if make_default or not tr.get("default"):
        tr["default"] = model.id
    paths.save_config(cfg)


_GPU_EXCLUDE = re.compile(r"llvmpipe|RAPHAEL|Processor|Integrated|iGPU|RENOIR|REMBRANDT|PHOENIX|STRIX",
                          re.IGNORECASE)


def pick_device(server: Path, override: str | None = None) -> tuple[str | None, str]:
    """Choose the discrete GPU from ``llama-server --list-devices``."""
    try:
        listing = subprocess.run([str(server), "--list-devices"], capture_output=True, text=True,
                                 timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None, "device listing failed; letting llama.cpp choose"
    devs = re.findall(r"^\s*(\w+\d+):\s*(.+)$", listing, re.M)
    if override:
        for name, desc in devs:
            if name == override or override.lower() in desc.lower():
                return name, desc
        raise ProviderError(f"device {override} not found in: {devs}")
    discrete = [(n, d) for n, d in devs if not _GPU_EXCLUDE.search(d)]
    if len(discrete) >= 1:
        return discrete[0]
    return None, "no discrete GPU found; CPU fallback"


def memory_shortfall_mib(model: TranslatorModel, reserve_mib: int = 3000) -> int:
    """How much memory is missing to load ``model`` and leave ``reserve_mib`` of RAM free (0: it fits). What does not
    fit on the GPU is held in RAM by the graphics driver, where no per-process limit sees it: check before loading."""
    try:
        need = Path(model.gguf).stat().st_size // 2**20 + 1500  # context and work buffers
        ram = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) // 1024
    except (OSError, TypeError):
        return 0  # unknown: the loader reports its own problems
    vram = 0
    for f in glob.glob("/sys/class/drm/card[0-9]/device/mem_info_vram_total"):
        try:
            free = int(Path(f).read_text()) - int(Path(f.replace("_total", "_used")).read_text())
        except (OSError, ValueError):
            continue
        vram = max(vram, free // 2**20)
    in_ram = max(0, need - max(0, vram - 1024))
    return max(0, in_ram + reserve_mib - ram)


def vram_used_mib() -> int | None:
    best = None
    for f in glob.glob("/sys/class/drm/card[0-9]/device/mem_info_vram_used"):
        try:
            v = int(Path(f).read_text()) // 2**20
        except (OSError, ValueError):
            continue
        best = v if best is None else max(best, v)
    return best


def _die_with_parent() -> None:
    """Child-side: own process group, and SIGTERM if Kotowanko dies (no orphaned VRAM)."""
    import ctypes
    os.setsid()
    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
    except OSError:
        pass


_spawner = None
_spawner_lock = threading.Lock()


def _spawn(*args, **kw) -> subprocess.Popen:
    """Start a child from one long-lived thread.

    PR_SET_PDEATHSIG fires when the *thread* that forked exits, so starting the server from a
    short-lived job thread would kill it as soon as the job ends. A dedicated thread that lives as
    long as the process keeps the model loaded between jobs and still kills it if Kotowanko dies.
    """
    global _spawner
    with _spawner_lock:
        if _spawner is None:
            from concurrent.futures import ThreadPoolExecutor
            _spawner = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kotowanko-spawn")
    return _spawner.submit(subprocess.Popen, *args, **kw).result()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ManagedServer:
    """A llama-server process owned by Kotowanko, bound to loopback."""

    def __init__(self, model: TranslatorModel, device: str | None = None):
        if model.kind != "gguf":
            raise ProviderError("only gguf models are started by Kotowanko")
        self.model = model
        self.server = runtime_root() / model.runtime / "llama-server"
        if not (self.server.is_file() and os.access(self.server, os.X_OK)):
            raise ProviderError(f"llama.cpp runtime '{model.runtime}' not imported "
                                "(see `kotowanko models import-runtime`)")
        for part in (model.gguf, model.lora) if model.lora else (model.gguf,):
            if not part or not Path(part).is_file():
                raise FileNotFoundError(f"model weights missing: {part}")
        self.device_override = device
        self.proc: subprocess.Popen | None = None
        self.endpoint: Endpoint | None = None
        self.info: dict = {}

    def start(self, timeout: float = 240) -> Endpoint:
        dev, desc = pick_device(self.server, self.device_override)
        port = _free_port()
        log_dir = paths.state_dir() / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log = log_dir / f"llama-{self.model.id}.log"
        cmd = [str(self.server), "-m", self.model.gguf, "-c", str(self.model.context), "--parallel", "1",
               "--host", "127.0.0.1", "--port", str(port), "--alias", self.model.id, "--jinja",
               "--no-webui", "--flash-attn", "on",
               # by default llama-server keeps old prompt states in RAM (up to 8 GB, and 32 per slot): PLaMo 8B
               # passed 8 GB within a minute of an episode. Lines hardly reuse them.
               "--cache-ram", "0", "--ctx-checkpoints", "1"]
        if self.model.format == "plamo":
            cmd.append("--no-prefill-assistant")
        if self.model.lora:
            cmd += ["--lora", self.model.lora]
        if dev and self.model.fit_memory:
            cmd += ["--device", dev, "--fit", "on", "--load-mode", "none", "-b", "2048", "-ub", "2048"]
        elif dev:
            cmd += ["--device", dev, "-ngl", "999"]
            if self.model.n_cpu_moe > 0:
                cmd += ["--n-cpu-moe", str(int(self.model.n_cpu_moe))]
        else:
            cmd += ["-ngl", "0"]
        cmd += self.model.server_args
        before = vram_used_mib()
        t0 = time.monotonic()
        with open(log, "ab") as fh:
            self.proc = _spawn(cmd, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                         preexec_fn=_die_with_parent)
        self.endpoint = Endpoint(f"http://127.0.0.1:{port}", self.model.id, timeout=300)
        try:
            wait_ready(self.endpoint, timeout, alive=lambda: self.proc.poll() is None)
        except BaseException:
            self.stop()
            tail = log.read_text(errors="replace")[-1500:] if log.exists() else ""
            raise ProviderError(f"translation server failed to start.\n{tail}")
        after = vram_used_mib()
        self.info = {"device": dev or "cpu", "device_desc": desc, "port": port, "log": str(log),
                     "load_s": round(time.monotonic() - t0, 2),
                     "vram_delta_mib": (after - before) if (after is not None and before is not None) else None,
                     "gpu": bool(dev)}
        return self.endpoint

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(timeout=10)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.proc.wait()
        self.proc = None

    def __enter__(self) -> Endpoint:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()


CLI_BATCH = 60  # lines per hosted request (the review pass uses the same size)


def make_translator(model: TranslatorModel, endpoint: Endpoint, target: str = "en", style: str = "natural",
                    glossary: dict | None = None, history_pairs: int = 6, context: str | None = None,
                    **kw) -> Translator:
    if model.format == "plamo":
        return PlamoTranslator(endpoint, target=target, history_pairs=history_pairs, context=context)
    if model.kind == "cli":  # each request is a CLI run of 10–60 s: few, large batches with more context
        kw = {"batch_size": CLI_BATCH, "after_lines": 8, **kw}
    return JsonBatchTranslator(endpoint, target=target, style=style, glossary=glossary,
                               context_lines=history_pairs, **kw)


def endpoint_for(model: TranslatorModel, cfg: dict | None = None) -> Endpoint:
    cfg = cfg or paths.load_config()
    trusted = cfg.get("translation", {}).get("trusted_hosts", [])
    return Endpoint(model.url, model.remote_model or model.id, trusted_hosts=trusted)
