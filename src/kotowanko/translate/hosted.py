"""Hosted models through the user's own installed command-line tools: Claude Code (``claude``) and Codex (``codex``).

Used by the polish pass (services/review.py) and as a translator (``--provider claude``, model id ``claude`` /
``claude:opus`` / ``codex``). These send text to Anthropic or OpenAI under the user's own login, so they only
run when the user picks one. Each call runs the CLI with every tool switched off (Claude) or in a read-only
sandbox (Codex), in a new empty folder, with no saved session, and asks for JSON that matches a schema. All
media text is data: the prompts say so, and without tools a hostile subtitle cannot make the CLI act.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from ..media.extract import Cancelled

HOSTED = {"claude": "Anthropic (Claude Code CLI)", "codex": "OpenAI (Codex CLI)"}
CLI_TIMEOUT = 900


class HostedError(RuntimeError):
    """The CLI is missing, failed, or refused (not signed in, quota, timeout)."""


class BadAnswer(HostedError, ValueError):
    """The CLI answered, but not with the JSON asked for (worth retrying with a smaller batch)."""


def find_cli(name: str) -> str | None:
    """The CLI on PATH, or in the usual per-user install folders (a desktop launcher may have a short PATH)."""
    found = shutil.which(name)
    if found:
        return found
    home = Path.home()
    for folder in (home / ".local/bin", home / ".npm-global/bin", home / ".claude/local", home / "bin",
                   home / ".bun/bin", home / ".cargo/bin", Path("/usr/local/bin"), Path("/usr/bin")):
        p = folder / name
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    return None


def available() -> dict[str, str | None]:
    """Service name → executable path (None when not installed)."""
    return {name: find_cli(name) for name in HOSTED}


def run(cmd: list[str], stdin: str, cwd: str, cancel: threading.Event | None) -> tuple[int, str, str]:
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            cwd=cwd, text=True, start_new_session=True)
    box: dict = {}

    def talk():
        box["out"], box["err"] = proc.communicate(stdin)
    t = threading.Thread(target=talk, daemon=True)
    t.start()
    deadline = time.monotonic() + CLI_TIMEOUT
    while t.is_alive():
        t.join(0.25)
        if (cancel is not None and cancel.is_set()) or time.monotonic() > deadline:
            proc.kill()
            t.join(5)
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            raise HostedError(f"{Path(cmd[0]).name} did not answer within {CLI_TIMEOUT // 60} minutes")
    return proc.returncode, box.get("out", ""), box.get("err", "")


def parse_json(text: str, key: str) -> dict:
    """The JSON object in a model answer; it must hold a list under ``key``."""
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise BadAnswer(f"answer is not JSON: {text[:200]}")
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError as exc:
        raise BadAnswer(f"answer is not valid JSON ({exc})") from None
    if not isinstance(data, dict) or not isinstance(data.get(key), list):
        raise BadAnswer(f"answer has no \"{key}\" list")
    return data


def _key(schema: dict) -> str:
    return schema.get("required", ["changes"])[0]


class ClaudeCli:
    name = "claude"

    def __init__(self, model: str | None = None):
        self.exe = find_cli("claude")
        if not self.exe:
            raise HostedError("the Claude Code CLI (`claude`) is not installed or not on PATH")
        self.model = model

    def ask(self, system: str, payload: str, cancel=None, schema: dict | None = None) -> dict:
        from ..services.review import SCHEMA
        schema = schema or SCHEMA
        with tempfile.TemporaryDirectory(prefix="kotowanko-cli-") as empty:
            cmd = [self.exe, "-p", "--tools", "", "--strict-mcp-config", "--setting-sources", "",
                   "--no-session-persistence", "--output-format", "json", "--system-prompt", system,
                   "--json-schema", json.dumps(schema)]
            if self.model:
                cmd += ["--model", self.model]
            rc, out, err = run(cmd, payload, empty, cancel)
        try:
            data = json.loads(out)
        except json.JSONDecodeError:
            raise HostedError(f"claude failed (exit {rc}): {(err or out).strip()[:300]}") from None
        if data.get("is_error"):
            raise HostedError(f"claude: {str(data.get('result'))[:300]}")
        found = data.get("structured_output")
        if isinstance(found, dict) and isinstance(found.get(_key(schema)), list):
            return found
        return parse_json(str(data.get("result", "")), _key(schema))


class CodexCli:
    name = "codex"

    def __init__(self, model: str | None = None):
        self.exe = find_cli("codex")
        if not self.exe:
            raise HostedError("the Codex CLI (`codex`) is not installed or not on PATH")
        self.model = model

    def ask(self, system: str, payload: str, cancel=None, schema: dict | None = None) -> dict:
        from ..services.review import SCHEMA
        schema = schema or SCHEMA
        with tempfile.TemporaryDirectory(prefix="kotowanko-cli-") as tmp:
            empty = Path(tmp) / "work"
            empty.mkdir()
            schema_file, answer = Path(tmp) / "schema.json", Path(tmp) / "answer.json"
            schema_file.write_text(json.dumps(schema))
            cmd = [self.exe, "exec", "--sandbox", "read-only", "--skip-git-repo-check", "--ephemeral",
                   "--ignore-rules", "-C", str(empty), "--output-schema", str(schema_file), "-o", str(answer),
                   "--color", "never"]
            if self.model:
                cmd += ["-m", self.model]
            prompt = (system + "\n\nDo not run commands, read files or use any tool: everything you need is "
                      "below.\n\n" + payload)
            rc, out, err = run(cmd + ["-"], prompt, str(empty), cancel)
            text = answer.read_text(encoding="utf-8") if answer.is_file() else ""
        if rc != 0 or not text.strip():
            raise HostedError(f"codex failed (exit {rc}): {(err or out).strip()[-300:]}")
        return parse_json(text, _key(schema))


def make_cli(name: str, model: str | None = None):
    if name == "claude":
        return ClaudeCli(model)
    if name == "codex":
        return CodexCli(model)
    raise HostedError(f"unknown service {name!r} (claude or codex)")


# --- as a translator ---------------------------------------------------------------------------------

TRANSLATION_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["translations"],
    "properties": {"translations": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["id", "text"],
        "properties": {"id": {"type": "string"}, "text": {"type": "string"}}}}},
}


def split_id(model_id: str) -> tuple[str, str | None] | None:
    """``"claude"`` → ("claude", None); ``"claude:opus"`` → ("claude", "opus"); anything else → None."""
    name, _, alias = (model_id or "").partition(":")
    if name not in HOSTED:
        return None
    return name, (alias or None)


class CliEndpoint:
    """Looks like a chat endpoint to JsonBatchTranslator; each chat() is one CLI run.

    ``cancel`` is set by the caller so a long CLI run stops when the job is cancelled.
    """

    def __init__(self, name: str, model: str | None = None):
        self.name, self.model = name, model
        self.cli = make_cli(name, model)
        self.cancel: threading.Event | None = None
        self.url = f"cli:{name}"

    def chat(self, messages: list[dict], **_params) -> str:
        system = "\n\n".join(m["content"] for m in messages if m.get("role") == "system")
        user = "\n\n".join(m["content"] for m in messages if m.get("role") != "system")
        return json.dumps(self.cli.ask(system, user, self.cancel, TRANSLATION_SCHEMA), ensure_ascii=False)

    def models(self) -> list[str]:
        return [self.name]
