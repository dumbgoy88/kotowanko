"""Offline idiom matching, prompt selection and managed translator arguments."""

import json
import sqlite3
from contextlib import closing

import pytest

from kotowanko.japanese import idioms, morph
from kotowanko.services import translate
from kotowanko.services.importer import import_text
from kotowanko.translate import server
from kotowanko.translate.providers import Endpoint

from .fake_llm import batch_reply


@pytest.fixture(autouse=True)
def isolated_index(tmp_path, monkeypatch):
    monkeypatch.setenv("KOTOWANKO_DICT_DIR", str(tmp_path))
    monkeypatch.setattr(idioms, "_INDEX", None)


@pytest.fixture
def phrases(tmp_path):
    # Tiny synthetic JMdict entries. Use the suite's read-only UniDic for inflection.
    ok, why = morph.available()
    if not ok:
        pytest.skip(why)
    if not (morph.unidic_dir() / "mecabrc").exists():
        pytest.skip("UniDic requires an existing mecabrc for read-only use")

    def sense(gloss, tag="idiomatic expression"):
        return [[], [gloss], [tag] if tag else []]

    entries = {
        "猫を被る": [sense("feign innocence")],
        "一目置く": [sense("respect")],
        "目茶目茶": [sense("a mess")],
        "覚えてろ": [sense("you'll regret this")],
        "三番": [sense("number three", None), sense("toilet", "slang")],
        "お祈りメール": [sense("rejection email", "slang")],
        "猫の手": [sense("short phrase")],
        "猫の手も借りたい": [sense("desperately short-handed")],
    }
    with closing(sqlite3.connect(tmp_path / "jmdict.sqlite")) as db, db:
        db.execute("CREATE TABLE entries (names INTEGER, data TEXT)")
        for i, (form, senses) in enumerate(entries.items()):
            data = json.dumps([i, [form], [], senses])
            db.execute("INSERT INTO entries VALUES (0, ?)", (data,))


@pytest.mark.parametrize("line, form", [("猫を被ってる", "猫を被る"), ("一目置いてる", "一目置く")])
def test_inflected_phrases(phrases, line, form):
    hit, = idioms.find(line)
    assert hit.form == form and hit.kind == "idiom"
    assert hit.surface == line[hit.start:hit.end] and hit.surface != form


def test_cache_reload(phrases, tmp_path, monkeypatch):
    hits = idioms.find("一目置いてる")
    assert hits and list(tmp_path.glob("idioms-v*.json"))
    monkeypatch.setattr(idioms, "_INDEX", None)
    tokens = morph.tokenize("一目置いてる")
    monkeypatch.setattr(morph, "tokenize", lambda text: pytest.fail("unexpected cache rebuild"))
    assert idioms.find("一目置いてる", tokens=tokens) == hits


def test_ignore_kana_and_grammar(phrases):
    assert idioms.find("目茶目茶")
    assert not idioms.find("めちゃめちゃ")
    assert not idioms.find("覚えてる")


def test_primary_slang_only(phrases):
    hit, = idioms.find("お祈りメール")
    assert (hit.kind, hit.meaning) == ("slang", "rejection email")
    assert not idioms.find("三番")
    # Independently guard sense selection even when UniDic treats 三番 as a single word.
    assert idioms._classify([[[], ["number three"], []], [[], ["toilet"], ["slang"]]]) is None


def test_longest_overlap(phrases):
    assert [h.form for h in idioms.find("猫の手")] == ["猫の手"]
    assert [h.form for h in idioms.find("猫の手も借りたい")] == ["猫の手も借りたい"]


def test_missing_index():
    assert idioms.find("猫を被ってる") == []


def test_names_take_precedence(monkeypatch):
    hits = [idioms.Idiom("猫の手", "猫の手", "paw", "idiom", 0, 3),
            idioms.Idiom("一目置く", "一目置く", "respect", "idiom", 4, 8)]
    monkeypatch.setattr(idioms, "find", lambda text: hits)
    assert translate.idiom_hints("猫の手に一目置く", [("猫", "Neko")]) == [("一目置く", "respect")]


@pytest.mark.parametrize("fmt", ["plamo", "json-batch"])
def test_translation_hints_by_format(fmt, monkeypatch):
    requests = []

    def post(self, path, body):
        requests.append(body)
        if fmt == "plamo":
            return {"choices": [{"text": "Hello"}]}
        return {"choices": [{"message": {"content": batch_reply(body)}}]}

    monkeypatch.setattr(Endpoint, "models", lambda self: ["fake"])
    monkeypatch.setattr(Endpoint, "_post", post)
    monkeypatch.setattr(translate, "idiom_hints", lambda text, terms: [("猫を被る", "feign innocence")])
    server.add_model(server.TranslatorModel("fake", "endpoint", fmt, url="http://127.0.0.1"))
    path = import_text("猫を被る").project
    assert translate.translate_project(translate.TranslateRequest(path, names="off")).translated == 1
    body, = requests
    if fmt == "plamo":
        assert "feign innocence" not in body["prompt"]
    else:
        assert "feign innocence" in body["messages"][0]["content"]


@pytest.mark.parametrize("device, layers, expected", [
    ("Vulkan0", 7, True), ("Vulkan0", 0, False), ("Vulkan0", -1, False), (None, 7, False),
])
def test_managed_server_cpu_moe(tmp_path, monkeypatch, device, layers, expected):
    weights = tmp_path / "model.gguf"
    weights.touch()
    model = server.TranslatorModel("fake", "gguf", "json-batch", gguf=str(weights), n_cpu_moe=layers)
    exe = tmp_path / model.runtime / "llama-server"
    exe.parent.mkdir()
    exe.touch(mode=0o700)
    commands = []
    monkeypatch.setattr(server, "runtime_root", lambda: tmp_path)
    monkeypatch.setattr(server, "pick_device", lambda *args: (device, "fixture"))
    monkeypatch.setattr(server, "_free_port", lambda: 12345)
    monkeypatch.setattr(server, "vram_used_mib", lambda: None)
    monkeypatch.setattr(server, "_spawn", lambda cmd, **kw: commands.append(cmd))
    monkeypatch.setattr(server, "wait_ready", lambda *args, **kw: None)
    server.ManagedServer(model).start()
    cmd, = commands
    if expected:
        assert cmd[cmd.index("--n-cpu-moe") + 1] == str(layers)
    else:
        assert "--n-cpu-moe" not in cmd


@pytest.mark.parametrize("device, fit", [("Vulkan0", True), ("Vulkan0", False), (None, True)])
def test_managed_server_fit_memory(tmp_path, monkeypatch, device, fit):
    weights = tmp_path / "model.gguf"
    weights.touch()
    model = server.TranslatorModel("fake", "gguf", "json-batch", gguf=str(weights), fit_memory=fit, n_cpu_moe=4)
    exe = tmp_path / model.runtime / "llama-server"
    exe.parent.mkdir()
    exe.touch(mode=0o700)
    commands = []
    monkeypatch.setattr(server, "runtime_root", lambda: tmp_path)
    monkeypatch.setattr(server, "pick_device", lambda *args: (device, "fixture"))
    monkeypatch.setattr(server, "_free_port", lambda: 12345)
    monkeypatch.setattr(server, "vram_used_mib", lambda: None)
    monkeypatch.setattr(server, "_spawn", lambda cmd, **kw: commands.append(cmd))
    monkeypatch.setattr(server, "wait_ready", lambda *args, **kw: None)
    server.ManagedServer(model).start()
    cmd, = commands
    if device and fit:
        # llama-server sizes the GPU share itself; an explicit layer count would override it
        assert cmd[cmd.index("--fit") + 1] == "on" and "-ngl" not in cmd and "--n-cpu-moe" not in cmd
        assert cmd[cmd.index("--load-mode") + 1] == "none" and cmd[cmd.index("-ub") + 1] == "2048"
    elif device:
        assert "--fit" not in cmd and cmd[cmd.index("-ngl") + 1] == "999"
    else:
        assert "--fit" not in cmd and cmd[cmd.index("-ngl") + 1] == "0"
