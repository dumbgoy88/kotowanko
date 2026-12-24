"""Synthetic files and fake steps only. No inference or model discovery."""
import json
import os
import signal
import sqlite3
import threading
from pathlib import Path

import pytest

from kotowanko import cli, paths
from kotowanko.media.extract import Cancelled
from kotowanko.services import pipeline, queue
from kotowanko.services.queue import Queue
from kotowanko.translate.server import TranslatorModel


@pytest.fixture
def season(tmp_path, monkeypatch):
    root = tmp_path / "season"
    root.mkdir()
    episodes = [root / f"Series - {n:02}.MKV" for n in (1, 2)]
    for f in episodes:
        f.write_bytes(f.name.encode())
    (root / "ignore.txt").touch()
    out = tmp_path / "subs"
    calls = []

    def recognise(job, progress, cancel):
        calls.append(("recognise", job.media.name))

    def make(job, progress, cancel, session):
        assert job.recognise == "if-needed"
        calls.append(("export", job.media.name))
        result = pipeline.SubtitleResult(job.media, tmp_path / "fake.koto")
        for lang in job.languages:
            dest = pipeline.subtitle_path(job.media, lang, job.output_dir)
            dest.write_text("fixture")
            result.files.append(dict(path=str(dest), format="srt", language=lang,
                                     verified=True, detail="fixture check", events=1))
        return result

    monkeypatch.setattr(pipeline, "preflight", lambda job, model=None: None)
    monkeypatch.setattr(pipeline, "recognise", recognise)
    monkeypatch.setattr(pipeline, "make_subtitles", make)
    monkeypatch.setattr(queue, "get_model", lambda name: TranslatorModel(name or "fake", "endpoint", "plamo"))
    monkeypatch.setattr("kotowanko.translate.server.get_model", queue.get_model)
    return episodes, {"output_dir": out, "languages": ["ja", "en"]}, calls


def test_storage_dedupe_order_and_session(season, monkeypatch):
    files, opts, calls = season
    q = Queue()
    with sqlite3.connect(paths.data_dir() / "queue.sqlite") as db:
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert db.execute("PRAGMA application_id").fetchone()[0] == queue.APP_ID
        assert db.execute("PRAGMA user_version").fetchone()[0] == queue.SCHEMA_VERSION
    added = q.add(files + files, opts)
    assert added["added"] == added["skipped"] == [1, 2]
    assert Queue().add(files, opts)["skipped"] == [1, 2]
    assert {i["batch_id"] for i in q.list()} == {added["batch_id"]}
    assert q.get(1)["batch_name"] == "Series"
    active = object()
    make = pipeline.make_subtitles

    def check_session(job, progress, cancel, session):
        assert active is session
        return make(job, progress, cancel, session)

    monkeypatch.setattr(pipeline, "make_subtitles", check_session)
    assert len(q.run(session=active)["done"]) == 2
    assert calls == [(phase, f.name) for phase in ("recognise", "export") for f in files]
    assert q.get(1)["files"][0]["detail"] == "fixture check"
    assert q.get(1)["attempts"] == 1
    assert q.add(files, opts)["skipped"] == [1, 2]
    assert not q.run()["done"]
    assert q.add(files, dict(opts, preset="other"))["added"] == [3, 4]
    assert q.clear_done() == 2
    assert q.remove(3) == 1
    assert [i["id"] for i in q.list()] == [4]


@pytest.mark.parametrize("step,state", [("recognise", "recognising"), ("make_subtitles", "translating")])
def test_crash_inside_step(season, monkeypatch, step, state):
    files, opts, calls = season
    q = Queue()
    q.add(files, opts)
    original = getattr(pipeline, step)

    def crash(job, *args):
        result = original(job, *args)
        if job.media == files[1]:
            raise KeyboardInterrupt
        return result

    with monkeypatch.context() as patch:
        patch.setattr(pipeline, step, crash)
        with pytest.raises(KeyboardInterrupt):
            q.run()
    assert Queue().get(2)["state"] == state
    Queue().run()
    assert calls.count(("recognise", files[0].name)) == calls.count(("export", files[0].name)) == 1
    assert calls.count(("recognise", files[1].name)) == (2 if step == "recognise" else 1)
    assert [i["state"] for i in q.list()] == ["done", "done"]
    assert q.get(2)["attempts"] == 2
    assert len(list(opts["output_dir"].iterdir())) == 4


@pytest.mark.parametrize("overwrite", [False, True])
def test_crash_publishing_second_file(season, monkeypatch, overwrite):
    files, opts, calls = season
    q = Queue()
    q.add(files[:1], dict(opts, overwrite=overwrite))
    link = os.link

    def crash(source, dest):
        if source.name.endswith("en.srt"):
            raise SystemExit
        link(source, dest)

    with monkeypatch.context() as patch:
        patch.setattr(os, "link", crash)
        with pytest.raises(SystemExit):
            q.run()
    dest = pipeline.subtitle_path(files[0], "ja", opts["output_dir"])
    inode = dest.stat().st_ino
    assert len(Queue().run()["done"]) == 1
    assert dest.stat().st_ino == inode
    assert len(calls) == 2
    assert len(list(opts["output_dir"].iterdir())) == 2


def test_existing_manual_output_and_explicit_overwrite(season):
    files, opts, calls = season
    q = Queue()
    q.add(files[:1], opts)
    dest = pipeline.subtitle_path(files[0], "ja", opts["output_dir"])
    dest.parent.mkdir()
    dest.write_text("manual")
    assert str(dest) in q.run()["failed"][0]["error"]
    assert dest.read_text() == "manual" and not calls
    for n in (2, 3):
        assert q.add(files[:1], dict(opts, overwrite=True))["added"] == [n]
        assert len(q.run()["done"]) == 1
        assert dest.read_text() == "fixture"
        assert not q.run()["done"]


def test_failure_retry_and_changed_input(season, monkeypatch):
    files, opts, calls = season
    q = Queue()
    q.add(files, opts)
    files[0].write_bytes(b"replacement")

    def fail(*args):
        raise RuntimeError("offline")

    with monkeypatch.context() as patch:
        patch.setattr(pipeline, "make_subtitles", fail)
        errors = q.run()["failed"]
    assert "changed" in errors[0]["error"]
    assert errors[1]["error"] == "offline"
    assert not q.run()["done"]
    q.remove(1)
    assert q.retry_failed() == 1
    assert q.get(2)["state"] == "recognised"
    assert len(q.run()["done"]) == 1
    assert calls == [("recognise", files[1].name), ("export", files[1].name)]


def test_deleted_subtitles_are_made_again_and_one_failure_can_be_retried(season, monkeypatch):
    files, opts, calls = season
    q = Queue()
    q.add(files, opts)
    q.run()
    gone = pipeline.subtitle_path(files[0], "en", opts["output_dir"])
    gone.unlink()
    pipeline.subtitle_path(files[0], "ja", opts["output_dir"]).unlink()
    assert q.add(files, opts)["skipped"] == [2] and q.get(3)["media"] == str(files[0])
    assert q.run()["done"] and gone.is_file()

    def fail(*args):
        raise RuntimeError("offline")
    with monkeypatch.context() as patch:
        patch.setattr(pipeline, "make_subtitles", fail)
        q.add(files, {**opts, "languages": ["romaji"]})
        q.run()
    assert q.retry_failed(4) == 1
    assert [q.get(i)["state"] for i in (4, 5)] == ["recognised", "failed"]


def test_cancel_and_lock(season, monkeypatch):
    files, opts, calls = season
    q = Queue()
    q.add(files, opts)
    stop = threading.Event()

    def observe(item):
        if item["state"] == "recognised":
            assert Queue().get(1)["state"] == "recognised"
            with pytest.raises(RuntimeError, match="Another runner"):
                Queue().run()
            with pytest.raises(RuntimeError, match="Another runner"):
                Queue().remove(1)
            stop.set()

    assert q.run(cancel=stop, on_item=observe)["cancelled"]
    assert len(calls) == 1
    with monkeypatch.context() as patch:
        def cancel(*args):
            raise Cancelled()
        patch.setattr(pipeline, "make_subtitles", cancel)
        assert q.run()["cancelled"]
    assert q.get(1)["state"] == "cancelled"
    assert len(Queue().run()["done"]) == 2
    assert len(calls) == 4


def test_cli_queue_and_batch(season, capsys, monkeypatch):
    files, opts, calls = season
    root = files[0].parent
    (root / "sub").mkdir()
    files[1] = files[1].rename(root / "sub" / files[1].name)
    flags = ["--output-dir", str(opts["output_dir"]), "--languages", "ja", "--translate", "en"]

    def run(*args, code=0):
        assert cli.main([*map(str, args), "--json"]) == code
        return json.loads(capsys.readouterr().out)

    assert run("queue", "add", files[0], *flags)["added"] == [1]
    assert run("queue", "add", root, *flags)["skipped"] == [1]
    assert run("queue", "list")[1]["options"]["languages"] == ["ja", "en"]
    assert run("queue", "remove", 2) == {"removed": 1}
    assert run("queue", "remove", 2, code=3)["exit"] == 3
    assert run("queue", "retry") == {"retried": 0}
    assert run("queue", "add", files[0], "--output-dir", root.parent / "other")["added"] == [3]
    original = pipeline.recognise

    def interrupt(*args):
        original(*args)
        signal.raise_signal(signal.SIGINT)

    with monkeypatch.context() as patch:
        patch.setattr(pipeline, "recognise", interrupt)
        assert run("batch", root, *flags, code=130) == {"ok": False, "cancelled": True, "done": []}
    assert Queue().get(1)["state"] == "recognised"
    batch = run("batch", root, *flags)
    assert set(batch) == {"done", "failed"}
    assert [r["media"] for r in batch["done"]] == list(map(str, files))
    assert Queue().get(3)["state"] == "queued"
    assert len(run("queue", "run")["done"]) == 1
    assert run("batch", root, *flags) == {"done": [], "failed": []}
    assert run("queue", "clear-done") == {"removed": 3}
    assert len(run("batch", root, *flags, code=1)["failed"]) == 2
    assert run("queue", "retry") == {"retried": 2}
    with Queue()._locked():
        assert "Another runner" in run("queue", "run", code=1)["error"]


def test_cli_verification_exit(season, monkeypatch, capsys):
    files, opts, _ = season
    original = pipeline.make_subtitles

    def unverified(*args):
        result = original(*args)
        result.files[0]["verified"] = False
        return result

    monkeypatch.setattr(pipeline, "make_subtitles", unverified)
    assert cli.main(["batch", str(files[0].parent), "--output-dir", str(opts["output_dir"])]) == 4
    assert "VERIFY FAILED" in capsys.readouterr().out


def test_project_collision_and_extra_formats(season, tmp_path, monkeypatch):
    from kotowanko.media.probe import fingerprint
    from kotowanko.project.store import Project, Segment, new_id

    files, opts, calls = season
    project = tmp_path / "fake.koto"
    with Project.create(project) as p, p.tx():
        sid = p.add_source(files[0], fingerprint(files[0]), {})
        p.insert_segment(Segment(id=new_id(), source_id=sid, stream_index=0, start_ticks=0, end_ticks=1000,
                                 tb_num=1, tb_den=1000, text_ja="テスト"))
    q = Queue()
    q.add(files, dict(opts, project=project, languages=["ja"], formats=["vtt", "ass"]))
    report = q.run()
    assert "different media" in report["failed"][0]["error"]
    assert [o["format"] for o in report["done"][0]["files"]] == ["vtt", "ass"]
    assert all(o["verified"] for o in q.get(1)["files"])
    assert sorted(p.suffix for p in opts["output_dir"].iterdir()) == [".ass", ".vtt"]


def test_manual_output_created_during_export(season, monkeypatch):
    files, opts, calls = season
    dest = pipeline.subtitle_path(files[0], "en", opts["output_dir"])
    original = pipeline.make_subtitles

    def manual(*args):
        result = original(*args)
        dest.write_text("manual")
        return result

    monkeypatch.setattr(pipeline, "make_subtitles", manual)
    q = Queue()
    q.add(files[:1], opts)
    assert str(dest) in q.run()["failed"][0]["error"]
    assert dest.read_text() == "manual"
    dest.unlink()
    q.retry_failed()
    assert len(q.run()["done"]) == 1
    assert len(calls) == 2


def test_reject_foreign_database(tmp_path):
    path = tmp_path / "other.sqlite"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE other(value)")
    with pytest.raises(RuntimeError, match="supported Kotowanko queue"):
        Queue(path)


def test_batch_missing_model_before_enqueue(season, monkeypatch, capsys):
    files, opts, _ = season

    def missing(model):
        raise KeyError("missing translation model")

    monkeypatch.setattr("kotowanko.translate.server.get_model", missing)
    assert cli.main(["batch", str(files[0].parent), "--translate", "en", "--json",
                     "--output-dir", str(opts["output_dir"])]) == 3
    assert json.loads(capsys.readouterr().out)["exit"] == 3
    assert not Queue().list()
