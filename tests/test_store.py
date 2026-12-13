import sqlite3

import pytest

from kotowanko.project.store import Project, ProjectError, Segment, new_id
from kotowanko.timebase import TimeBase


def _seed(p: Project, n: int = 3) -> list[str]:
    ids = []
    with p.tx():
        sid = "src"
        p.db.execute("INSERT INTO sources(id,path,fingerprint,size,mtime_ns,probe_json,added_at) "
                     "VALUES('src','/x y/clip.mkv','fp',1,1,'{}','now')")
        rid = p.start_run(source_id=sid, stream_index=1, range_start_ticks=0, range_end_ticks=None,
                          tb=TimeBase(1, 16000), engine="e", model="m", preset="accurate", settings={}, audio={})
        for i in range(n):
            raw = p.add_raw_segment(rid, i, i * 16000, i * 16000 + 8000, TimeBase(1, 16000), f"生{i}", [], {})
            seg = Segment(id=new_id(), source_id=sid, stream_index=1, start_ticks=i * 16000,
                          end_ticks=i * 16000 + 8000, tb_num=1, tb_den=16000, text_ja=f"生{i}",
                          run_id=rid, raw_segment_id=raw, seq=i)
            p.insert_segment(seg)
            ids.append(seg.id)
    return ids


def test_create_refuses_overwrite(tmp_path):
    path = tmp_path / "a.koto"
    Project.create(path).close()
    with pytest.raises(ProjectError):
        Project.create(path)


def test_rejects_foreign_sqlite(tmp_path):
    path = tmp_path / "other.db"
    sqlite3.connect(path).execute("create table t(x)").connection.commit()
    with pytest.raises(ProjectError):
        Project.open(path)


def test_raw_recognition_is_immutable(tmp_path):
    with Project.create(tmp_path / "p.koto") as p:
        _seed(p)
        with pytest.raises(sqlite3.DatabaseError):
            p.db.execute("UPDATE raw_segments SET text='x'")
        with pytest.raises(sqlite3.DatabaseError):
            p.db.execute("DELETE FROM raw_segments")


def test_edit_persists_and_undo_redo_survive_reopen(tmp_path):
    path = tmp_path / "p.koto"
    with Project.create(path) as p:
        ids = _seed(p)
        p.set_text(ids[0], "現金で")
    with Project.open(path) as p:
        s = p.get_segment(ids[0])
        assert s.text_ja == "現金で" and s.review_state == "edited"
        raw = p.raw_segment(s.raw_segment_id)
        assert raw["text"] == "生0"  # raw untouched
        assert p.undo() == "Edit Japanese"
    with Project.open(path) as p:
        assert p.get_segment(ids[0]).text_ja == "生0"
        assert p.redo() == "Edit Japanese"
        assert p.get_segment(ids[0]).text_ja == "現金で"


def test_new_edit_discards_redo_branch(tmp_path):
    with Project.create(tmp_path / "p.koto") as p:
        ids = _seed(p)
        p.set_text(ids[0], "a")
        p.undo()
        p.set_text(ids[1], "b")
        assert not p.can_redo()


def test_edit_marks_derived_stale_but_keeps_values(tmp_path):
    with Project.create(tmp_path / "p.koto") as p:
        ids = _seed(p)
        with p.tx():
            s = p.get_segment(ids[0])
            s.romaji = "nama"
            s.translations = {"en": {"text": "approved line", "state": "approved"}}
            p._write_segment(s)
        p.set_text(ids[0], "新")
        s = p.get_segment(ids[0])
        assert s.romaji == "nama" and s.romaji_stale
        assert s.translations["en"]["text"] == "approved line"
        assert s.translations["en"]["stale"] is True


def test_split_and_merge_keep_parents_and_undo(tmp_path):
    with Project.create(tmp_path / "p.koto") as p:
        ids = _seed(p, 2)
        a, b = p.split(ids[0], 4000, 1)
        assert a.parent_ids == [ids[0]] and b.parent_ids == [ids[0]]
        assert (a.start_ticks, a.end_ticks, b.start_ticks, b.end_ticks) == (0, 4000, 4000, 8000)
        assert [s.text_ja for s in p.segments()] == ["生", "0", "生1"]
        m = p.merge([a.id, b.id])
        assert m.parent_ids == [a.id, b.id] and m.text_ja == "生0"
        p.undo()
        p.undo()
        assert [s.id for s in p.segments()] == ids


def test_locked_text_is_not_editable(tmp_path):
    with Project.create(tmp_path / "p.koto") as p:
        ids = _seed(p, 1)
        with p.tx():
            s = p.get_segment(ids[0])
            s.locks = ["text_ja"]
            p._write_segment(s)
        with pytest.raises(ProjectError):
            p.set_text(ids[0], "x")


def test_crash_mid_edit_keeps_last_committed_state(tmp_path):
    import os
    import subprocess
    import sys
    path = tmp_path / "p.koto"
    with Project.create(path) as p:
        ids = _seed(p, 1)
        p.set_text(ids[0], "保存済み")
    # a child process starts an edit transaction and is killed before commit
    code = f"""
import os, sys
sys.path.insert(0, {str(os.path.abspath('src'))!r})
from kotowanko.project.store import Project
p = Project.open({str(path)!r})
p.db.execute('BEGIN IMMEDIATE')
p.db.execute("UPDATE segments SET text_ja='未保存'")
os._exit(9)
"""
    subprocess.run([sys.executable, "-c", code])
    with Project.open(path) as p:
        assert p.get_segment(ids[0]).text_ja == "保存済み"


def test_save_copy_is_portable(tmp_path):
    with Project.create(tmp_path / "p.koto") as p:
        ids = _seed(p, 1)
        p.set_text(ids[0], "複製")
        dup = p.save_copy(tmp_path / "copy.koto")
    with Project.open(dup) as q:
        assert q.get_segment(ids[0]).text_ja == "複製"
