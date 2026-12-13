"""Opt in with KOTOWANKO_REALMODEL=1 and optionally KOTOWANKO_TEST_MEDIA."""

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from kotowanko.project.store import Project
from kotowanko.timebase import TimeBase

from .conftest import make_offset_media, needs_ffmpeg


@pytest.mark.realmodel
@pytest.mark.skipif(os.getenv("KOTOWANKO_REALMODEL") != "1", reason="set KOTOWANKO_REALMODEL=1")
@needs_ffmpeg
def test_zoomies_pipeline(tmp_path):
    supplied = os.getenv("KOTOWANKO_TEST_MEDIA")
    if supplied:
        media = Path(supplied)
        assert media.is_file(), media
        start, end = 0, 20
    else:
        media = make_offset_media(tmp_path, "mkv")
        start, end = 1, 6

    path = tmp_path / "zoomies.koto"
    proc = subprocess.run(
        [sys.executable, "-m", "kotowanko.cli", "transcribe", str(media), "--preset", "zoomies",
         "--start", str(start), "--end", str(end), "--project", str(path),
         "--output-dir", str(tmp_path), "--json"],
        capture_output=True, text=True, timeout=180,
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    result = json.loads(proc.stdout)
    with Project.open(path) as p:
        run, = p.runs()
        assert (run["id"], run["preset"], run["status"]) == (result["run_id"], "zoomies", "done")
        tb = TimeBase(run["tb_num"], run["tb_den"])
        assert tb.to_seconds(run["range_start_ticks"]) == start
        assert tb.to_seconds(run["range_end_ticks"]) == end
        raw = p.raw_segments(run["id"])
        segments = p.segments()
        assert len(raw) == len(segments) == result["segments"]
        assert {s.raw_segment_id for s in segments} == {r["id"] for r in raw}
        for seg in segments:
            assert start <= seg.start < seg.end <= end

        # VAD can discard every beep. Exercise the actual triggers even on an empty run.
        if not raw:
            p.add_raw_segment(run["id"], 0, run["range_start_ticks"], run["range_end_ticks"],
                              tb, "test", [], {})
        for sql in ("UPDATE raw_segments SET text='changed'", "DELETE FROM raw_segments"):
            with pytest.raises(sqlite3.IntegrityError, match="immutable"):
                p.db.execute(sql)
