import wave
from fractions import Fraction

import numpy as np
import pytest

from kotowanko.media.extract import extract_audio
from kotowanko.media.probe import MediaError, probe

from .conftest import BEEPS, make_offset_media, needs_ffmpeg


def _onsets(path):
    with wave.open(str(path)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.int32)
        sr = w.getframerate()
    loud = np.abs(x) > 3000
    starts = np.flatnonzero(loud[1:] & ~loud[:-1]) + 1
    if loud[0]:
        starts = np.r_[0, starts]
    out = []
    for s in starts:  # collapse onsets inside one beep
        if not out or s - out[-1] > sr * 0.5:
            out.append(int(s))
    return [s / sr for s in out]


@needs_ffmpeg
@pytest.mark.parametrize("container", ["mkv", "mp4", "ts"])
@pytest.mark.parametrize("start", [Fraction(0), Fraction(1), Fraction(27, 10)])
def test_extraction_maps_to_presentation_timeline(tmp_path, container, start):
    media = make_offset_media(tmp_path, container, audio_offset=0.5)
    info = probe(media)
    stream = info.default_audio(None)
    ex = extract_audio(info, stream, start, Fraction(6), out_dir=tmp_path / "cache")
    expected = [b + 0.5 for b in BEEPS if b + 0.5 >= float(start)]
    measured = [float(start) + t for t in _onsets(ex.path)]
    assert len(measured) == len(expected)
    for m, e in zip(measured, expected):
        assert abs(m - e) < 0.002, (container, start, measured)
    assert ex.num_samples == int((Fraction(6) - start) * 16000)


@needs_ffmpeg
def test_extraction_is_cached_and_source_untouched(tmp_path):
    media = make_offset_media(tmp_path, "mkv")
    before = media.stat().st_mtime_ns, media.stat().st_size
    info = probe(media)
    a = extract_audio(info, info.default_audio(None), out_dir=tmp_path / "c")
    b = extract_audio(info, info.default_audio(None), out_dir=tmp_path / "c")
    assert a.path == b.path
    assert (media.stat().st_mtime_ns, media.stat().st_size) == before


@needs_ffmpeg
def test_bad_ranges_rejected(tmp_path):
    media = make_offset_media(tmp_path, "mkv")
    info = probe(media)
    with pytest.raises(MediaError):
        extract_audio(info, info.default_audio(None), Fraction(3), Fraction(2), out_dir=tmp_path)
    with pytest.raises(MediaError):
        extract_audio(info, info.default_audio(None), Fraction(99), None, out_dir=tmp_path)
    with pytest.raises(MediaError):
        extract_audio(info, info.streams[0], out_dir=tmp_path)  # video stream


def test_probe_rejects_non_media(tmp_path):
    f = tmp_path / "notes.txt"
    f.write_text("hello")
    with pytest.raises(MediaError):
        probe(f)


@pytest.mark.parametrize("layout, channels, mode", [
    ("5.1(side)", 6, "center"), ("5.1", 6, "center"), ("7.1", 8, "center"), ("stereo", 2, "mix"),
    ("mono", 1, "mix"), ("quad", 4, "mix"), ("2.1", 3, "mix"), (None, 6, "center"), (None, 2, "mix"),
])
def test_auto_channel_is_the_centre_of_surround_audio(layout, channels, mode):
    from types import SimpleNamespace

    from kotowanko.media.extract import resolve_channel_mode
    stream = SimpleNamespace(channel_layout=layout, channels=channels)
    assert resolve_channel_mode("auto", stream) == mode
    assert resolve_channel_mode("left", stream) == "left"  # an explicit choice stays
