"""JSON-lines protocol shared by worker scripts (stdlib only).

Protocol events go to the original stdout file descriptor; anything libraries
print is diverted to stderr so it can never corrupt the stream.
"""
import json
import os
import resource
import sys
import time

_out = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
os.dup2(2, 1)
sys.stdout = sys.stderr
T0 = time.monotonic()


def emit(event: str, **data) -> None:
    data["event"] = event
    _out.write(json.dumps(data, ensure_ascii=False) + "\n")
    _out.flush()


def read_request() -> dict:
    return json.loads(sys.stdin.read())


def usage() -> dict:
    self_ = resource.getrusage(resource.RUSAGE_SELF)
    return {
        "wall_s": round(time.monotonic() - T0, 3),
        "cpu_user_s": round(self_.ru_utime, 3),
        "cpu_sys_s": round(self_.ru_stime, 3),
        "peak_rss_mb": round(self_.ru_maxrss / 1024, 1),
    }


def read_wav_mono16k(path: str):
    import wave

    import numpy as np
    with wave.open(path, "rb") as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError("expected mono 16-bit PCM WAV")
        sr = w.getframerate()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    return data.astype("float32") / 32768.0, sr


def run(main) -> None:
    try:
        main(read_request())
    except KeyboardInterrupt:
        emit("error", message="cancelled", kind="cancelled")
        sys.exit(130)
    except Exception as exc:  # report, never hang the parent
        import traceback
        emit("error", message=f"{type(exc).__name__}: {exc}", kind="exception",
             traceback=traceback.format_exc()[-4000:])
        sys.exit(1)
