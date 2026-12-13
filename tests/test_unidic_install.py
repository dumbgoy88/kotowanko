"""install_unidic against a local fake server: resume, size check, zip-slip guard."""
import http.server
import io
import threading
import zipfile

import pytest

from kotowanko.japanese import morph


def _zip(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in entries.items():
            z.writestr(name, data)
    return buf.getvalue()


@pytest.fixture
def serve(monkeypatch):
    state = {"data": b"", "ranges": []}

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            rng = self.headers.get("Range")
            data = state["data"]
            if rng:
                start = int(rng.split("=")[1].split("-")[0])
                state["ranges"].append(start)
                self.send_response(206)
                body = data[start:]
            else:
                self.send_response(200)
                body = data
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/unidic.zip"
    monkeypatch.setattr(morph, "UNIDIC_URL", url)

    def set_data(data):
        state["data"] = data
        monkeypatch.setitem(morph.UNIDIC_INFO, "download_bytes", len(data))
    yield set_data, state
    srv.shutdown()


def test_install_resumes_and_unpacks(tmp_path, serve):
    set_data, state = serve
    data = _zip({"unidic-3.1.0/sys.dic": b"x" * 5000, "unidic-3.1.0/matrix.def": b"big"})
    set_data(data)
    dest = tmp_path / "dicts" / "unidic-3.1.0"
    dest.parent.mkdir(parents=True)
    (dest.parent / "unidic-3.1.0.zip.part").write_bytes(data[:1000])  # interrupted earlier
    out = morph.install_unidic(dest)
    assert state["ranges"] == [1000]
    assert (out / "sys.dic").read_bytes() == b"x" * 5000
    assert not (out / "matrix.def").exists() and (out / "version").read_text().startswith("unidic-")
    assert not (dest.parent / "unidic-3.1.0.zip.part").exists()


def test_install_rejects_zip_slip(tmp_path, serve):
    set_data, _ = serve
    set_data(_zip({"../evil.txt": b"pwned", "unidic-3.1.0/sys.dic": b"x"}))
    with pytest.raises(RuntimeError, match="unsafe path"):
        morph.install_unidic(tmp_path / "d" / "unidic-3.1.0")
    assert not (tmp_path / "evil.txt").exists()


def test_install_rejects_truncated_download(tmp_path, serve, monkeypatch):
    set_data, _ = serve
    set_data(_zip({"unidic-3.1.0/sys.dic": b"x"}))
    monkeypatch.setitem(morph.UNIDIC_INFO, "download_bytes", 10**9)
    with pytest.raises(RuntimeError, match="download size"):
        morph.install_unidic(tmp_path / "d" / "unidic-3.1.0")
