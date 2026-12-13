"""Loopback-only synthetic responses for translation tests."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from kotowanko.translate.server import TranslatorModel, add_model


def payload(body):
    return json.loads(body["messages"][-1]["content"])


def batch_reply(body):
    return json.dumps({"translations": [
        {"id": row["id"], "text": "Hello"} for row in payload(body)["translate"]
    ]})


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, data):
        raw = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path != "/v1/models":
            return self.send_error(404)
        self.server.model_queries += 1
        self.reply({"data": [{"id": "fake", "object": "model"}]})

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.send_error(404)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(body)
        try:
            content = self.server.respond(body)
        except Exception as exc:
            self.server.errors.append(exc)
            return self.send_error(500)
        self.reply({"choices": [{"message": {"role": "assistant", "content": content}}]})


@pytest.fixture
def fake_llm(request, isolated_xdg, monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    fmt = getattr(request, "param", "json-batch")
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        server.url = f"http://127.0.0.1:{server.server_port}"
        server.requests = []
        server.model_queries = 0
        server.errors = []
        server.respond = batch_reply if fmt == "json-batch" else lambda body: "Hello"
        add_model(TranslatorModel("fake", "endpoint", fmt, url=server.url), make_default=True)
        thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()
            if server.errors:
                raise server.errors[0]
