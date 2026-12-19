"""Поддельный Home Assistant: тот же REST API, что нужен home_srv, поверх mock_home.json.

Для тестов и для ручной проверки режима mode: real без настоящего Home Assistant:
    python -m tests.fake_ha          # http://127.0.0.1:8123, токен fake-token
"""
from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from config import BASE_DIR
from services.home_srv import apply_service

TOKEN = "fake-token"


class FakeHA(ThreadingHTTPServer):
    def __init__(self, port: int = 0, verbose: bool = False):
        super().__init__(("127.0.0.1", port), _Handler)
        entities = json.loads((BASE_DIR / "services/mock_home.json").read_text(encoding="utf-8"))
        self.entities = {e["entity_id"]: e for e in entities}
        self.calls: list[tuple[str, dict]] = []
        self.verbose = verbose

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}"


class _Handler(BaseHTTPRequestHandler):
    server: FakeHA

    def _send(self, code: int, body) -> None:
        raw = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _authorized(self) -> bool:
        if self.headers.get("Authorization") == f"Bearer {TOKEN}":
            return True
        self._send(401, {"message": "Unauthorized"})
        return False

    def do_GET(self) -> None:
        if not self._authorized():
            return
        if self.path == "/api/states":
            self._send(200, list(self.server.entities.values()))
        else:
            self._send(404, {"message": "Not found"})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if not self._authorized():
            return
        parts = self.path.strip("/").split("/")
        entity = self.server.entities.get(body.pop("entity_id", ""))
        if len(parts) != 4 or parts[:2] != ["api", "services"] or entity is None:
            self._send(400, {"message": "Bad request"})
            return
        try:
            new = apply_service(entity, parts[3], body)
        except ValueError as e:
            self._send(400, {"message": str(e)})
            return
        self.server.entities[new["entity_id"]] = new
        self.server.calls.append((f"{parts[2]}.{parts[3]}", {"entity_id": new["entity_id"], **body}))
        self._send(200, [new])

    def log_message(self, format: str, *args) -> None:
        if self.server.verbose:
            super().log_message(format, *args)


if __name__ == "__main__":
    server = FakeHA(int(sys.argv[1]) if len(sys.argv) > 1 else 8123, verbose=True)
    print(f"Поддельный Home Assistant: {server.url}, токен {TOKEN}. Остановить: Ctrl+C")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
