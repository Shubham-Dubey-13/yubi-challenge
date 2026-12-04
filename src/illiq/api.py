"""Lightweight JSON HTTP API (stdlib ThreadingHTTPServer; zero extra dependencies)."""
from __future__ import annotations

import json
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .bond import Bond
from .engine import IlliqPricer
from .synth import generate_market, split_by_issuer


def _parse_bond(raw: dict) -> Bond:
    b = dict(raw)
    b["maturity"] = date.fromisoformat(b["maturity"])
    if b.get("issue_date"):
        b["issue_date"] = date.fromisoformat(b["issue_date"])
    return Bond(**b)


def handle_request(pricer: IlliqPricer, method: str, path: str, body: bytes = b"") -> tuple[int, dict]:
    """Pure request dispatcher: (method, path, body) -> (http_status, json_dict)."""
    if method == "GET":
        if path == "/health":
            return 200, {
                "status": "ok",
                "fitted": pricer.fitted,
                "valuation_date": pricer.valuation.isoformat(),
            }
        return 404, {"error": f"unknown route: {path}"}

    if method == "POST":
        try:
            data = json.loads(body.decode("utf-8"))
            level = float(data.get("level", 0.9))
            if path == "/price":
                res = pricer.price(_parse_bond(data["bond"]), data["obs"], level=level)
                return 200, res.to_dict()
            if path == "/price/batch":
                items = data["items"]
                if not isinstance(items, list) or not items:
                    raise ValueError("items must be a non-empty list")
                results = [
                    pricer.price(_parse_bond(item["bond"]), item["obs"], level=level).to_dict()
                    for item in items
                ]
                return 200, {"results": results}
            return 404, {"error": f"unknown route: {path}"}
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            return 400, {"error": str(exc)}

    return 405, {"error": f"method not allowed: {method}"}


def create_server(pricer: IlliqPricer, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    """Create a thread-safe HTTP JSON server backed by a fitted IlliqPricer."""

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            status, payload = handle_request(pricer, "GET", self.path)
            self._send(status, payload)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            status, payload = handle_request(pricer, "POST", self.path, raw)
            self._send(status, payload)

    return ThreadingHTTPServer((host, port), Handler)


def serve(host: str = "127.0.0.1", port: int = 8000, seed: int = 0) -> None:
    tr, ca, _ = split_by_issuer(generate_market(2500, seed), seed=seed)
    pricer = IlliqPricer(seed=seed).fit(tr, ca)
    srv = create_server(pricer, host=host, port=port)
    print(f"IlliqPrice API listening on http://{host}:{port}")
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
