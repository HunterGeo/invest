"""``coinbot dashboard``: a small read-only local web server (stdlib only).

Binds to 127.0.0.1 by default, serves one HTML page plus JSON endpoints:

    GET /                      the dashboard page
    GET /api/overview          prices, market, portfolio, sleeves, recent fills/events
    GET /api/equity            the bot's equity journal (total + per sleeve)
    GET /api/sleeve?id=..&symbol=..&days=..
                               candles + indicators + replayed and paper trades for one sleeve
"""

from __future__ import annotations

import json
import logging
import math
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from coinbot.dashboard.data import DashboardData

log = logging.getLogger("coinbot.dashboard")
PAGE = Path(__file__).with_name("index.html")


def _clean(o: Any) -> Any:
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def make_handler(data: DashboardData) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "coinbot-dashboard"

        def log_message(self, fmt: str, *args: Any) -> None:  # quiet access log
            log.debug("%s " + fmt, self.address_string(), *args)

        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj: Any, status: int = 200) -> None:
            body = json.dumps(_clean(obj), ensure_ascii=False, allow_nan=False, default=str).encode()
            self._send(status, body, "application/json; charset=utf-8")

        def do_GET(self) -> None:  # noqa: N802 - stdlib name
            url = urlparse(self.path)
            q = {k: v[-1] for k, v in parse_qs(url.query).items()}
            try:
                if url.path in ("/", "/index.html"):
                    self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                elif url.path == "/api/overview":
                    self._json(data.overview())
                elif url.path == "/api/equity":
                    self._json(data.equity())
                elif url.path == "/api/sleeve":
                    days = int(q["days"]) if q.get("days") else None
                    self._json(data.sleeve(q.get("id", ""), q.get("symbol") or None, days))
                else:
                    self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            except (KeyError, ValueError) as e:
                self._json({"error": str(e)}, HTTPStatus.BAD_REQUEST)
            except BrokenPipeError:
                pass
            except Exception as e:  # noqa: BLE001 - report, keep serving
                log.exception("dashboard request %s failed", self.path)
                self._json({"error": f"{type(e).__name__}: {e}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    return Handler


def serve(data: DashboardData, host: str = "127.0.0.1", port: int = 8787) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer((host, port), make_handler(data))
    httpd.daemon_threads = True
    return httpd
