# SPDX-License-Identifier: SUL-1.0
"""Single-process loopback HTTP adapter for one fixed forecast origin."""

import contextlib
import http.server
import json
import os
import socket
import threading

from falak_ml.forecast import serving_model
from falak_ml.forecast.fitted import FittedRegression

_MAX_BYTES = 1024 * 1024
_READ_TIMEOUT = 5
_REQUEST_TIMEOUT = 30
_REST_TIMEOUT = 1


class Server(http.server.HTTPServer):
    """Serves one fitted model on the IPv4 loopback device."""

    # On Windows this option lets a second server take over a used port.
    allow_reuse_address = os.name == "posix"

    def __init__(self, fitted: FittedRegression, port: int = 8765):
        if not 0 <= port <= 65535:
            raise ValueError("Expected a port between 0 and 65535")
        self.scorer = serving_model.Scorer(fitted)
        super().__init__(("127.0.0.1", port), _Handler)


class _Handler(http.server.BaseHTTPRequestHandler):
    """Handles exactly one bounded request per connection."""

    server: Server
    refused = False

    def handle(self):
        self.connection.settimeout(_READ_TIMEOUT)
        # Stop clients that keep sending just enough to avoid idle timeouts.
        timer = threading.Timer(_REQUEST_TIMEOUT, self._expire)
        timer.start()
        try:
            with contextlib.suppress(OSError):
                super().handle()
                if self.refused:
                    self._discard()
        finally:
            timer.cancel()

    def _discard(self):
        """Reads the rest of a refused request.

        A connection that is closed with unread bytes can lose the reply.
        """
        self.connection.shutdown(socket.SHUT_WR)
        self.connection.settimeout(_REST_TIMEOUT)
        left = 2 * _MAX_BYTES
        while left > 0 and (part := self.connection.recv(65536)):
            left -= len(part)

    def _expire(self):
        with contextlib.suppress(OSError):
            self.connection.shutdown(socket.SHUT_RDWR)

    def log_message(self, format, *args):
        """Omits client-supplied text from the server console."""

    def _reply(self, status: int, body: dict):
        data = json.dumps(body, allow_nan=False).encode("utf-8")
        self.close_connection = True
        self.refused = status >= 400
        self.send_response_only(status)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def send_error(self, code, message=None, explain=None):
        """Suppresses reflected request text and server details."""
        self._reply(code, {"error": "Unsupported or malformed request"})

    def _accept(self, endpoint: str) -> bool:
        expected = f"127.0.0.1:{self.server.server_port}"
        if self.server.server_port == 80:
            expected = "127.0.0.1"
        if (
            self.headers.get_all("Host") != [expected]
            or "Origin" in self.headers
        ):
            self._reply(403, {"error": "Expected a local non-browser client"})
            return False
        if self.path != endpoint:
            self._reply(404, {"error": "Unknown route"})
            return False
        return True

    def do_GET(self):  # pylint: disable=invalid-name
        """Returns a health check without any fitted data."""
        if self._accept("/health"):
            self._reply(200, {"status": "ok"})

    def _length(self) -> int | None:
        if (
            "Transfer-Encoding" in self.headers
            or "Content-Encoding" in self.headers
        ):
            self._reply(415, {"error": "Send an unencoded JSON body"})
            return None
        if (
            len(self.headers.get_all("Content-Type", [])) != 1
            or self.headers.get_content_type() != "application/json"
        ):
            self._reply(415, {"error": "Expected application/json"})
            return None
        sizes = self.headers.get_all("Content-Length", [])
        if not sizes:
            self._reply(411, {"error": "Content-Length required"})
            return None
        size = sizes[0]
        if len(sizes) != 1 or not size.isascii() or not size.isdecimal():
            self._reply(400, {"error": "Invalid Content-Length"})
            return None
        if len(size) > 7 or int(size) > _MAX_BYTES:
            self._reply(413, {"error": "Request exceeds 1 MiB"})
            return None
        return int(size)

    def do_POST(self):  # pylint: disable=invalid-name
        """Scores one future panel without taking a path or model parameter."""
        if not self._accept("/predict"):
            return
        size = self._length()
        if size is None:
            return
        payload = self.rfile.read(size)
        if len(payload) != size:
            self._reply(400, {"error": "Incomplete body"})
            return
        try:
            response = self.server.scorer.score_json(payload)
        except serving_model.LimitExceeded:
            self._reply(413, {"error": "Forecast exceeds local serving limits"})
        except (json.JSONDecodeError, UnicodeError, RecursionError):
            self._reply(400, {"error": "Expected a UTF-8 JSON object"})
        except (ValueError, TypeError, ArithmeticError):
            self._reply(
                422,
                {"error": "Check horizon, keys, values and release times"},
            )
        else:
            self._reply(200, response)
