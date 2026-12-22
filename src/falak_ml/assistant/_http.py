# SPDX-License-Identifier: SUL-1.0
"""Opens the server to other programs on this computer, and only to them."""

import errno
import hmac
import os
import secrets
import socket
import sys
from typing import Any

from mcp.server import mcpserver
from mcp.server import transport_security
from starlette import responses
import uvicorn

_HOST = "127.0.0.1"
_VARIABLE = "FALAK_ML_TOKEN"


class _Locked:
    """Lets a request pass only if it carries the token.

    Without it every program and every user of the computer could read the
    allowed folders.
    """

    def __init__(self, app: Any, token: str):
        self._app = app
        self._wanted = f"Bearer {token}".encode()

    async def __call__(self, scope, receive, send):
        """Answers one request."""
        given = dict(scope.get("headers", ())).get(b"authorization", b"")
        # Starting and stopping the application is not a request.
        if scope["type"] == "lifespan" or hmac.compare_digest(
            given, self._wanted
        ):
            await self._app(scope, receive, send)
            return
        refusal = responses.PlainTextResponse(
            "Send the token that falak-ml serve printed",
            status_code=401,
            headers={"WWW-Authenticate": "Bearer"},
        )
        await refusal(scope, receive, send)


def run(server: mcpserver.MCPServer, port: int) -> None:
    """Serves until the user stops the program.

    Args:
        server: Server with its tools.
        port: Free port of this computer.

    Raises:
        ValueError: If there is no such port or another program uses it.
    """
    if not 1 <= port <= 65535:
        raise ValueError(f"{port} is no port. Choose a port from 1 to 65535")
    token = os.environ.get(_VARIABLE) or secrets.token_urlsafe(24)
    try:
        socket.create_server((_HOST, port)).close()
    except OSError as error:
        if error.errno != errno.EADDRINUSE:
            raise
        # Each system has its own words for this.
        raise ValueError(
            f"Port {port} is in use. Close the program that uses it, or pick "
            "another number"
        ) from error
    print(
        f"Address: http://{_HOST}:{port}/mcp\n"
        f"Header: Authorization: Bearer {token}\n"
        f"Set {_VARIABLE} to keep the same token.",
        file=sys.stderr,
    )
    app = server.streamable_http_app(
        host=_HOST,
        # A web page always names its origin, so no page gets in.
        transport_security=transport_security.TransportSecuritySettings(
            allowed_hosts=[f"{_HOST}:{port}", f"localhost:{port}"]
        ),
    )
    uvicorn.run(
        _Locked(app, token),
        host=_HOST,
        port=port,
        log_level="warning",
        # Ctrl+C must not wait for a call that follows a long run.
        timeout_graceful_shutdown=1,
    )
