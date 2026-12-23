# SPDX-License-Identifier: SUL-1.0
"""The server starts, stops and guards its port as a program of its own."""

import contextlib
import json
import os
import pathlib
import signal
import socket
import subprocess
import sys
import threading
import time

import pytest

pytest.importorskip("mcp")
# pylint: disable=wrong-import-position
import anyio
import httpx2
import mcp
from mcp.client import stdio
from mcp.client import streamable_http

from falak_ml.assistant import _http
from tests import assistant_client

# pylint: enable=wrong-import-position

# Windows has no such signals, so its tests leave them out.
_KILL = getattr(signal, "SIGKILL", None)
_ENDS = ["closed", *([signal.SIGTERM, signal.SIGHUP, _KILL] if _KILL else [])]


@pytest.fixture(name="shop")
def fixture_shop(tmp_path):
    return assistant_client.shop(tmp_path)


def _workers(parent):
    """Lists the processes that a server started, except on Windows."""
    if os.name == "nt":
        return []
    found = subprocess.run(
        ["ps", "-eo", "pid=,ppid=,stat="],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    rows = [line.split() for line in found.splitlines()]
    return [
        int(number)
        for number, above, state in rows
        if int(above) == parent and "Z" not in state
    ]


def _gone(process):
    """Tells whether a process has ended."""
    with contextlib.suppress(ProcessLookupError):
        os.kill(process, 0)
        return False
    return True


@pytest.mark.parametrize("end", _ENDS)
def test_nothing_is_left_when_the_server_ends(shop, end):
    """Claude closes the pipe first and then sends signals.

    SIGHUP comes when somebody closes the window of the terminal.
    """
    if end != "closed" and signal.getsignal(end) == signal.SIG_IGN:
        pytest.skip("nohup keeps a server running")
    scratch = shop.parent / "scratch"
    scratch.mkdir()
    options = assistant_client.command("--folder", shop, TMPDIR=str(scratch))

    def send(message):
        server.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
        server.stdin.flush()

    with subprocess.Popen(
        [options.command, *options.args],
        env=options.env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    ) as server:
        about = {
            "protocolVersion": "2025-11-25",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "1"},
        }
        send({"id": 1, "method": "initialize", "params": about})
        assert json.loads(server.stdout.readline())["id"] == 1
        send({"method": "notifications/initialized"})
        order = {"file": "sales.csv", "horizon": "7", "quality": "best"}
        call = {"name": "forecast_file", "arguments": order}
        send({"id": 2, "method": "tools/call", "params": call})
        assistant_client.until(lambda: any(scratch.iterdir()))
        time.sleep(1)
        workers = _workers(server.pid)
        assert len(workers) == 1 or os.name == "nt"
        if end == "closed":
            server.stdin.close()
        else:
            server.send_signal(end)
        code = server.wait(10)
        assert code == (0 if end == "closed" else -end)

    assistant_client.until(lambda: all(map(_gone, workers)))
    assert not (shop / "sales-forecast").exists()
    if end != _KILL:
        # Windows can't delete the folder of a process that still works.
        assert not list(scratch.iterdir())


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="Windows lacks it")
def test_nohup_keeps_the_server_after_the_window_is_closed(shop):
    options = assistant_client.command("--folder", shop, "--http", _free_port())
    code = "import os, signal, sys; signal.signal(1, signal.SIG_IGN); "
    code += "os.execv(sys.executable, sys.argv[1:])"
    with subprocess.Popen(
        [sys.executable, "-c", code, sys.executable, *options.args],
        env=options.env,
        stderr=subprocess.PIPE,
        text=True,
    ) as server:
        while "FALAK_ML_TOKEN" not in server.stderr.readline():
            assert server.poll() is None
        server.send_signal(signal.SIGHUP)
        with pytest.raises(subprocess.TimeoutExpired):
            server.wait(1)
        server.terminate()


def test_two_programs_can_use_the_same_folder_at_once(shop):
    async def forecast(folders):
        with open(os.devnull, "w", encoding="utf-8") as log:
            transport = stdio.stdio_client(
                assistant_client.command("--folder", shop), errlog=log
            )
            async with mcp.Client(transport) as client:
                answer = await client.call_tool(
                    "forecast_file",
                    {
                        "file": "sales.csv",
                        "horizon": "1 week",
                        "changes": assistant_client.QUICK,
                    },
                )
                folders.append(answer.structured_content["from_file"]["folder"])

    async def both():
        folders = []
        async with anyio.create_task_group() as group:
            group.start_soon(forecast, folders)
            group.start_soon(forecast, folders)
        return folders

    folders = anyio.run(both)
    assert sorted(map(os.path.basename, folders)) == [
        "sales-forecast",
        "sales-forecast-2",
    ]
    for folder in folders:
        assert len(list(pathlib.Path(folder).iterdir())) == 6


def _free_port():
    with socket.create_server(("127.0.0.1", 0)) as found:
        return found.getsockname()[1]


@pytest.fixture(name="site")
def fixture_site(shop):
    """A server that waits at a port, with its address and token."""
    port = _free_port()
    options = assistant_client.command(
        "--folder", shop, "--http", port, FALAK_ML_TOKEN="a-long-token"
    )
    with subprocess.Popen(
        [options.command, *options.args],
        env=options.env,
        stderr=subprocess.PIPE,
        text=True,
    ) as server:
        lines = [server.stderr.readline() for _ in range(3)]
        assert f"http://127.0.0.1:{port}/mcp" in lines[1]
        assert "Bearer a-long-token" in lines[2]

        def ready():
            with contextlib.suppress(OSError):
                socket.create_connection(("127.0.0.1", port)).close()
                return True
            return False

        assistant_client.until(ready)
        yield port, server
        server.terminate()


def test_the_port_needs_the_token_and_refuses_web_pages(site, shop):
    url = f"http://127.0.0.1:{site[0]}/mcp"
    key = {"Authorization": "Bearer a-long-token"}

    async def conversation():
        async with httpx2.AsyncClient(headers=key, timeout=60) as web:
            transport = streamable_http.streamable_http_client(
                url, http_client=web
            )
            async with mcp.Client(transport) as client:
                return await client.call_tool("list_files", {})

    answer = anyio.run(conversation)
    rows = answer.structured_content["from_file"]["files"]["rows"]
    assert rows[0][0] == (shop / "sales.csv").as_posix()
    call = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    for headers, code in (
        ({}, 401),
        ({"Authorization": "Bearer wrong"}, 401),
        ({**key, "Origin": "https://example.com"}, 403),
        ({**key, "Origin": "http://localhost:3000"}, 403),
        ({**key, "Host": "example.com"}, 421),
    ):
        reply = httpx2.post(url, json=call, headers=headers, trust_env=False)
        assert reply.status_code == code, headers


@pytest.mark.skipif(sys.platform != "linux", reason="reads /proc")
def test_the_port_is_closed_to_other_computers(site):
    lines = pathlib.Path("/proc/net/tcp").read_text(encoding="ascii")
    places = [line.split()[1] for line in lines.splitlines()[1:]]
    port = f":{site[0]:04X}"
    assert {place for place in places if place.endswith(port)} == {
        f"0100007F{port}"
    }


@pytest.mark.skipif(os.name == "nt", reason="uses POSIX signals")
def test_ctrl_c_ends_the_port_in_the_middle_of_a_run(site, shop):
    port, server = site

    async def conversation():
        key = {"Authorization": "Bearer a-long-token"}
        async with httpx2.AsyncClient(headers=key, timeout=60) as web:
            transport = streamable_http.streamable_http_client(
                f"http://127.0.0.1:{port}/mcp", http_client=web
            )
            async with mcp.Client(transport) as client:
                order = {"file": "sales.csv", "horizon": "7", "quality": "best"}
                await client.call_tool("forecast_file", order)

    def talk():
        with contextlib.suppress(BaseException):
            anyio.run(conversation)

    caller = threading.Thread(target=talk, daemon=True)
    caller.start()
    assistant_client.until(lambda: _workers(server.pid))
    (worker,) = _workers(server.pid)
    server.send_signal(signal.SIGINT)
    # A call may last for 45 seconds.
    server.wait(10)
    assistant_client.until(lambda: _gone(worker))
    assert not (shop / "sales-forecast").exists()
    caller.join(10)


@pytest.mark.parametrize("port", [-1, 0, 65536])
def test_a_port_that_nobody_could_use_is_refused(port):
    """With 0 the system takes any free port, and nobody hears which."""
    with pytest.raises(ValueError, match="Choose a port from 1 to 65535"):
        _http.run(None, port)


def test_a_wrong_start_is_explained(shop):
    def start(*options):
        command = assistant_client.command(*options)
        return subprocess.run(
            [command.command, *command.args],
            env=command.env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )

    wrong = start("--folder", shop / "nothing")
    assert wrong.returncode == 2 and "is not a folder" in wrong.stderr
    with socket.create_server(("127.0.0.1", 0)) as taken:
        port = taken.getsockname()[1]
        wrong = start("--folder", shop, "--http", port)
    assert wrong.returncode == 2 and "in use" in wrong.stderr.lower()
    done = start("--folder", shop)
    assert done.returncode == 0 and not done.stdout
