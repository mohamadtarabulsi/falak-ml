# SPDX-License-Identifier: SUL-1.0
"""Checks portable scoring, including real requests to the loopback server."""

import contextlib
import http.client
import json
import select
import socket
import threading
import time
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import serving
from falak_ml.forecast import serving_http


def _fitted(known=True, label="001"):
    data = pd.DataFrame(
        {
            "ds": pd.date_range("2025-01-01", periods=45),
            "y": np.arange(45),
            "unique_id": label,
        }
    )
    if known:
        data["promo"] = np.arange(45) % 2
        data["known_at"] = "2024-01-01"
    return forecast.fit_regression(
        data,
        forecast.regression(strategy="stacked" if known else "recursive"),
        horizon=[1, 3] if known else 2,
        known=["promo"] if known else [],
    )


@pytest.fixture(name="archive")
def _archive(tmp_path):
    fitted = _fitted()
    path = tmp_path / "model.falak"
    forecast.save_regression(fitted, path)
    return fitted, str(path)


def test_batch_scores_only_requested_leads(archive, tmp_path):
    fitted, model = archive
    future = str(tmp_path / "future.csv")
    out = str(tmp_path / "out.csv")
    serving.main(["template", model, "--output", future])
    frame = pd.read_csv(future, dtype={"unique_id": str})
    assert list(frame) == ["unique_id", "ds", "promo", "known_at"]
    assert frame["ds"].tolist() == ["2025-02-15", "2025-02-17"]
    frame["promo"] = [0, 1]
    frame["known_at"] = "2025-02-14"
    frame.iloc[::-1].to_csv(future, index=False)
    args = ["predict", model, "--future", future, "--output", out]
    serving.main(args)
    expected = fitted.predict(future=frame).drop(columns="reference")
    actual = pd.read_csv(
        out, dtype={"unique_id": str}, parse_dates=["ds", "origin"]
    )
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)
    with pytest.raises(SystemExit):
        serving.main(args)
    assert actual["prediction"].tolist() == pd.read_csv(out).prediction.tolist()


def test_a_port_in_use_is_refused(archive):
    """Windows would let the second server take the first one's requests."""
    fitted, _ = archive
    with serving_http.Server(fitted, 0) as server:
        with pytest.raises(OSError):
            serving_http.Server(fitted, server.server_port)


def test_batch_recursive_without_covariates(tmp_path):
    model = str(tmp_path / "model.falak")
    fitted = _fitted(known=False)
    forecast.save_regression(fitted, model)
    path = tmp_path / "out.csv"
    serving.main(["predict", model, "--horizon", "4", "--output", str(path)])
    np.testing.assert_allclose(
        pd.read_csv(path).prediction, fitted.predict(4).prediction
    )


def test_batch_rejects_invalid_inputs(archive, tmp_path, capsys):
    _, model = archive
    out = tmp_path / "out.csv"
    future = tmp_path / "future.csv"
    args = ["predict", model, "--output", str(out)]
    future.write_text("unique_id,ds,y\n001,2025-02-15,3\n", encoding="utf-8")
    for options in ([], ["--future", str(future)], ["--horizon", "-1"]):
        with pytest.raises(SystemExit) as error:
            serving.main(args + options)
        assert error.value.code == 2
        assert "Traceback" not in capsys.readouterr().err
        assert not out.exists()


def test_corrupt_archive_never_serves(tmp_path, capsys):
    model = tmp_path / "bad.falak"
    model.write_bytes(b"bad archive")
    with pytest.raises(SystemExit):
        serving.main(["serve", str(model)])
    assert "Traceback" not in capsys.readouterr().err


def test_serve_command_exits_cleanly(archive, capsys):
    _, model = archive
    with mock.patch.object(
        serving_http.Server, "serve_forever", side_effect=KeyboardInterrupt
    ):
        serving.main(["serve", model, "--port", "0"])
    assert "http://127.0.0.1:" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        serving.main(["serve", model, "--port", "65536"])


@contextlib.contextmanager
def _server(fitted):
    with serving_http.Server(fitted, 0) as server:
        assert server.server_address[0] == "127.0.0.1"
        worker = threading.Thread(target=server.serve_forever, args=(0.01,))
        worker.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            worker.join(timeout=5)
            assert not worker.is_alive()


@pytest.fixture(name="port", scope="module")
def _port():
    with _server(_fitted(known=False)) as port:
        yield port


def _request(port, body=b"{}", method="POST", path="/predict", **headers):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    headers.setdefault("Content-Type", "application/json")
    try:
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        assert response.getheader("Content-Type") == "application/json"
        assert response.getheader("Cache-Control") == "no-store"
        return response.status, json.loads(response.read())
    finally:
        connection.close()


def test_http_checks_release_and_scores_from_archive(archive):
    fitted, model = archive
    rows = [
        {
            "unique_id": "001",
            "ds": f"2025-02-{day}",
            "promo": int(day == 17),
            "known_at": "2025-02-14",
        }
        for day in [17, 15]
    ]
    expected = fitted.predict(future=pd.DataFrame(rows))
    with _server(forecast.load_regression(model)) as port:
        for value in (True, None, "0", [], {}):
            invalid = [dict(rows[0], promo=value), rows[1]]
            assert _request(port, json.dumps({"future": invalid}))[0] == 422
        for field, value in (
            ("ds", None),
            ("unique_id", 1),
            ("known_at", 0),
            ("known_at", "2025-02-15"),
            ("y", 44),
        ):
            invalid = [dict(rows[0], **{field: value}), rows[1]]
            assert _request(port, json.dumps({"future": invalid}))[0] == 422
        assert _request(port)[0] == 422
        status, result = _request(port, json.dumps({"future": rows}))
    assert status == 200
    actual = pd.DataFrame(result["predictions"])
    assert "reference" not in actual
    assert actual["ds"].tolist() == [
        "2025-02-15T00:00:00",
        "2025-02-17T00:00:00",
    ]
    assert actual["unique_id"].tolist() == ["001", "001"]
    assert actual["horizon"].tolist() == [1, 3]
    np.testing.assert_allclose(actual.prediction, expected.prediction)


def test_http_is_repeatable_and_bounded(port):
    assert _request(port, method="GET", path="/health") == (
        200,
        {"status": "ok"},
    )
    status, default = _request(port)
    assert status == 200
    assert len(default["predictions"]) == 2
    assert len(_request(port, b'{"horizon":5}')[1]["predictions"]) == 5
    assert _request(port) == (status, default)
    assert _request(port, method="GET")[0] == 404
    assert _request(port, method="DELETE")[0] == 501
    assert _request(port, path="/")[0] == 404


@pytest.mark.parametrize(
    ("body", "status"),
    [
        (b"", 400),
        (b"\xff", 400),
        (b"[]", 422),
        (b'{"horizon":1,"horizon":2}', 422),
        (b'{"horizon":NaN}', 422),
        (b'{"horizon":true}', 422),
        (b'{"horizon":null}', 422),
        (b'{"horizon":1025}', 413),
        (b'{"future":[]}', 422),
        (b'{"future":"private.csv"}', 422),
        (b'{"future":[{}]}', 422),
        (b'{"future":[' + b"{}, " * 10000 + b"{}]}", 413),
        (b'{"model":"private.falak"}', 422),
    ],
)
def test_invalid_requests_do_not_echo_input(port, body, status):
    code, result = _request(port, body)
    assert code == status
    assert set(result) == {"error"}
    assert "private" not in result["error"]


@pytest.mark.parametrize(
    ("headers", "status"),
    [
        ({"Host": "other.example"}, 403),
        ({"Origin": "https://other.example"}, 403),
        ({"Content-Type": "text/plain"}, 415),
        ({"Content-Encoding": "gzip"}, 415),
        ({"Transfer-Encoding": "chunked"}, 415),
        ({"Content-Length": "-1"}, 400),
        ({"Content-Length": "1048577"}, 413),
    ],
)
def test_http_rejects_invalid_headers(port, headers, status):
    assert _request(port, **headers)[0] == status


def test_a_refusal_arrives_before_the_body_is_sent(port):
    """A client that still sends its body isn't cut off."""
    size = 300_000
    head = (
        f"POST /predict HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
        f"Content-Type: text/plain\r\nContent-Length: {size}\r\n\r\n"
    )
    with socket.create_connection(("127.0.0.1", port), timeout=5) as client:
        client.sendall(head.encode("ascii"))
        assert select.select([client], [], [], 5)[0]
        for _ in range(3):
            client.sendall(b"x" * (size // 3))
            time.sleep(0.05)
        client.shutdown(socket.SHUT_WR)
        with client.makefile("rb") as response:
            assert int(response.readline().split()[1]) == 415


@pytest.mark.parametrize(
    ("length", "status"),
    [
        ("", 411),
        ("Content-Length: 2\r\nContent-Length: 2\r\n", 400),
        ("Content-Length: 10\r\n", 400),
    ],
)
def test_http_rejects_bad_framing(port, length, status):
    request = (
        f"POST /predict HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
        f"Content-Type: application/json\r\n{length}\r\n{{}}"
    )
    with socket.create_connection(("127.0.0.1", port), timeout=5) as client:
        client.sendall(request.encode("ascii"))
        client.shutdown(socket.SHUT_WR)
        with client.makefile("rb") as response:
            assert int(response.readline().split()[1]) == status


def test_server_caps_id_size_before_forecasting():
    with _server(_fitted(known=False, label="x" * 257)) as port:
        assert _request(port)[0] == 413


def test_stalled_client_cannot_block_subsequent_requests(monkeypatch):
    with _server(_fitted(known=False)) as port:
        with monkeypatch.context() as patch:
            patch.setattr(serving_http, "_REQUEST_TIMEOUT", 0.05)
            with socket.create_connection(
                ("127.0.0.1", port), timeout=3
            ) as client:
                client.sendall(b"POST /predict HTTP/1.1\r\n")
                assert client.recv(1) == b""
        assert _request(port)[0] == 200
