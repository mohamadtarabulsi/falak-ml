# SPDX-License-Identifier: SUL-1.0
"""Pin a model's exact bytes before passing them to the joblib decoder."""

import hashlib
import pathlib
import sys
from unittest import mock

import joblib
import pytest

from falak_ml import __main__ as cli

_EXAMPLES = pathlib.Path(__file__).resolve().parents[1] / "examples"


def _run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["falak-ml", *map(str, args)])
    cli.main()


@pytest.mark.parametrize("operation", ["predict", "monitor"])
def test_checked_load(tmp_path, capsys, monkeypatch, operation):
    """A single changed byte fails before model decoding or output."""
    path = tmp_path / "model.joblib"
    _run(
        monkeypatch,
        "train",
        _EXAMPLES / "observations.csv",
        "--save-model",
        path,
    )
    output = capsys.readouterr().out
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    assert f"Model SHA-256 {digest}" in output
    assert "Training prevalence baseline 0.2641" in output
    assert "Loss reduction +0.0508" in output
    args = (
        operation,
        _EXAMPLES / "future.csv",
        "--trusted-model",
        path,
        "--model-sha256",
    )
    if operation == "monitor":
        args = (*args[:-1], "--min-samples", "2", "--max-drift", "1", args[-1])
    _run(monkeypatch, *args, digest.upper())
    assert capsys.readouterr().out
    path.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))
    with mock.patch.object(joblib, "load") as decoder:
        for value in (digest, digest[:63], "z" * 64):
            with pytest.raises(SystemExit) as error:
                _run(monkeypatch, *args, value)
            assert error.value.code == 2
            captured = capsys.readouterr()
            assert "SHA-256" in captured.err and not captured.out
        decoder.assert_not_called()
