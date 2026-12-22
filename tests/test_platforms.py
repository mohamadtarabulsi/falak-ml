# SPDX-License-Identifier: SUL-1.0
"""Rules of Windows, macOS and shared disks, imitated on any system."""

import contextlib
import csv
import dataclasses
import errno
import io
import os
import pathlib
import subprocess
import sys
import tempfile
import types

import numpy as np
import pandas as pd
import pytest
from scipy import signal

from falak_ml import forecast
from falak_ml import _native
from falak_ml import _output
from falak_ml import tables
from falak_ml.forecast import KalmanSystem
from falak_ml.forecast import _encoder_archive
from falak_ml.forecast import _ray_rounds
from falak_ml.forecast import _remote
from falak_ml.forecast import _state_space_fit
from falak_ml.forecast import read_data
from falak_ml.forecast import tabular_models
from falak_ml.tables import _boosters


@pytest.fixture(name="no_links")
def _no_links(monkeypatch):
    """Refuses hard links like a USB stick or a network folder."""

    def refuse(source, path):
        raise OSError(errno.EOPNOTSUPP, "Operation not supported", path)

    monkeypatch.setattr(os, "link", refuse)


@pytest.fixture(name="windows_files")
def _windows_files(monkeypatch):
    """Refuses to rename or remove a file that is still open."""
    streams = []
    create = tempfile.NamedTemporaryFile

    def track(*args, **options):
        streams.append(create(*args, **options))
        return streams[-1]

    def closed(function):
        def call(path, *args, **options):
            for stream in streams:
                if stream.name == os.fspath(path) and not stream.closed:
                    raise PermissionError(errno.EACCES, "In use", path)
            return function(path, *args, **options)

        return call

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", track)
    for name in ("replace", "unlink"):
        monkeypatch.setattr(os, name, closed(getattr(os, name)))


@pytest.mark.usefixtures("no_links")
def test_files_are_published_without_hard_links(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    with _output.create_many(first, second) as (left, right):
        left.write_bytes(b"one")
        right.write_bytes(b"two")
    assert (first.read_bytes(), second.read_bytes()) == (b"one", b"two")
    assert set(tmp_path.iterdir()) == {first, second}


@pytest.mark.usefixtures("no_links")
def test_no_file_is_overwritten_without_hard_links(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    with pytest.raises(FileExistsError):
        with _output.create_many(first, second) as (left, right):
            left.write_bytes(b"one")
            right.write_bytes(b"two")
            second.write_bytes(b"winner")
    assert list(tmp_path.iterdir()) == [second]
    assert second.read_bytes() == b"winner"


@pytest.mark.usefixtures("no_links")
def test_a_full_disk_leaves_no_partial_copy(tmp_path, monkeypatch):
    def fail(source, target):
        target.write(source.read(1))
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(_output.shutil, "copyfileobj", fail)
    with pytest.raises(OSError, match="No space left"):
        with _output.create_many(tmp_path / "result") as (pending,):
            pending.write_bytes(b"complete")
    assert not list(tmp_path.iterdir())


@pytest.mark.usefixtures("no_links")
def test_training_rounds_are_saved_without_hard_links(tmp_path):
    # pylint: disable=protected-access
    path = tmp_path / "rounds"
    _ray_rounds._write(path, bytes(32), [], replace=False)
    first = path.read_bytes()
    with pytest.raises(FileExistsError):
        _ray_rounds._write(path, bytes([1] * 32), [], replace=False)
    assert path.read_bytes() == first
    _ray_rounds._write(path, bytes([1] * 32), [], replace=True)
    assert path.read_bytes() != first
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.usefixtures("windows_files")
def test_a_failed_save_reports_its_own_error(tmp_path):
    path = tmp_path / "encoder.json"
    _encoder_archive.write_archive(path, b"old")
    with pytest.raises(TypeError, match="bytes-like"):
        _encoder_archive.write_archive(path, "text is refused")
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == b"old"


@pytest.fixture(name="broken_lightgbm")
def _broken_lightgbm(tmp_path, monkeypatch):
    """Installs a LightGBM that fails like the real one without OpenMP."""
    (tmp_path / "lightgbm.py").write_text(
        'raise OSError("dlopen(lib_lightgbm.dylib, 0x0006): Library not '
        'loaded: @rpath/libomp.dylib\\n  Reason: tried: /opt/homebrew")\n',
        encoding="utf-8",
    )
    for name in list(sys.modules):
        if name.partition(".")[0] == "lightgbm":
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(tmp_path)


@pytest.mark.usefixtures("broken_lightgbm")
@pytest.mark.parametrize(
    ("system", "fix"),
    [("darwin", "brew install libomp"), ("linux", "libgomp1")],
)
def test_a_library_without_openmp_names_the_fix(system, fix, monkeypatch):
    monkeypatch.setattr(sys, "platform", system)
    with pytest.raises(ImportError, match=fix) as caught:
        _native.load("lightgbm")
    assert "libomp.dylib" in str(caught.value)
    assert "homebrew" not in str(caught.value)


@pytest.mark.usefixtures("broken_lightgbm")
def test_a_table_is_trained_without_the_broken_library(monkeypatch):
    monkeypatch.setattr(_boosters, "NAMES", ("lightgbm", "absent"))
    numbers = np.random.default_rng(0).normal(size=(60, 2))
    frame = pd.DataFrame(numbers, columns=["size", "price"])
    with pytest.warns(UserWarning, match="Continuing without lightgbm") as seen:
        fitted = tables.TablePredictor("price").fit(frame)
    assert len(seen) == 1
    names = set(fitted.leaderboard()["model"])
    assert "lightgbm" not in names
    assert {"linear", "forest"} <= names


_ROWS = "unique_id,ds,y\nCafé,2026-01-01,1\nCafé,2026-01-02,2\n"


@pytest.mark.parametrize(
    "content",
    [
        _ROWS.encode("utf-8-sig"),
        _ROWS.encode("utf-16"),
        _ROWS.replace(",", ";").encode(),
        _ROWS.replace(",", "\t").encode(),
        _ROWS.replace("\n", "\r\n").encode(),
        # Python on Windows adds a second \r to text that already has one.
        _ROWS.replace("\n", "\r\r\n").encode(),
        (_ROWS + "\n\n").encode(),
    ],
    ids=["utf-8", "utf-16", "semicolon", "tab", "windows", "doubled", "blank"],
)
def test_files_saved_by_excel(tmp_path, content):
    path = tmp_path / "sales.csv"
    path.write_bytes(content)
    frame = read_data(path)
    assert frame["unique_id"].tolist() == ["Café", "Café"]
    assert frame["ds"].tolist() == ["2026-01-01", "2026-01-02"]
    assert frame["y"].tolist() == ["1", "2"]


def test_a_blank_line_in_one_column_is_not_skipped(tmp_path):
    path = tmp_path / "one.csv"
    path.write_text("y\n1\n\n2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 3"):
        read_data(path)


def test_storage_names_become_valid_file_names():
    storage = pytest.importorskip("fsspec").filesystem("memory")
    with storage.open('/bucket/2026-01-01T06:00 "a"|b*.csv', "w") as stream:
        stream.write(_ROWS)
    url = 'memory://bucket/2026-01-01T06:00 "a"|b*.csv'
    with _remote.reading(url) as path:
        assert path.name == "2026-01-01T06_00 _a__b_.csv"
    assert len(read_data(url)) == 2


def _program(*arguments, cwd, encoding):
    # The tests may run from the source folder without an installed package.
    source = str(pathlib.Path(_native.__file__).parents[1])
    folders = os.pathsep.join([source, os.environ.get("PYTHONPATH", "")])
    return subprocess.run(
        [sys.executable, "-m", "falak_ml", *arguments],
        cwd=cwd,
        capture_output=True,
        env=os.environ | {"PYTHONIOENCODING": encoding, "PYTHONPATH": folders},
        check=False,
    )


def test_names_that_the_terminal_cannot_show(tmp_path):
    dates = pd.date_range("2026-01-01", periods=60)
    sales = pd.DataFrame({"Date": dates, "売上": range(60)})
    sales.to_csv(tmp_path / "sales.csv", index=False)
    arguments = ("auto", "sales.csv", "--horizon", "7", "--quality", "fast")
    result = _program(*arguments, cwd=tmp_path, encoding="cp1252")
    assert result.returncode == 0, result.stderr.decode()
    assert rb"\u58f2\u4e0a" in result.stdout
    saved = tmp_path / "sales-forecast" / "report.txt"
    assert "売上" in saved.read_text(encoding="utf-8")


def test_printed_rows_have_no_blank_lines_between_them(tmp_path, monkeypatch):
    main = pytest.importorskip("falak_ml.__main__")
    data = pathlib.Path(__file__).parents[1] / "examples"
    model = tmp_path / "model.joblib"
    printed = io.BytesIO()
    # Windows writes every \n of a text stream as \r\n.
    screen = io.TextIOWrapper(printed, encoding="cp1252", newline="\r\n")
    train = ("train", data / "observations.csv", "--save-model", model)
    predict = ("predict", data / "future.csv", "--trusted-model", model)
    for arguments in (train, predict):
        monkeypatch.setattr(sys, "argv", ["falak-ml", *map(str, arguments)])
        printed.truncate(0)
        printed.seek(0)
        monkeypatch.setattr(sys, "stdout", screen)
        main.main()
        screen.flush()
        monkeypatch.undo()
    assert b"\r\r\n" not in printed.getvalue()
    rows = list(csv.reader(io.StringIO(printed.getvalue().decode())))
    assert rows[0][:2] == ["row", "decision_time"]
    assert len(rows) > 2 and all(rows)


@pytest.mark.usefixtures("broken_lightgbm")
def test_default_forecast_models_skip_the_broken_library():
    with pytest.warns(UserWarning, match="Continuing without lightgbm"):
        chosen = tabular_models(2, preset="expanded")
    assert "ridge_direct" in chosen
    assert not [name for name in chosen if name.startswith("lightgbm")]
    with pytest.raises(ImportError, match="installed but can't start"):
        tabular_models(2, families=["lightgbm"])


@pytest.fixture(name="silent_products")
def _silent_products(monkeypatch):
    """Reports no overflow, as in matrix products on Apple silicon."""
    with np.errstate(all="ignore"):
        monkeypatch.setattr(
            np, "errstate", lambda **_: contextlib.nullcontext()
        )
        yield


def _kalman(transition=1.0, observation=1.0, variance=1.0):
    """A system with one state and one series."""
    return KalmanSystem(
        transition=[[transition]],
        observation=[[observation]],
        process_cov=[[1.0]],
        observation_cov=[[variance]],
        initial_mean=[1.0],
        initial_cov=[[1.0]],
    )


@pytest.mark.usefixtures("silent_products")
@pytest.mark.parametrize(
    "run, message",
    [
        (lambda: _kalman(1e250).filter([1, 2, 3]), "unstable"),
        (lambda: _kalman(1.0, 1e-150, 1e-300).filter([1e200]), "unstable"),
        (lambda: _kalman(1e250).filter([1]).predict(2), "range"),
        (lambda: _kalman(1e250).filter([1]).sample(2), "range"),
    ],
)
def test_kalman_results_never_overflow_unnoticed(run, message):
    with pytest.raises(ValueError, match=message):
        run()


def test_subspace_results_never_overflow_unnoticed(request):
    noise = np.random.default_rng(5).normal(size=200)
    values = signal.lfilter([1], [1, -0.8], noise)
    fit = forecast.fit_n4sid(values, order=1)
    fit = dataclasses.replace(fit, transition=fit.transition * 1e200)
    request.getfixturevalue("silent_products")
    for run in (fit.predict, fit.covariance, fit.sample):
        with pytest.raises(ValueError, match="unstable"):
            run(6)


@pytest.mark.usefixtures("silent_products")
@pytest.mark.parametrize("method", ["ols", "wls_var"])
def test_reconciled_samples_never_overflow_unnoticed(method):
    dates = pd.date_range("2025-01-01", periods=3)
    grid = pd.MultiIndex.from_product(
        [dates, ["a", "b", "total"], [0, 1]],
        names=["origin", "unique_id", "sample"],
    )
    rows = grid.to_frame(index=False).assign(
        horizon=1, model="m", prediction=-1e308, reference=0.0
    )
    rows["ds"] = rows["origin"] + pd.Timedelta(1, "D")
    rows["available_at"] = rows["ds"]
    rows["actual"] = rows["unique_id"].map({"a": 1.0, "b": 2.0, "total": 3.0})
    with pytest.raises(ValueError, match="numeric scale"):
        forecast.reconcile_samples(rows, {"total": ["a", "b"]}, method=method)


@pytest.mark.usefixtures("silent_products")
@pytest.mark.parametrize(
    "model, scale, message",
    [
        (forecast.vecm(lags=0), 1e200, "numerical"),
        (
            forecast.four_theta(normalize=False, seasonality=None),
            1e307,
            "range",
        ),
    ],
)
def test_forecasts_never_overflow_unnoticed(model, scale, message):
    steps = np.random.default_rng(9).normal(size=(2, 40)).cumsum(axis=1)
    dates = pd.date_range("2025-01-01", periods=42)
    history = pd.concat(
        pd.DataFrame({"unique_id": name, "ds": dates[:40], "y": scale * values})
        for name, values in zip("ab", steps)
    )
    future = pd.concat(
        pd.DataFrame({"unique_id": name, "ds": dates[40:]}) for name in "ab"
    )
    with pytest.raises(ValueError, match=message):
        model(history, future, freq="D")


class _Search:
    """Stops early a given number of times, then converges."""

    def __init__(self, stops):
        self.stops = stops
        self.calls = []

    def __call__(self, start, options):
        # The real backend also adds an entry, and fails if it finds one.
        assert "disp" not in options
        options["disp"] = 0
        self.calls.append((start, options.get("epsilon")))
        return types.SimpleNamespace(
            params=np.array([float(len(self.calls))]),
            mle_retvals={"converged": len(self.calls) > self.stops},
        )


def test_a_stopped_likelihood_search_continues_with_smaller_steps():
    search = _Search(stops=1)
    result = _state_space_fit.optimize(search, maxiter=5)
    assert result.mle_retvals["converged"]
    assert search.calls == [(None, None), (np.array([1.0]), 1e-7)]
    search = _Search(stops=9)
    result = _state_space_fit.optimize(search, maxiter=5)
    assert not result.mle_retvals["converged"]
    assert len(search.calls) == 3


def test_a_short_likelihood_search_reaches_the_same_forecast():
    pytest.importorskip("statsmodels")
    noise = np.random.default_rng(21).normal(size=120)
    values = 20 + signal.lfilter([1], [1, -0.6], noise)
    history = pd.DataFrame(
        {
            "unique_id": "a",
            "ds": pd.date_range("2025-01-01", periods=120),
            "y": values,
        }
    )
    future = pd.DataFrame(
        {"unique_id": "a", "ds": pd.date_range("2025-05-01", periods=3)}
    )
    full, short = (
        forecast.sarimax(maxiter=limit)(history, future, freq="D")
        for limit in (200, 12)
    )
    np.testing.assert_allclose(short.prediction, full.prediction, atol=5e-3)
    with pytest.raises(ValueError, match="did not converge"):
        forecast.sarimax(maxiter=1)(history, future, freq="D")
