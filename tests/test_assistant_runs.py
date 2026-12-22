# SPDX-License-Identifier: SUL-1.0
"""Runs work in their own process, one long one at a time, and end cleanly."""

from concurrent.futures import process
import importlib
import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import time

import pytest

from falak_ml.assistant import _runs
from falak_ml.assistant import _worker

# Windows has no such signal, so its tests leave it out.
_KILL = getattr(signal, "SIGKILL", None)
_ENDS = [signal.SIGTERM, _KILL] if _KILL else [signal.SIGTERM]
# What Windows calls the right to ask about a process and its answer.
_ASK = 0x1000
_STILL_ACTIVE = 259
# Stands in for the worker. It starts a helper as joblib does.
_WORKER = """
import json, os, pathlib, subprocess, sys, time
if os.name == "nt":
    from falak_ml.assistant import _worker
    _worker.keep_helpers()
request = json.loads(sys.stdin.readline())["arguments"]
def send(**message):
    print(json.dumps(message), flush=True)
send(stage="Working")
if "notes" in request:
    helper = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdout=subprocess.DEVNULL,
    )
    facts = {"ids": [os.getpid(), helper.pid], "place": os.getcwd(),
             "variables": dict(os.environ)}
    pathlib.Path(request["notes"]).write_text(json.dumps(facts))
if "draft" in request:
    send(stage="Saving the results", draft=request["draft"])
    os.mkdir(request["draft"])
    pathlib.Path(request["draft"], "report.txt").write_text("half")
time.sleep(request.get("seconds", 0))
if "signal" in request:
    os.kill(os.getpid(), request["signal"])
if "answer" in request:
    send(result=request["answer"])
time.sleep(request.get("late", 0))
"""


@pytest.fixture(name="runs")
def fixture_runs(tmp_path, monkeypatch):
    """Runs of a small script instead of the real worker."""
    script = tmp_path / "worker.py"
    script.write_text(_WORKER)
    start = subprocess.Popen

    def fake(command, **options):
        assert command[1:4] == ["-P", "-m", "falak_ml.assistant._worker"]
        return start([sys.executable, str(script)], **options)

    monkeypatch.setattr(_runs.subprocess, "Popen", fake)
    runs = _runs.Runs()
    yield runs
    runs.stop()


def _until(condition, seconds=10):
    """Waits for something that another process does."""
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "It did not happen in time"
        time.sleep(0.02)


def _works_on_windows(number):
    """Tells whether a process of Windows still works."""
    windows = importlib.import_module("win32api")
    try:
        found = windows.OpenProcess(_ASK, False, number)
    except windows.error:
        return False
    code = importlib.import_module("win32process").GetExitCodeProcess(found)
    return code == _STILL_ACTIVE


def _alive(number):
    """Tells whether a process still works."""
    if os.name == "nt":
        return _works_on_windows(number)
    try:
        os.kill(number, 0)
        if sys.platform == "linux":
            # Nobody may have collected the exit code yet.
            place = pathlib.Path(f"/proc/{number}/stat")
            text = place.read_text(encoding="ascii")
            return text.rpartition(")")[2].split()[0] != "Z"
    # It may also end between these steps.
    except (ProcessLookupError, FileNotFoundError):
        return False
    return True


def _facts(path):
    """Reads what the worker wrote about itself."""
    _until(lambda: path.exists() and path.read_text().endswith("}"))
    return json.loads(path.read_text())


def test_an_answer_ends_the_run(runs):
    run = runs.start("look", {"answer": {"x": 1}}, long=False)
    assert run.done.wait(10)
    assert (run.result, run.error, run.stopped) == ({"x": 1}, None, False)
    assert runs.get(run.name) is run


def test_the_answer_does_not_wait_for_a_slow_exit(runs):
    begun = time.monotonic()
    run = runs.start("forecast", {"answer": {}, "late": 60}, long=True)
    assert run.done.wait(10) and time.monotonic() - begun < 5


def test_stopping_ends_helpers_and_removes_temporary_files(runs, tmp_path):
    notes = tmp_path / "notes.json"
    run = runs.start(
        "forecast", {"notes": str(notes), "seconds": 60}, long=True
    )
    facts = _facts(notes)
    _until(lambda: run.stage == "Working")
    assert all(map(_alive, facts["ids"]))
    assert pathlib.Path(facts["place"]).name.startswith("falak-ml-")
    run.stop()
    assert run.done.wait(10)
    assert run.stopped and run.result is None and run.error is None
    _until(lambda: not any(map(_alive, facts["ids"])))
    assert not pathlib.Path(facts["place"]).exists()


def test_helpers_do_not_outlive_a_finished_run(runs, tmp_path):
    notes = tmp_path / "notes.json"
    run = runs.start("look", {"notes": str(notes), "answer": {}}, long=False)
    assert run.done.wait(10)
    _until(lambda: not any(map(_alive, _facts(notes)["ids"])))


@pytest.mark.parametrize("number", _ENDS)
def test_a_run_that_ends_early_leaves_no_half_result(runs, tmp_path, number):
    (tmp_path / "other").mkdir()
    draft = tmp_path / ".draft"
    order = {"draft": str(draft), "seconds": 60}
    if number == _KILL:
        order |= {"seconds": 0.2, "signal": number}
    run = runs.start("forecast", order, long=True)
    _until((draft / "report.txt").exists)
    if number == signal.SIGTERM:
        run.stop()
    assert run.gone.wait(10) and run.result is None
    assert not draft.exists() and (tmp_path / "other").exists()


@pytest.mark.skipif(os.name == "nt", reason="uses POSIX process groups")
def test_a_mac_refuses_to_signal_programs_that_have_ended(runs, monkeypatch):
    def refuse(group, number):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(_runs.os, "killpg", refuse)
    run = runs.start("look", {"answer": {"x": 1}}, long=False)
    assert run.gone.wait(10)
    assert (run.result, run.error) == ({"x": 1}, None)


def test_the_server_waits_for_the_end_of_its_files(runs, tmp_path):
    notes = tmp_path / "notes.json"
    order = {"notes": str(notes), "answer": {}}
    run = runs.start("look", order, long=False)
    assert run.done.wait(10)
    runs.stop()
    assert run.gone.is_set()
    assert not pathlib.Path(_facts(notes)["place"]).exists()


def test_a_folder_in_use_is_deleted_as_soon_as_it_is_free(
    tmp_path, monkeypatch
):
    delete = shutil.rmtree
    tries = []

    def later(folder, ignore_errors):
        tries.append(folder)
        if len(tries) == 3:
            delete(folder, ignore_errors)

    monkeypatch.setattr(_runs.shutil, "rmtree", later)
    # pylint: disable-next=protected-access
    _runs._remove(str(tmp_path))
    assert not tmp_path.exists() and len(tries) == 3


def test_long_runs_take_turns_and_quick_ones_pass(runs):
    first = runs.start("forecast", {"seconds": 60}, long=True)
    _until(lambda: first.stage == "Working")
    second = runs.start("forecast", {"answer": {}}, long=True)
    _until(lambda: second.stage == "Waiting for another run to finish")
    assert (first.behind, second.behind) == (None, first.name)
    quick = runs.start("look", {"answer": {}}, long=False)
    assert quick.done.wait(10) and not second.done.is_set()
    # Whoever waits can stop the run that is in the way.
    runs.get(second.behind).stop()
    assert second.done.wait(10) and second.result == {}
    assert first.stopped and second.behind is None


def test_a_waiting_run_can_be_stopped(runs, tmp_path):
    first = runs.start("forecast", {"seconds": 60}, long=True)
    _until(lambda: first.stage == "Working")
    notes = tmp_path / "notes.json"
    second = runs.start("forecast", {"notes": str(notes)}, long=True)
    second.stop()
    assert second.done.wait(5) and second.stopped
    assert not notes.exists() and not first.done.is_set()


def test_too_many_waiting_runs_are_refused(runs):
    names = [
        runs.start("forecast", {"seconds": 60}, long=True).name
        for _ in range(6)
    ]
    with pytest.raises(ValueError, match="6 runs are not finished") as wrong:
        runs.start("forecast", {"seconds": 60}, long=True)
    assert all(name in str(wrong.value) for name in names)
    assert runs.start("look", {"answer": {}}, long=False).done.wait(10)


@pytest.mark.skipif(os.name == "nt", reason="uses POSIX signals")
def test_a_run_that_dies_says_why(runs):
    full = runs.start("look", {"signal": _KILL}, long=False)
    odd = runs.start("look", {}, long=False)
    assert full.done.wait(10) and "memory was full" in full.error
    assert odd.done.wait(10) and "ended early" in odd.error


def test_only_the_last_finished_runs_are_remembered(runs, monkeypatch):
    monkeypatch.setattr(_runs, "_KEPT", 2)
    first = runs.start("forecast", {"answer": {"x": 1}}, long=True)
    assert first.done.wait(10)
    names = []
    for _ in range(4):
        run = runs.start("look", {"answer": {}}, long=False)
        assert run.done.wait(10)
        names.append(run.name)
    with pytest.raises(ValueError, match="There is no run"):
        runs.get(names[0])
    assert runs.get(names[-1]).result == {}
    # Quick runs do not push out the answer of a long one.
    assert runs.get(first.name).result == {"x": 1}


@pytest.mark.parametrize("web", [False, True])
def test_libraries_stay_off_the_network(web, tmp_path, runs):
    del runs  # The fixture puts the small script in place.
    notes = tmp_path / "notes.json"
    runs = _runs.Runs(web=web)
    run = runs.start("look", {"notes": str(notes), "answer": {}}, long=False)
    assert run.done.wait(10)
    facts = _facts(notes)
    variables = facts["variables"]
    assert variables.get("HF_HUB_OFFLINE") == (None if web else "1")
    assert variables["PYTHONSAFEPATH"] == "1"
    assert variables["TMPDIR"] == variables["JOBLIB_TEMP_FOLDER"]
    # Windows and macOS have more than one name for the same folder.
    places = map(os.path.realpath, (variables["TMPDIR"], facts["place"]))
    assert len(set(places)) == 1


@pytest.mark.parametrize("chosen, used", [(None, "PASSIVE"), ("ACTIVE",) * 2])
def test_waiting_threads_leave_the_processor_to_others(
    chosen, used, tmp_path, runs, monkeypatch
):
    if chosen:
        monkeypatch.setenv("OMP_WAIT_POLICY", chosen)
    else:
        monkeypatch.delenv("OMP_WAIT_POLICY", raising=False)
    notes = tmp_path / "notes.json"
    run = runs.start("look", {"notes": str(notes), "answer": {}}, long=False)
    assert run.done.wait(10)
    assert _facts(notes)["variables"]["OMP_WAIT_POLICY"] == used


def test_a_module_beside_the_table_is_never_run(tmp_path, monkeypatch):
    marker = tmp_path / "ran"
    for name in ("pandas", "json", "falak_ml"):
        (tmp_path / f"{name}.py").write_text(f"open({str(marker)!r}, 'w')")
    (tmp_path / "sales.csv").write_text("Date,Sales\n2026-01-01,1\n")
    monkeypatch.chdir(tmp_path)
    run = _runs.Runs().start("list", {"folders": [str(tmp_path)]}, long=False)
    assert run.done.wait(30) and run.error is None
    assert len(run.result["from_file"]["files"]["rows"]) == 1
    assert not marker.exists()


@pytest.mark.parametrize(
    "error, message",
    [
        (MemoryError(), "memory was full"),
        (process.BrokenProcessPool("killed"), "memory was full"),
        (
            ImportError("No module named catboost", name="catboost.core"),
            "catboost is missing.*assistant,tables",
        ),
        (ImportError("torch needs the neural extra"), "torch needs the neural"),
        (ValueError("No column 'a'"), "No column 'a'"),
        (KeyError("a"), "failed with KeyError"),
    ],
)
def test_errors_say_what_the_user_can_do(error, message):
    # pylint: disable-next=protected-access
    assert re.search(message, _worker._explained(error))


@pytest.mark.parametrize(
    "error, extra",
    [
        ('Install "falak-ml[chronos]" to use Chronos.', "chronos"),
        ("Install falak-ml[table-models].", "table-models"),
        ("Install falak-ml[prophet] to use this model.", "prophet"),
    ],
)
def test_the_command_installs_what_the_error_asks_for(error, extra):
    # pylint: disable-next=protected-access
    text = _worker._explained(ImportError(error))
    assert set(re.findall(r'"falak-ml\[assistant,(.*?)\]"', text)) == {extra}
    assert ".." not in text


def test_no_command_is_made_up_for_another_package():
    error = ImportError("Install PyTorch for neural models. See pytorch.org.")
    # pylint: disable-next=protected-access
    text = _worker._explained(error)
    assert text.startswith("Install PyTorch for neural models. See pytorch.org")
    assert "falak-ml[" not in text and "where Falak ML runs" in text


@pytest.mark.skipif(os.name == "nt", reason="uses POSIX process groups")
def test_a_worker_ends_when_its_server_is_gone():
    # The real worker with a task that takes a long time.
    code = (
        "import time; from falak_ml.assistant import _listing, _worker; "
        "_listing.files = lambda folders: time.sleep(60); "
        "_worker.main(_worker._Channel())"
    )
    with subprocess.Popen(
        [sys.executable, "-c", code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    ) as worker:
        request = {"task": "list", "arguments": {"folders": []}}
        worker.stdin.write(json.dumps(request) + "\n")
        worker.stdin.flush()
        assert "stage" in json.loads(worker.stdout.readline())
        time.sleep(1)
        assert worker.poll() is None
        worker.stdin.close()
        # macOS may deliver the signal only after the worker has left by itself.
        assert worker.wait(10) in (-signal.SIGTERM, 1)
