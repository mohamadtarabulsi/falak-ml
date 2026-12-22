# SPDX-License-Identifier: SUL-1.0
"""Does one task in a process of its own and reports to the server.

The server writes the task as one line of JSON to the standard input and keeps
the pipe open. When the pipe closes, the server is gone and this process ends
itself with the processes that it started. Answers are lines of JSON on the
original standard output, which nothing else can write to.
"""

from collections import abc
from concurrent.futures import process
import importlib
import json
import os
import pathlib
import re
import signal
import sys
import threading
import traceback
from typing import Any
import warnings

from falak_ml.assistant import _runs
from falak_ml.assistant import _words

# Function of each task. Each module is loaded only when it is needed.
_TASKS = {
    "list": ("_listing", "files"),
    "look": ("_look", "look"),
    "judge": ("_judgement", "judge"),
    "forecast": ("_forecasts", "forecast"),
    "settings": ("_forecasts", "with_settings"),
    "predict": ("_predictions", "predict"),
    "check": ("_past", "check"),
    "open": ("_results", "show"),
    "questions": ("_menu", "offered"),
    "answer": ("_menu", "answer"),
    "guide": ("_menu", "guide"),
}
_WITH_STAGES = ("judge", "forecast", "settings", "predict", "check", "answer")
_EXTRAS = {
    "openpyxl": "excel",
    "pyarrow": "columnar",
    "polars": "columnar",
    "lightgbm": "tables",
    "catboost": "tables",
}
# Errors name the extra that installs what they need.
_EXTRA = re.compile(r"falak-ml\[([\w-]+)\]")
# Such an error can come from a sheet that does not hold the table.
_ON_ROWS = re.compile(
    r"^(?!Cannot read the horizon).*\b(columns?|rows?)\b", re.DOTALL
)


class _Channel:
    """Sends messages through a private copy of the standard output."""

    def __init__(self):
        # The server takes the end of this stream for the end of the process.
        self._stream = os.fdopen(os.dup(1), "w", encoding="ascii")
        # Whatever a library prints goes to the log of the server.
        os.dup2(2, 1)

    def send(self, **message: Any) -> None:
        """Writes one message."""
        self._stream.write(json.dumps(message, allow_nan=False) + "\n")
        self._stream.flush()

    def stage(self, name: str, **more: str) -> None:
        """Tells what is happening now."""
        self.send(stage=name, **more)


def keep_helpers() -> None:
    """Lets Windows end the helpers of this process together with it.

    Windows ends every process of a job once nobody holds the job anymore.
    This process never lets go of it, so that happens however it ends.
    """
    jobs = importlib.import_module("win32job")
    job = jobs.CreateJobObject(None, "")
    kind = jobs.JobObjectExtendedLimitInformation
    limits = jobs.QueryInformationJobObject(job, kind)
    flag = jobs.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    limits["BasicLimitInformation"]["LimitFlags"] = flag
    jobs.SetInformationJobObject(job, kind, limits)
    this = importlib.import_module("win32api").GetCurrentProcess()
    jobs.AssignProcessToJobObject(job, this)
    job.Detach()


def _end_with_server(pipe: int) -> None:
    """Waits until the server is gone, then ends this task."""
    while os.read(pipe, 1024):
        pass
    # The server starts each task as the head of a new group. Never signal a
    # group that belongs to somebody else. Windows has no such groups.
    if os.name != "nt" and os.getpgrp() == os.getpid():
        os.killpg(os.getpid(), signal.SIGTERM)
    # Leave without waiting for models that are still being trained.
    # pylint: disable-next=protected-access
    os._exit(1)


def _own(entry: warnings.WarningMessage) -> bool:
    """Tells a warning meant for the user from one about a library."""
    here = str(pathlib.Path(__file__).parents[1])
    return entry.category.__module__.startswith("falak_ml") or (
        entry.category is UserWarning and entry.filename.startswith(here)
    )


def _missing(parts: dict[str, Any]) -> dict[str, str]:
    """Takes the notes about what is left out from the parts of an answer.

    What Falak says about a table must stay apart from the table.
    """
    notes = {}
    for name, part in parts.items():
        if isinstance(part, dict) and "note" in part:
            notes[name] = part.pop("note")
        elif isinstance(part, str) and part.endswith(_words.CUT):
            notes[name] = _words.CUT
    return notes


def _done(task: abc.Callable[..., dict], arguments: dict[str, Any]) -> dict:
    """Does a task and says if its table may be in another sheet."""
    try:
        return task(**arguments)
    except ValueError as error:
        advice = ""
        if "source" in arguments and _ON_ROWS.search(str(error)):
            files = importlib.import_module("falak_ml.assistant._files")
            advice = files.unread(arguments["source"], arguments["sheet"])
        if not advice:
            raise
        raise ValueError(f"{error}. {advice}") from error


def _run(request: dict, channel: _Channel) -> dict:
    """Does the task and adds the warnings that concern the user."""
    module, name = _TASKS[request["task"]]
    arguments = request["arguments"]
    if request["task"] in _WITH_STAGES:
        arguments["said"] = channel.stage
    channel.stage("Reading the file")
    package = importlib.import_module(f"falak_ml.assistant.{module}")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _done(getattr(package, name), arguments)
    said = dict.fromkeys(str(entry.message) for entry in caught if _own(entry))
    if said:
        shown = [_words.plain(text, 400) for text in said]
        result["from_file"]["warnings"] = shown
    cut = _missing(result["from_file"])
    return {**result, "not_shown": cut} if cut else result


def _install(error: ImportError) -> str:
    """Says how to add the package that an option needs."""
    package = (error.name or "").partition(".")[0]
    what = f"The package {package} is missing" if package else str(error)
    named = _EXTRA.search(str(error))
    extra = named[1] if named else _EXTRAS.get(package)
    where = "It must be added where Falak ML runs"
    if extra:
        whole = f'"falak-ml[assistant,{extra}]"'
        where += (
            f", with uv tool install --python 3.14 {whole} or python -m pip "
            f"install {whole}"
        )
    what = what.rstrip(".")
    return (
        f"{what}. {where}. The extension for Claude Desktop can't "
        "take more packages"
    )


def _explained(error: Exception) -> str:
    """Turns an error into one message and logs what nobody expected."""
    if isinstance(error, ImportError):
        return _install(error)
    if isinstance(error, (MemoryError, process.BrokenProcessPool)):
        return _runs.MEMORY
    if isinstance(error, (ValueError, OSError)) and str(error):
        return _words.for_tools(str(error))
    traceback.print_exception(error)
    kind = type(error).__name__
    return f"Falak ML failed with {kind}. The log of the server says more"


def main(channel: _Channel) -> None:
    """Reads the task from the server, does it and sends the result."""
    request = json.loads(sys.stdin.readline())
    # Libraries and their helpers must not wait for the pipe of the server.
    pipe = os.dup(0)
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
    threading.Thread(target=_end_with_server, args=[pipe], daemon=True).start()
    if os.name == "nt":
        keep_helpers()
    try:
        channel.send(result=_run(request, channel))
    # The user must get an answer whatever goes wrong in a library.
    # pylint: disable-next=broad-exception-caught
    except Exception as error:
        channel.send(error=_explained(error))


if __name__ == "__main__":
    CHANNEL = _Channel()
    main(CHANNEL)
