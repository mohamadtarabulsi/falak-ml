# SPDX-License-Identifier: SUL-1.0
"""Does each task in a process of its own that can be stopped at any time."""

import collections
from collections import abc
import functools
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

_STARTING = "Starting"
_WAITING = "Waiting for another run to finish"
# Seconds that a process gets to end by itself.
_GRACE = 5
# Most seconds that the server waits for its runs when it ends.
_FAREWELL = 1.5
# Finished runs that are remembered, of each kind.
_KEPT = 20
_MOST_WAITING = 5
_QUICK_AT_ONCE = 4
# Windows has no such signal and does not need it.
_KILL = getattr(signal, "SIGKILL", signal.SIGTERM)
MEMORY = (
    "The computer ended the run, most likely because its memory was full. "
    "Close other programs, or use a file with fewer rows or series"
)


def _signal(process: subprocess.Popen, number: int) -> None:
    """Signals a process and everything that it started."""
    if os.name == "nt":
        # The worker has told Windows to end its helpers with it.
        process.kill()
        return
    try:
        os.killpg(process.pid, number)
    # macOS answers so if all of them have already ended.
    except (ProcessLookupError, PermissionError):
        pass


def _remove(folder: str) -> None:
    """Deletes a folder, on Windows once nobody uses it anymore."""
    end = time.monotonic() + 1
    shutil.rmtree(folder, ignore_errors=True)
    while os.path.exists(folder) and time.monotonic() < end:
        time.sleep(0.05)
        shutil.rmtree(folder, ignore_errors=True)


def _environment(folder: str, web: bool) -> dict[str, str]:
    """Keeps files of libraries in one place and libraries off the network."""
    places = ("TMPDIR", "TEMP", "TMP", "JOBLIB_TEMP_FOLDER")
    # Never import a module that lies in the folder of the user.
    added = {name: folder for name in places} | {"PYTHONSAFEPATH": "1"}
    added["HF_HUB_DISABLE_TELEMETRY"] = "1"
    if not web:
        added |= {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    # Threads that wait must not hold up other programs on a busy computer.
    return {"OMP_WAIT_POLICY": "PASSIVE", **os.environ, **added}


class Run:
    """One task with its current stage and, at the end, its answer.

    Attributes:
        name: Word that a later call uses to find the run.
        stage: What is happening now.
        result: The answer, once there is one.
        error: Message for the user if the task failed.
        stopped: Whether somebody asked to stop it.
        done: Set when the answer is there.
        gone: Set when the process and its files are gone, too.
        long: Whether it trains models.
        behind: Name of the run that has to end first, while this one waits.
    """

    def __init__(self, request: dict[str, Any], long: bool, web: bool):
        self.name = secrets.token_hex(4)
        self.long = long
        self.stage = _STARTING
        self.behind: str | None = None
        self.result: dict | None = None
        self.error: str | None = None
        self.stopped = False
        self.done = threading.Event()
        self.gone = threading.Event()
        self._begun = time.monotonic()
        self._request = json.dumps(request)
        self._web = web
        self._process: subprocess.Popen | None = None
        # Hidden folder that the process fills and then renames.
        self._draft: str | None = None
        # A signal can call stop in the middle of a call.
        self._lock = threading.RLock()

    @property
    def seconds(self) -> int:
        """Whole seconds since the run was asked for."""
        return int(time.monotonic() - self._begun)

    @property
    def works(self) -> bool:
        """Whether its process is there."""
        return self._process is not None

    def work(
        self,
        slots: threading.Semaphore,
        ahead: abc.Callable[[], str | None],
    ) -> None:
        """Waits for a free slot and does the task.

        Args:
            slots: Taken for as long as the task runs.
            ahead: Names a run that has a slot.
        """
        try:
            free = slots.acquire(blocking=False)
            while not free and not self.stopped:
                self.stage, self.behind = _WAITING, ahead()
                free = slots.acquire(timeout=0.1)
            self.behind = None
            if free:
                try:
                    self._work()
                finally:
                    slots.release()
        except OSError as error:
            self.error = f"Could not start the run: {error}"
        finally:
            self.done.set()
            self.gone.set()

    def _work(self) -> None:
        """Runs the process and removes its temporary files."""
        with tempfile.TemporaryDirectory(
            prefix="falak-ml-", ignore_cleanup_errors=True
        ) as folder:
            process = self._start(folder)
            if process is None:
                return
            with process:
                process.stdin.write(self._request + "\n")
                process.stdin.flush()
                self._listen(process)
                code = self._end(process)
        # Windows keeps the folder until the last helper has ended.
        _remove(folder)
        if self._draft is not None:
            _remove(self._draft)
        if self.result is None and self.error is None and not self.stopped:
            self.error = "The run ended early. The log of the server says more"
            if code == -_KILL:
                self.error = MEMORY

    def _start(self, folder: str) -> subprocess.Popen | None:
        """Starts the process, unless the run was stopped before."""
        with self._lock:
            if self.stopped:
                return None
            self.stage = _STARTING
            self._process = subprocess.Popen(
                [sys.executable, "-P", "-m", "falak_ml.assistant._worker"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                cwd=folder,
                env=_environment(folder, self._web),
                encoding="utf-8",
                start_new_session=True,
            )
            return self._process

    def _listen(self, process: subprocess.Popen) -> None:
        """Reads messages until the process is gone."""
        timer = threading.Timer(_GRACE, _signal, [process, signal.SIGTERM])
        for line in process.stdout:
            message = json.loads(line)
            self.stage = message.get("stage", self.stage)
            self._draft = message.get("draft", self._draft)
            if "stage" not in message:
                self.result = message.get("result")
                self.error = message.get("error")
                # The answer is here, whatever the process still does.
                self.done.set()
                timer.start()
        timer.cancel()

    def _end(self, process: subprocess.Popen) -> int:
        """Ends helpers that outlived the process and returns its exit code."""
        with self._lock:
            # Not yet collected, so nothing else can have this number.
            _signal(process, signal.SIGTERM)
            self._process = None
        try:
            return process.wait(_GRACE)
        except subprocess.TimeoutExpired:
            _signal(process, _KILL)
            return process.wait()

    def stop(self) -> None:
        """Ends the run and everything that it started."""
        with self._lock:
            if not self.done.is_set():
                self.stopped = True
            if self._process is not None:
                _signal(self._process, signal.SIGTERM)


class Runs:
    """Starts runs, one long one at a time, and remembers the last ones."""

    def __init__(self, web: bool = False):
        """Starts without runs.

        Args:
            web: Whether runs may use the network.
        """
        self._web = web
        self._runs: dict[str, Run] = collections.OrderedDict()
        self._long = threading.BoundedSemaphore(1)
        self._quick = threading.BoundedSemaphore(_QUICK_AT_ONCE)

    def start(self, task: str, arguments: dict, long: bool) -> Run:
        """Starts a task, or lines it up behind the current one.

        Raises:
            ValueError: If too many runs are waiting.
        """
        waiting = [
            run.name for run in self._runs.values() if not run.done.is_set()
        ]
        if long and len(waiting) > _MOST_WAITING:
            names = ", ".join(waiting)
            raise ValueError(
                f"{len(waiting)} runs are not finished yet. Wait for one or "
                f"stop one first: {names}"
            )
        ended = [
            run
            for run in self._runs.values()
            if run.long == long and run.done.is_set()
        ]
        for run in ended[:-_KEPT]:
            del self._runs[run.name]
        run = Run({"task": task, "arguments": arguments}, long, self._web)
        # A signal can end the server as soon as the thread works.
        self._runs[run.name] = run
        slots = self._long if long else self._quick
        ahead = functools.partial(self._working, long)
        threading.Thread(
            target=run.work, args=[slots, ahead], daemon=True
        ).start()
        return run

    def _working(self, long: bool) -> str | None:
        """Names the first run of a kind that has its turn."""
        runs = [run for run in list(self._runs.values()) if run.long == long]
        return next((run.name for run in runs if run.works), None)

    def get(self, name: str) -> Run:
        """Finds a run by its name.

        Raises:
            ValueError: If there is no such run.
        """
        if name not in self._runs:
            raise ValueError(
                f"There is no run {name!r}. Only the last {_KEPT} are kept, "
                "and none after the program that started them has closed. "
                "list_files shows every saved result"
            )
        return self._runs[name]

    def stop(self) -> None:
        """Ends every run and waits until their temporary files are gone."""
        runs = list(self._runs.values())
        for run in runs:
            run.stop()
        end = time.monotonic() + _FAREWELL
        for run in runs:
            run.gone.wait(max(0, end - time.monotonic()))
