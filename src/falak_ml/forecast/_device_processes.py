# SPDX-License-Identifier: SUL-1.0
"""Starts one process per device, talks to it and never leaves it behind."""

from collections import abc
import contextlib
import dataclasses
import os
import pickle
import queue
import subprocess
import sys
import threading
import time

# A process that is killed takes its peers down with connection errors.
# Wait this long for the first cause before naming one of those.
_GRACE_SECONDS = 1.0


@dataclasses.dataclass(frozen=True)
class Worker:
    """A process and the device it uses."""

    name: str
    process: subprocess.Popen

    def send(self, message: object) -> None:
        """Passes on a request or an answer.

        A process that has ended is reported by its last message instead.
        """
        with contextlib.suppress(BrokenPipeError):
            pickle.dump(message, self.process.stdin, protocol=5)
            self.process.stdin.flush()

    def listen(self, inbox: queue.Queue) -> None:
        """Forwards every message, then the news that the process ended."""
        kind = ""
        while kind != "gone":
            try:
                kind, value = pickle.load(self.process.stdout)
            except (EOFError, pickle.UnpicklingError, ValueError):
                kind, value = "gone", None
            inbox.put((self, kind, value))
        self.process.stdout.close()

    def obituary(self) -> str:
        """Explains the end of a process that could not say why."""
        code = self.process.wait()
        reason = f"exit code {code}"
        if code < 0:
            reason = f"signal {-code}"
            if code == -9:
                reason += ", often a sign that the memory ran out"
        return (
            f"The process for {self.name} stopped early ({reason}). Its own "
            "messages are above. A smaller batch_size needs less memory."
        )


class Group:
    """One interpreter per device, which can import what this one can."""

    def __init__(
        self,
        module: str,
        devices: list[str],
        arguments: abc.Sequence[abc.Sequence[str]],
        settings: abc.Sequence[dict[str, str]] = (),
    ):
        """Starts all processes.

        Args:
            module: Name of the module to run.
            devices: Names from _devices.names.
            arguments: Command line strings for each process.
            settings: Extra environment variables for each process.
        """
        self.workers: list[Worker] = []
        self._inbox = queue.Queue()
        self._listeners = []
        threads = max(1, (os.cpu_count() or 1) // len(devices))
        paths = [path or os.getcwd() for path in sys.path]
        shared = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join(paths),
            "OMP_NUM_THREADS": str(threads),
        }
        # The option -P keeps the current folder out of the import path.
        command = [sys.executable, "-P", "-m", module]
        try:
            for name, options, own in zip(
                devices, arguments, settings or [{}] * len(devices), strict=True
            ):
                self._start(name, [*command, *options], shared | own)
        except BaseException:
            self.stop()
            raise

    def _start(self, name: str, command: list[str], variables: dict) -> None:
        # The process outlives this call. The method stop ends it.
        process = subprocess.Popen(  # pylint: disable=consider-using-with
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=variables,
        )
        worker = Worker(name, process)
        listener = threading.Thread(
            target=worker.listen, args=(self._inbox,), daemon=True
        )
        listener.start()
        self.workers.append(worker)
        self._listeners.append(listener)

    def receive(self) -> tuple[Worker, str, object]:
        """Waits for the next message, whose kind is gone after the last."""
        return self._inbox.get()

    def error(
        self, worker: Worker, failure: tuple[Exception, str] | None
    ) -> Exception:
        """Builds the error to raise after a message failed or gone."""
        deadline = time.monotonic() + _GRACE_SECONDS
        while failure is not None and time.monotonic() < deadline:
            with contextlib.suppress(queue.Empty):
                other, kind, _ = self._inbox.get(timeout=_GRACE_SECONDS / 10)
                if kind == "gone" and other.process.wait() != 1:
                    worker, failure = other, None
        if failure is None:
            return RuntimeError(worker.obituary())
        error, trace = failure
        error.add_note(f"Raised in the process for {worker.name}:\n{trace}")
        return error

    def stop(self) -> None:
        """Ends every process that is still running and frees its pipes."""
        for worker in self.workers:
            worker.process.kill()
        for worker in self.workers:
            worker.process.wait()
            with contextlib.suppress(BrokenPipeError):
                worker.process.stdin.close()
        for listener in self._listeners:
            listener.join()
