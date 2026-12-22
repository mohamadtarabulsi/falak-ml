# SPDX-License-Identifier: SUL-1.0
"""The end of the line inside a process that _device_processes started."""

import os
import pickle
import queue
import signal
import sys
import threading
import traceback
from typing import Any


class Line:
    """Talks to the parent over the pipes that began as stdin and stdout."""

    def __init__(self):
        self._orders = os.fdopen(os.dup(0), "rb")
        self._reports = os.fdopen(os.dup(1), "wb")
        # Anything that prints goes to stderr and cannot damage a message.
        os.dup2(2, 1)
        # Ctrl-C reaches the whole group. The parent decides what comes next.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        self._inbox = queue.SimpleQueue()
        threading.Thread(target=self._listen, daemon=True).start()

    def _listen(self) -> None:
        """Collects messages and leaves as soon as the parent has gone."""
        try:
            while True:
                self._inbox.put(pickle.load(self._orders))
        except (EOFError, OSError, pickle.UnpicklingError):
            leave(1)

    def receive(self) -> Any:
        """Waits for the next message."""
        return self._inbox.get()

    def send(self, kind: str, value: object = None) -> None:
        """Reports one event."""
        pickle.dump((kind, value), self._reports, protocol=5)
        self._reports.flush()

    def fail(self, error: Exception) -> None:
        """Reports an error with its trace, keeping its type if possible."""
        trace = "".join(traceback.format_exception(error))
        try:
            pickle.loads(pickle.dumps(error))
        except Exception:  # pylint: disable=broad-exception-caught
            error = RuntimeError(f"{type(error).__name__}: {error}")
        self.send("failed", (error, trace))


def leave(code: int) -> None:
    """Ends at once, since a shutdown can wait for a peer that failed."""
    sys.stderr.flush()
    os._exit(code)  # pylint: disable=protected-access
