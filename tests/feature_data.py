# SPDX-License-Identifier: SUL-1.0
"""Reads and writes short feature histories for tests."""

import csv


def write(path, rows):
    """Writes short intraday examples with an unrelated, quoted payload."""
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["decision_time", "available_at", "series", "signal", "note"]
        )
        for decision, known, series, value in rows:
            writer.writerow(
                [
                    f"2025-02-01T{decision}",
                    f"2025-02-01T{known}",
                    series,
                    value,
                    " keep, λ ",
                ]
            )


def read(path):
    """Returns the rows from a generated feature file."""
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))
