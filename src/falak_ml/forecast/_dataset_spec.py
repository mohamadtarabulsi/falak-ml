# SPDX-License-Identifier: SUL-1.0
"""Metadata shared by pinned time-series sources."""

import dataclasses


@dataclasses.dataclass(frozen=True)
class Dataset:
    """Specifies one long-format view of a pinned archive or CSV file."""

    name: str
    description: str
    freq: str
    start: str
    periods: int
    targets: tuple[str, ...]
    size: int
    sha256: str
    source: str
    license: str
    credit: str
    url: str
    member: str | None = None
    missing: int = 0
    time_column: str | None = None
    time_format: str = "ISO8601"
    missing_dates: int = 0
    extraction_limit: int = 16 * 1024 * 1024
    calendar: str = "source"
    descending: bool = False
