# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from Darts 0.48.1 UberTLCDataset, Apache License 2.0.
# Modified to aggregate in chunks and keep missing coverage distinct from zero.
"""Counts New York pickups on each location's observed reporting window."""

from typing import BinaryIO

import numpy as np
import pandas as pd

from falak_ml.forecast._dataset_spec import Dataset

_REVISION = "63bb878b76f47f69b4527d50af57aac26dead983"
_LOCATIONS = tuple(str(i) for i in range(1, 266) if i not in (103, 104, 199))


def _pickups(interval: str, freq: str, periods: int, missing: int) -> Dataset:
    """Describes two views of the same original archive."""
    return Dataset(
        name=f"uber_tlc_{interval}",
        description=f"New York City {interval} Uber pickups by location",
        freq=freq,
        start="2015-01-01",
        periods=periods,
        targets=_LOCATIONS,
        size=70655400,
        sha256=(
            "b85c7373ce0b0186eb204e1460003303"
            "3abf0b2ce47cc97b4ca59e1ec6ec8bec"
        ),
        source="https://github.com/fivethirtyeight/uber-tlc-foil-response",
        license="Unspecified for data",
        credit="NYC Taxi and Limousine Commission via FiveThirtyEight",
        url=(
            "https://raw.githubusercontent.com/fivethirtyeight/"
            f"uber-tlc-foil-response/{_REVISION}/"
            "uber-trip-data/uber-raw-data-janjune-15.csv.zip"
        ),
        member="uber-raw-data-janjune-15.csv",
        extraction_limit=551672691,
        time_column="Pickup_date",
        missing=missing,
    )


PICKUPS = (
    _pickups("hourly", "h", 4344, 8684),
    _pickups("daily", "D", 181, 335),
)


def pickup_totals(
    stream: BinaryIO, item: Dataset, columns: tuple[str, ...]
) -> pd.DataFrame:
    """Resamples unsorted trip records without retaining individual rows."""
    dates = pd.date_range(
        item.start, freq=item.freq, periods=item.periods
    ).as_unit("ns")
    locations = pd.Index([int(column) for column in columns])
    totals = np.zeros((len(columns), len(dates)), dtype=np.int64)
    with pd.read_csv(
        stream, usecols=["locationID", "Pickup_date"], chunksize=250_000
    ) as chunks:
        for chunk in chunks:
            codes = locations.get_indexer(chunk["locationID"])
            keep = codes >= 0
            if not keep.any():
                continue
            times = pd.to_datetime(
                chunk.loc[keep, "Pickup_date"], format="%Y-%m-%d %H:%M:%S"
            )
            bins = dates.get_indexer(times.dt.floor(item.freq))
            if np.any(bins < 0):
                raise ValueError("Pickup outside the reporting calendar")
            positions = codes[keep] * len(dates) + bins
            totals.ravel()[:] += np.bincount(positions, minlength=totals.size)

    # A quiet hour inside the observed window has zero trips. Outside it
    # the location may not yet have started or may have stopped reporting.
    result = pd.DataFrame({"Pickup_date": dates})
    counts = totals.astype(float)
    for column, values in zip(columns, counts):
        observed = np.flatnonzero(values)
        if not observed.size:
            raise ValueError(f"No pickups for location {column}")
        values[: observed[0]] = np.nan
        values[observed[-1] + 1 :] = np.nan
    return pd.concat([result, pd.DataFrame(counts.T, columns=columns)], axis=1)
