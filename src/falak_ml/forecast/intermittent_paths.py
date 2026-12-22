# SPDX-License-Identifier: SUL-1.0
"""Renewal and independent occurrence models for intermittent counts."""

import dataclasses
import hashlib
import numbers

import numpy as np
import pandas as pd

from falak_ml.forecast._types import ForecasterBase
from falak_ml.forecast import _distributions
from falak_ml.forecast import _regression_features
from falak_ml.forecast import _validation


def _counts(values: np.ndarray) -> None:
    """Checks integer inputs within the exact range of float forecasts."""
    if (
        (values < 0).any()
        or (values >= 2**53).any()
        or (values != np.floor(values)).any()
    ):
        raise ValueError("Expected nonnegative integer counts below 2**53")


def _hazards(events: np.ndarray, length: int, shrinkage: float) -> np.ndarray:
    """Estimates the next-period sale probability by age since a sale."""
    # The first observed sale may follow an unknown gap. The final gap
    # contributes exposure only for the periods we actually observed.
    censored = length - 1 - events[-1]
    hits = np.bincount(np.diff(events), minlength=censored + 1)[1:]
    risk = hits[::-1].cumsum()[::-1]
    risk[:censored] += 1
    prior = len(events) / length
    rates = (hits + shrinkage * prior) / (risk + shrinkage)
    # The last entry covers any age beyond the observed risk set.
    return np.append(rates, prior)


@dataclasses.dataclass(frozen=True)
class _Sampler(ForecasterBase):
    """Fits separate occurrence and positive-size models for each item."""

    num_samples: int
    seed: int
    method: str
    shrinkage: float

    def _paths(self, key: str, values: np.ndarray, horizon: int) -> np.ndarray:
        """Simulates paths while tracking the time since each draw's sale."""
        paths = np.zeros((horizon, self.num_samples), dtype=np.int64)
        events = np.flatnonzero(values)
        if not events.size:
            return paths
        digest = hashlib.blake2s(str(key).encode(), digest_size=16).digest()
        rng = np.random.default_rng([self.seed, int.from_bytes(digest, "big")])
        sizes = values[events].astype(np.int64)
        hazards = (
            _hazards(events, len(values), self.shrinkage)
            if self.method == "renewal"
            else np.array([len(events) / len(values)])
        )
        age = np.full(self.num_samples, len(values) - 1 - events[-1])
        for step in paths:
            probability = hazards[np.minimum(age, len(hazards) - 1)]
            sale = rng.random(self.num_samples) < probability
            step[sale] = rng.choice(sizes, size=sale.sum())
            age += 1
            age[sale] = 0
        return paths

    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Uses a stable random stream per ID, independent of panel order."""
        panel = _regression_features.make_panel(
            history, future, freq, calendar=False
        )
        if panel.known.shape[2]:
            raise ValueError("Intermittent samples do not use covariates")
        _counts(panel.targets)
        paths = [
            self._paths(key, values, panel.horizon)
            for key, values in zip(
                panel.keys.unique_id.unique(), panel.targets, strict=True
            )
        ]
        rows = _distributions.expand(
            panel.keys, "sample", np.arange(self.num_samples)
        )
        rows["prediction"] = np.vstack(paths).ravel()
        return rows


def intermittent_samples(
    *,
    num_samples: int = 500,
    seed: int = 0,
    method: str = "renewal",
    shrinkage: float = 1.0,
) -> _Sampler:
    """Creates integer demand paths for probabilistic forecasting.

    Args:
        num_samples: Number of paths per item.
        seed: Nonnegative integer for reproducible simulation.
        method: "renewal" conditions on time since the most recent positive
            period. "iid" uses the same occurrence rate at every age.
        shrinkage: Pseudo-periods with the item's overall occurrence rate
            added to each age's observations in the renewal model. Zero uses
            empirical hazards. Unobserved ages use the overall rate.

    Returns:
        A model that samples observed positive counts with replacement at
        each simulated sale. Items without sales produce all-zero paths.
    """
    count = _validation.positive(num_samples, "num_samples")
    if (
        not isinstance(seed, (int, np.integer))
        or isinstance(seed, (bool, np.timedelta64))
        or seed < 0
    ):
        raise ValueError("seed must be a nonnegative integer")
    if method not in ("renewal", "iid"):
        raise ValueError("method must be renewal or iid")
    if (
        not isinstance(shrinkage, numbers.Real)
        or isinstance(shrinkage, (bool, np.timedelta64))
        or not np.isfinite(float(shrinkage))
        or shrinkage < 0
    ):
        raise ValueError("shrinkage must be finite and nonnegative")
    return _Sampler(count, int(seed), method, float(shrinkage))
