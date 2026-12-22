# SPDX-License-Identifier: SUL-1.0
"""Replays two M4 splits with matched ridge models and seasonal baselines."""

import argparse
from collections import abc
import dataclasses
import hashlib
import io
import pathlib
import time

import numpy as np
import pandas as pd
from sklearn import linear_model

_HASHES = {
    "Hourly-test": (
        "71a57fccb15e534d973626ada4fb87febf789e9317715b7cc6dd3b5f90db6f42"
    ),
    "Hourly-train": (
        "ea59b7783573c49077a835ab6465c7d66f1474783360f310988a9a737fbca62f"
    ),
    "Weekly-test": (
        "3b2bc4be8e636e802260dcd843ca3c5da40536a1fbe1ecb3229a97dae4f44688"
    ),
    "Weekly-train": (
        "d478d3f6ed673e6ed3c2cb0fbed5425f72eedd51318ebebeb0b5ecfcefc37714"
    ),
}


def read(folder: pathlib.Path, name: str) -> pd.DataFrame:
    """Verifies the split before parsing it, including the published row IDs."""
    data = (folder / f"{name}.csv").read_bytes()
    if hashlib.sha256(data).hexdigest() != _HASHES[name]:
        raise ValueError(f"Unexpected M4 data in {name}.csv")
    return pd.read_csv(io.BytesIO(data), index_col=0).sort_index()


@dataclasses.dataclass(frozen=True)
class Split:
    """Stores the forecast horizon and feature choices for one split."""

    name: str
    horizon: int
    period: int
    freq: str

    @property
    def lags(self) -> list[int]:
        """Returns short lags and the neighborhood of one seasonal cycle."""
        return [1, 2, 3, self.period - 1, self.period, self.period + 1]

    def history(self, folder: pathlib.Path) -> dict[str, np.ndarray]:
        """Reads unequal histories and removes only right-hand CSV padding."""
        raw = read(folder, f"{self.name}-train")
        result = {}
        for key, row in raw.iterrows():
            values = row.to_numpy()[: row.count()]
            if not np.isfinite(values).all():
                raise ValueError(f"Missing observations within {key}")
            result[key] = values
        return result

    def standardize(self, series: dict[str, np.ndarray]) -> pd.DataFrame:
        """Creates relative time indices without encoding artificial dates."""
        frames = []
        for key, values in series.items():
            dates = pd.date_range(
                end="2020-12-27", periods=len(values), freq=self.freq
            )
            frames.append(
                pd.DataFrame(
                    {
                        "unique_id": key,
                        "ds": dates,
                        "y": (values - values.mean()) / values.std(),
                    }
                )
            )
        return pd.concat(frames, ignore_index=True)

    def pooled(self, data: pd.DataFrame, strategy: str) -> np.ndarray:
        """Fits one shared regression or one per forecast lead."""
        import falak_ml.forecast as forecast  # pylint: disable=import-outside-toplevel

        ridge = forecast.regression(
            linear_model.Ridge(),
            lags=self.lags,
            windows=(),
            ewm=(),
            calendar=False,
            scale=False,
            strategy=strategy,
        )
        model = forecast.fit_regression(
            data, ridge, horizon=self.horizon, freq=self.freq
        )
        return (
            model.predict()["prediction"].to_numpy().reshape(-1, self.horizon)
        )

    def separate(self, data: pd.DataFrame) -> np.ndarray:
        """Fits a fresh model per ID on the same standardized examples."""
        return np.vstack(
            [
                self.pooled(rows, "recursive")
                for _, rows in data.groupby("unique_id", sort=True)
            ]
        )

    def mlforecast(self, data: pd.DataFrame) -> np.ndarray:
        """Runs the matched recursive configuration in MLForecast."""
        import mlforecast  # pylint: disable=import-outside-toplevel

        model = mlforecast.MLForecast(
            models={"ridge": linear_model.Ridge()},
            freq=self.freq,
            lags=self.lags,
            num_threads=1,
        )
        model.fit(data, static_features=[])
        frame = model.predict(self.horizon).sort_values(["unique_id", "ds"])
        return frame["ridge"].to_numpy().reshape(-1, self.horizon)

    def darts(self, data: pd.DataFrame) -> np.ndarray:
        """Runs the matched recursive configuration in Darts."""
        from darts import TimeSeries  # pylint: disable=import-outside-toplevel
        from darts.models import (  # pylint: disable=import-outside-toplevel
            SKLearnModel,
        )

        series = [
            TimeSeries.from_dataframe(
                group, time_col="ds", value_cols=["y"], freq=self.freq
            )
            for _, group in data.groupby("unique_id", sort=True)
        ]
        model = SKLearnModel(
            lags=[-lag for lag in self.lags], model=linear_model.Ridge()
        )
        model.fit(series)
        results = model.predict(n=self.horizon, series=series)
        return np.stack([item.univariate_values() for item in results])

    def predict(
        self, series: dict[str, np.ndarray], external: bool, repeats: int
    ) -> dict[str, np.ndarray]:
        """Generates every prediction before reading the test split."""
        data = self.standardize(series)
        values = list(series.values())
        centers = np.array([v.mean() for v in values])[:, None]
        scales = np.array([v.std() for v in values])[:, None]
        results = {
            "seasonal": np.stack(
                [np.resize(v[-self.period :], self.horizon) for v in values]
            )
        }
        models = {
            "pooled": lambda x: self.pooled(x, "recursive"),
            "separate": self.separate,
            "direct": lambda x: self.pooled(x, "direct"),
        }
        if external:
            models.update({"MLForecast": self.mlforecast, "Darts": self.darts})
        for name, method in models.items():
            result = _timed(method, data, name, repeats)
            if (
                result.shape != results["seasonal"].shape
                or not np.isfinite(result).all()
            ):
                raise ValueError(f"Invalid predictions for {name}")
            results[name] = result * scales + centers
            if name in ("MLForecast", "Darts"):
                np.testing.assert_allclose(
                    result,
                    (results["pooled"] - centers) / scales,
                    rtol=1e-7,
                    atol=1e-7,
                )
        return results

    def score(
        self, folder: pathlib.Path, external: bool, repeats: int
    ) -> pd.DataFrame:
        """Computes direction and magnitude errors on the published holdout."""
        series = self.history(folder)
        print(
            self.name,
            len(series),
            "series",
            sum(map(len, series.values())),
            "observations",
        )
        predictions = self.predict(series, external, repeats)
        test = read(folder, f"{self.name}-test")
        if list(test.index) != list(series) or test.shape[1] != self.horizon:
            raise ValueError("M4 test labels do not match training keys")
        actual = test.to_numpy()
        reference = np.array([v[-1] for v in series.values()])[:, None]
        scales = np.array(
            [
                np.abs(v[self.period :] - v[: -self.period]).mean()
                for v in series.values()
            ]
        )[:, None]
        if not (scales > 0).all() or not np.isfinite(actual).all():
            raise ValueError("Invalid test labels or seasonal scales")
        frames = []
        for name, values in predictions.items():
            errors = np.abs(values - actual)
            total = np.abs(values) + np.abs(actual)
            smape = np.divide(
                200 * errors, total, where=total > 0, out=np.zeros_like(errors)
            )
            misses = np.sign(values - reference) != np.sign(actual - reference)
            print(
                f"{name:12} {misses.sum():>6}/{misses.size}"
                f" ({misses.mean():.2%})  sMAPE {smape.mean():.3f}%"
                f"  MASE({self.period}) {(errors / scales).mean():.3f}"
            )
            frames.append(
                pd.DataFrame(
                    {
                        "split": self.name,
                        "model": name,
                        "unique_id": np.repeat(list(series), self.horizon),
                        "lead": np.tile(
                            np.arange(1, self.horizon + 1), len(series)
                        ),
                        "reference": np.repeat(reference, self.horizon),
                        "prediction": values.ravel(),
                        "actual": actual.ravel(),
                        "error": (values - actual).ravel(),
                        "absolute_error": errors.ravel(),
                        "miss": misses.ravel(),
                        "smape": smape.ravel(),
                        "scaled_error": (errors / scales).ravel(),
                    }
                )
            )
        return pd.concat(frames, ignore_index=True)


def _timed(
    method: abc.Callable, data: pd.DataFrame, name: str, repeats: int
) -> np.ndarray:
    """Checks repeatability and measures warm fit plus prediction time."""
    first = method(data)
    if repeats:
        elapsed = []
        for _ in range(repeats):
            start = time.perf_counter()
            repeated = method(data)
            elapsed.append(time.perf_counter() - start)
            np.testing.assert_allclose(repeated, first, rtol=1e-10, atol=1e-10)
        print(f"{name:12} median {np.median(elapsed):.3f} s")
    return first


def _summary(scores: pd.DataFrame) -> pd.DataFrame:
    """Pairs methods by series and samples whole histories for uncertainty."""
    rng = np.random.default_rng(391)
    results = []
    metrics = ["miss", "smape", "scaled_error"]
    for split, group in scores.groupby("split"):
        by_id = group.groupby(["model", "unique_id"])[metrics].mean()
        baseline = by_id.loc["seasonal"]
        draws = rng.integers(len(baseline), size=(2000, len(baseline)))
        for name in group["model"].unique():
            values = by_id.loc[name].loc[baseline.index]
            diff = (values - baseline).to_numpy()
            lower, upper = np.quantile(
                diff[draws].mean(axis=1), [0.025, 0.975], axis=0
            )
            row = {"split": split, "model": name, "series": len(values)}
            for index, metric in enumerate(metrics):
                row[metric] = values[metric].mean()
                row[f"{metric}_delta"] = diff[:, index].mean()
                row[f"{metric}_low"] = lower[index]
                row[f"{metric}_high"] = upper[index]
            results.append(row)
    return pd.DataFrame(results)


def main() -> None:
    """Runs the same protocol on weekly and hourly series independently."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=pathlib.Path)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    parser.add_argument("--external", action="store_true")
    parser.add_argument("--repeats", type=int, default=0)
    args = parser.parse_args()
    if args.repeats < 0:
        parser.error("--repeats must be nonnegative")
    splits = (Split("Weekly", 13, 52, "W-SUN"), Split("Hourly", 48, 24, "h"))
    scores = pd.concat(
        [
            split.score(args.folder, args.external, args.repeats)
            for split in splits
        ],
        ignore_index=True,
    )
    scores.to_csv(args.output, index=False)
    summary = args.output.with_name(f"{args.output.stem}-summary.csv")
    _summary(scores).to_csv(summary, index=False)


if __name__ == "__main__":
    main()
