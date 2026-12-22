# SPDX-License-Identifier: SUL-1.0
"""Reload a fitted predictor and plot the week held back from training."""

import argparse
from pathlib import Path
import tempfile

import pandas as pd

from falak_ml import forecast


def main() -> None:
    """Writes a two-series forecast chart using the bundled daily fixture."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("forecast.png"))
    options = parser.parse_args()

    data = pd.read_csv(
        Path(__file__).with_name("daily.csv"), parse_dates=["ds"]
    )
    cutoff = data["ds"].drop_duplicates().sort_values().iloc[-7]
    history = data.loc[data["ds"] < cutoff]
    actuals = data.loc[data["ds"] >= cutoff]
    predictor = forecast.Predictor(7).fit(
        history,
        models={"ridge": forecast.regression(lags=(1, 7))},
        windows=2,
        step=1,
        calibration_windows=5,
    )
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model"
        predictor.save(path)
        restored = forecast.Predictor.load(path)
        predictions = restored.predict_intervals(level=0.8)
    figure = forecast.plot_forecast(
        history, predictions, actuals=actuals, max_history=28
    )
    figure.savefig(options.output, dpi=145)
    print(f"Wrote {options.output}")


if __name__ == "__main__":
    main()
