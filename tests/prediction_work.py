# SPDX-License-Identifier: SUL-1.0
"""Small tables with a planted answer, and the task that predicts it."""

import pathlib

import numpy as np
import pandas as pd

from falak_ml.assistant import _predictions
from falak_ml.tables import _lineup
from tests import assistant_work as work


def only_linear(monkeypatch):
    """Leaves only the linear model, which can find what is planted."""
    build = _lineup.models

    def models(classes, preset):
        found = build(classes, preset)
        return {name: found[name] for name in ("average", "linear")}

    monkeypatch.setattr(_lineup, "models", models)


def customers(count=150):
    """Customers often leave when they complain."""
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(
        {
            "Complaints": rng.integers(0, 10, count),
            "Color": rng.choice(["red", "blue"], count),
        }
    )
    mood = frame["Complaints"] + rng.normal(0, 2, count)
    frame["Left"] = np.where(mood > 5, "yes", "no")
    return frame


def houses(write):
    """Prices follow the size. The last 30 are unknown."""
    rng = np.random.default_rng(3)
    size = rng.normal(120, 25, 130).round(1)
    price = 1500.0 * size + rng.normal(0, 4000, 130)
    frame = pd.DataFrame({"Size": size, "Price": [write(p) for p in price]})
    frame.loc[100:, "Price"] = ""
    return frame, price[100:]


def learn(path, target, **options):
    """Predicts a column of a file as the server would."""
    given = {
        "new_rows": None,
        "new_sheet": None,
        "preset": "fast",
        "ignore": None,
        "group": None,
        "time": None,
        "metric": None,
        "sheet": None,
        "folders": [str(path.parent)],
        "folder": str(path.parent / "run"),
        "said": work.silent,
    }
    return _predictions.predict(str(path), target, **{**given, **options})


def predict(folder, frame, target, new=None, **options):
    """Writes a table, and new rows if there are any, and predicts a column."""
    path = folder / "customers.csv"
    frame.to_csv(path, index=False)
    if new is not None:
        options["new_rows"] = str(folder / "new.csv")
        new.to_csv(options["new_rows"], index=False)
    return learn(path, target, **options)


def saved(found, **options):
    """Opens the predictions as the user would."""
    folder = pathlib.Path(found["from_file"]["folder"])
    return pd.read_csv(folder / "predictions.csv", **options)


def _section(found, title):
    """Returns the lines under a title of the report."""
    _, _, text = found["from_file"]["report"].partition(f"{title}:\n")
    return text.partition("\n\n")[0]


def checks(found):
    """Returns what the report asks the user to check."""
    return _section(found, "Please check")


def notes(found):
    """Returns what the report says about reading the table."""
    return _section(found, "What was read differently")
