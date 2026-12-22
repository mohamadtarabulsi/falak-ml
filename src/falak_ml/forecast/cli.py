# SPDX-License-Identifier: SUL-1.0
"""Backtest and forecast a regular CSV panel from the command line."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import pathlib

import pandas as pd

from falak_ml import _output
from falak_ml import forecast


def _save(
    folder: pathlib.Path,
    result: forecast.Run,
    manifest: dict[str, object],
    *,
    include_report: bool,
    validation: pd.DataFrame | None = None,
) -> None:
    """Publishes the tables, settings and optional report in a new directory."""
    folder.mkdir(parents=True)
    try:
        extra = (folder / "report.html",) if include_report else ()
        if validation is not None:
            extra += (folder / "validation.csv",)
        with _output.create_many(
            folder / "backtest.csv",
            folder / "future.csv",
            folder / "leaderboard.csv",
            folder / "manifest.json",
            *extra,
        ) as (backtest, future, leaderboard, settings, *pages):
            result.backtest.to_csv(backtest, index=False)
            result.future.to_csv(future, index=False)
            result.leaderboard.to_csv(leaderboard, index=False)
            settings.write_text(
                json.dumps(manifest, allow_nan=False, indent=2, sort_keys=True)
                + "\n",
                encoding="utf-8",
            )
            if validation is not None:
                validation.to_csv(pages[-1], index=False)
            if include_report:
                pages[0].write_text(forecast.report(result), encoding="utf-8")
    except BaseException:
        # On a failed write, remove only an empty directory we created.
        with contextlib.suppress(OSError):
            folder.rmdir()
        raise


def execute(args: argparse.Namespace) -> None:
    """Runs the selected models and prints the leaderboard.

    Args:
        args: Parsed forecast-panel arguments.

    Raises:
        ValueError: Invalid forecasting settings or panel.
        OSError: Unreadable data, existing output or failed write.
        ImportError: A selected engine is unavailable.
    """
    if os.path.lexists(args.output):
        raise FileExistsError(f"Output already exists: {args.output}")
    if args.holdout is None and (
        args.preset is not None or args.ensemble_size is not None
    ):
        raise ValueError("--preset and --ensemble-size require --holdout")
    if args.preset and args.panel_models:
        raise ValueError("Choose a preset or explicit models, not both")
    models = _models(args)
    _execute(args, models)


def _models(args: argparse.Namespace) -> dict | None:
    """Resolves a custom lineup or leaves selection to a preset."""
    names = args.panel_models
    if args.holdout is not None and not names:
        return None
    if len(set(names)) != len(names):
        raise ValueError("Each --model name must be unique.")
    for name in names:
        if name not in forecast.model_names():
            choices = ", ".join(forecast.model_names())
            raise ValueError(
                f"Unknown Falak model {name!r}. Choose from {choices}."
            )
    models = (
        {name: forecast.model(name) for name in names}
        if names
        else forecast.defaults(season=args.season)
    )
    if (
        args.direction
        or args.direction_penalty is not None
        or args.metric == "balanced"
    ) and not names:
        models["classifier"] = forecast.direction_model(
            lags=tuple(sorted({1, 2, args.season})), windows=(args.season,)
        )
    return models


def _execute(args: argparse.Namespace, models: dict | None) -> None:
    """Exports model comparisons or a chronological selection experiment."""
    options = {
        "horizon": args.horizon,
        "windows": args.windows,
        "step": args.horizon if args.step is None else args.step,
        "freq": args.freq,
        "known": tuple(args.known),
        "max_history": args.max_history,
        "level": args.level,
        "calibration_window": None,
    }
    if args.direction:
        options["direction"] = True
    if args.metric != "mae":
        options["metric"] = args.metric
    if args.direction_penalty is not None:
        options["direction_penalty"] = args.direction_penalty
    settings = {"input": str(args.csv), "season": args.season}
    validation = None
    if args.holdout is None:
        options.update(ensemble=True, select=True)
        result = forecast.run(args.csv, models, **options)
        settings["models"] = list(models)
    else:
        options.update(
            holdout=args.holdout,
            ensemble_size=(
                32 if args.ensemble_size is None else args.ensemble_size
            ),
        )
        if models is None:
            options["preset"] = args.preset or "fast"
        selected = forecast.auto_forecast(
            args.csv, models, season=args.season, **options
        )
        validation = selected.validation
        settings.update(
            models=(
                list(models)
                if models
                else [name for name in validation["model"] if name != "blend"]
            ),
            weights=selected.weights,
            cutoff=selected.cutoff.isoformat(),
        )
        result = forecast.Run(
            selected.backtest, selected.holdout, selected.future
        )
        print("Weights", json.dumps(selected.weights))
    _save(
        args.output,
        result,
        {**settings, **options},
        include_report=args.report,
        validation=validation,
    )
    print(result.leaderboard.to_string(index=False))
