# SPDX-License-Identifier: SUL-1.0
"""Builds the command-line parser for validation workflows."""

import argparse
import pathlib


def build_parser(description: str | None) -> argparse.ArgumentParser:
    """Returns the argument parser with all supported subcommands."""
    parser = argparse.ArgumentParser(
        description=description, allow_abbrev=False
    )
    commands = parser.add_subparsers(required=True, dest="command")
    train = commands.add_parser(
        "train", help="Evaluate on expanding windows", allow_abbrev=False
    )
    train.add_argument("csv", type=pathlib.Path, help="Labeled CSV")
    train.add_argument(
        "--features",
        nargs="+",
        help="Numeric columns (default: schema order or signal activity)",
    )
    train.add_argument(
        "--report",
        type=pathlib.Path,
        help="New standalone HTML report with feature ablations",
    )
    train.add_argument(
        "--block-size",
        type=int,
        help="Bootstrap block length in timestamps for --report",
    )
    train.add_argument("--target", default="target", help="Outcome column")
    train.add_argument(
        "--task", choices=("binary", "regression"), default="binary"
    )
    train.add_argument(
        "--model", choices=("linear", "forest", "mlp"), default="linear"
    )
    train.add_argument(
        "--train-days", type=int, default=28, help="Initial width (28)"
    )
    train.add_argument(
        "--test-days", type=int, default=7, help="Width and step (7)"
    )
    train.add_argument("--embargo-days", type=int, default=0, help="Gap (0)")
    train.add_argument(
        "--predictions", type=pathlib.Path, help="New evaluation CSV"
    )
    train.add_argument(
        "--save-model",
        type=pathlib.Path,
        help="Refit on all rows and save a new joblib file",
    )
    train.add_argument(
        "--schema", type=pathlib.Path, help="Feature schema JSON"
    )
    train.add_argument(
        "--record", type=pathlib.Path, help="New run record JSON"
    )
    predict = commands.add_parser(
        "predict", help="Predict on later observations", allow_abbrev=False
    )
    _model_args(predict)
    predict.add_argument(
        "--output", type=pathlib.Path, help="New CSV (default: stdout)"
    )
    monitor = commands.add_parser(
        "monitor", help="Check later observations for drift", allow_abbrev=False
    )
    _model_args(monitor)
    monitor.add_argument(
        "--labeled", action="store_true", help="Score resolved outcomes"
    )
    monitor.add_argument(
        "--as-of", help="ISO timestamp for the monitoring cutoff"
    )
    monitor.add_argument("--max-drift", type=float, default=0.2)
    monitor.add_argument("--max-loss", type=float)
    monitor.add_argument("--max-loss-increase", type=float)
    monitor.add_argument(
        "--max-target-drift", type=float, help="Maximum outcome CDF gap"
    )
    monitor.add_argument(
        "--max-loss-drift", type=float, help="Maximum per-row loss CDF gap"
    )
    monitor.add_argument(
        "--max-abs-bias", type=float, help="Maximum absolute mean signed error"
    )
    monitor.add_argument("--min-samples", type=int, default=30)
    scan = commands.add_parser(
        "scan", help="Screen labeled history for leakage", allow_abbrev=False
    )
    scan.add_argument("csv", type=pathlib.Path, help="Labeled development CSV")
    scan.add_argument(
        "--features",
        nargs="+",
        help="Numeric columns (default: schema order or signal activity)",
    )
    scan.add_argument("--target", default="target", help="Outcome column")
    scan.add_argument("--schema", type=pathlib.Path, help="Feature schema JSON")
    verify = commands.add_parser(
        "verify", help="Reproduce a recorded evaluation", allow_abbrev=False
    )
    verify.add_argument("record", type=pathlib.Path)
    verify.add_argument("csv", type=pathlib.Path)
    verify.add_argument(
        "--schema", type=pathlib.Path, help="Original schema JSON"
    )
    compare = commands.add_parser(
        "compare", help="Compare two run records", allow_abbrev=False
    )
    compare.add_argument("first", type=pathlib.Path)
    compare.add_argument("second", type=pathlib.Path)
    forecast = commands.add_parser(
        "forecast",
        help="Backtest daily forecasts and rank models",
        allow_abbrev=False,
    )
    forecast.add_argument(
        "csv",
        type=pathlib.Path,
        help="Daily ds,y CSV with optional unique_id and available_at",
    )
    forecast.add_argument(
        "--lags",
        type=int,
        nargs="+",
        default=[1, 7],
        help="Lookbacks at each forecast origin (1 7)",
    )
    forecast.add_argument(
        "--horizon",
        type=int,
        default=1,
        help="Days to target, counting the decision day (1)",
    )
    forecast.add_argument(
        "--baseline",
        help="Baseline column, e.g. lag_7 (default: training median)",
    )
    forecast.add_argument(
        "--models",
        choices=("linear", "forest", "mlp"),
        nargs="+",
        default=["linear", "forest"],
    )
    forecast.add_argument(
        "--train-days", type=int, default=28, help="Initial width (28)"
    )
    forecast.add_argument(
        "--test-days",
        type=int,
        default=7,
        help="Refit stride and test width (7)",
    )
    forecast.add_argument("--embargo-days", type=int, default=0)
    forecast.add_argument(
        "--block-size",
        type=int,
        default=7,
        help="Distinct decision dates per bootstrap block (7)",
    )
    _panel_args(
        commands.add_parser(
            "forecast-panel",
            help="Backtest models and forecast the next periods by series",
            allow_abbrev=False,
        )
    )
    _auto_args(
        commands.add_parser(
            "auto",
            help="Forecast a file with every choice made for you",
            allow_abbrev=False,
        )
    )
    _advanced_args(
        commands.add_parser(
            "advanced",
            help="Forecast a file with your own settings file",
            allow_abbrev=False,
        )
    )
    return parser


def _run_args(parser: argparse.ArgumentParser) -> None:
    """Adds what the automatic and the advanced command share."""
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        help="New folder for the results (default: the file name + -forecast)",
    )
    parser.add_argument(
        "--set",
        dest="change",
        metavar="NAME=VALUE",
        action="append",
        default=[],
        help="Replace one setting, such as level=0.9. Repeat for more.",
    )


def _auto_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "data", help="CSV, Excel, Parquet or JSON file, or its web address"
    )
    parser.add_argument(
        "--horizon",
        required=True,
        help='How far ahead: a number of periods or a time such as "4 weeks"',
    )
    parser.add_argument(
        "--target",
        nargs="+",
        metavar="COLUMN",
        help="Column to forecast (default: found by name)",
    )
    parser.add_argument(
        "--date",
        nargs="+",
        metavar="COLUMN",
        help="Column with the dates, or the year, month and day columns",
    )
    parser.add_argument(
        "--series",
        nargs="*",
        metavar="COLUMN",
        help="Columns that name a series, such as store and product",
    )
    parser.add_argument(
        "--quality",
        choices=("fast", "balanced", "best"),
        default="balanced",
        help="How long to look for good models (balanced)",
    )
    parser.add_argument(
        "--no-pretrained",
        dest="pretrained",
        action="store_const",
        const=False,
        help="Never download a model (default: use one if the chronos extra "
        "is installed)",
    )
    _run_args(parser)


def _advanced_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "data", help="CSV, Excel, Parquet or JSON file, or its web address"
    )
    parser.add_argument(
        "settings",
        type=pathlib.Path,
        help="settings.json written by auto, with your edits",
    )
    _run_args(parser)


def _panel_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "csv",
        type=pathlib.Path,
        metavar="data",
        help="CSV, Parquet or Arrow IPC with ds, y and optional unique_id",
    )
    parser.add_argument(
        "--horizon", type=int, required=True, help="Periods to forecast"
    )
    parser.add_argument(
        "--windows", type=int, required=True, help="Number of backtest cutoffs"
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        required=True,
        help="New directory for forecasts, backtest, leaderboard and manifest",
    )
    parser.add_argument(
        "--step", type=int, help="Periods between cutoffs (default: horizon)"
    )
    parser.add_argument(
        "--freq", default="D", help="Pandas frequency, daily by default (D)"
    )
    parser.add_argument(
        "--season", type=int, default=7, help="Periods in a seasonal cycle (7)"
    )
    parser.add_argument(
        "--max-history", type=int, help="Limit training periods per series"
    )
    parser.add_argument(
        "--level",
        type=float,
        default=0.9,
        help="Prediction interval level (0.9)",
    )
    parser.add_argument(
        "--model",
        dest="panel_models",
        metavar="NAME",
        action="append",
        default=[],
        help="Choose a Falak model instead of the defaults. Repeat to compare.",
    )
    parser.add_argument(
        "--holdout",
        type=int,
        help="Later origins for scoring after --windows selects weights",
    )
    parser.add_argument(
        "--preset",
        choices=("fast", "balanced", "comprehensive"),
        help="Candidate budget with --holdout (fast)",
    )
    parser.add_argument(
        "--ensemble-size",
        type=int,
        help="Selection rounds with --holdout (32). Use 1 for one model",
    )
    parser.add_argument(
        "--metric",
        choices=("mae", "smape", "balanced"),
        default="mae",
        help="Ranking and selection objective (default mae)",
    )
    objective = parser.add_mutually_exclusive_group()
    objective.add_argument(
        "--direction-penalty",
        type=float,
        help="Add this cost in metric units per wrong direction",
    )
    objective.add_argument(
        "--direction",
        action="store_true",
        help=(
            "Rank by missed up, down and flat moves from the last available "
            "value. Adds a classifier to the default models."
        ),
    )
    parser.add_argument(
        "--known",
        action="append",
        default=[],
        metavar="COLUMN",
        help=(
            "Numeric feature known in advance. Include known_at and future "
            "rows through the forecast horizon. Repeat for each feature."
        ),
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Save an offline report.html in the output directory",
    )


def _model_args(predict: argparse.ArgumentParser) -> None:
    predict.add_argument(
        "csv", type=pathlib.Path, help="CSV with matching features"
    )
    predict.add_argument(
        "--trusted-model",
        required=True,
        type=pathlib.Path,
        help="Load only a trusted local joblib file. Loading can execute code.",
    )

    predict.add_argument(
        "--model-sha256",
        metavar="DIGEST",
        help="Check a trusted SHA-256 digest before loading the model.",
    )
