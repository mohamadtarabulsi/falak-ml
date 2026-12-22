# SPDX-License-Identifier: SUL-1.0
"""Lists public tables, downloads them and draws the same rows every time.

Nothing is bundled. None of the tables is part of the TabArena benchmark.
"""

import pathlib
import typing
import urllib.request
import zipfile

import numpy as np
import pandas as pd

_HUB = "https://huggingface.co/datasets/"
_SODA = _HUB + "inria-soda/tabular-benchmark/resolve/main/"
_R = (
    "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/"
)
_TIDY = (
    "https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/data/"
)
_SKRUB = (
    "https://raw.githubusercontent.com/skrub-data/skrub-data-files/main/"
    "employee_salaries.zip"
)
_MOST_TRAIN, _MOST_TEST = 40_000, 10_000
_FEWEST_PER_CLASS = 50


class Source(typing.NamedTuple):
    """Where a table comes from and which column to predict."""

    url: str
    target: str
    kind: str
    half: str
    drop: tuple[str, ...] = ()


# Fixes are chosen on the "tune" half and must hold up on the "confirm" half.
SOURCES = {
    "cpu_act": Source(_SODA + "reg_num/cpu_act.csv", "usr", "number", "tune"),
    "house_sales": Source(
        _SODA + "reg_cat/house_sales.csv", "price", "number", "tune"
    ),
    "salaries": Source(_SKRUB, "current_annual_salary", "number", "tune"),
    "ikea": Source(
        _TIDY + "2020/2020-11-03/ikea.csv",
        "price",
        "number",
        "tune",
        ("Unnamed: 0", "item_id", "old_price", "link"),
    ),
    "abalone": Source(
        _SODA + "reg_cat/abalone.csv",
        "Classnumberofrings",
        "number",
        "tune",
    ),
    "car_prices": Source(
        _R + "modeldata/car_prices.csv", "Price", "number", "tune"
    ),
    "churn": Source(_R + "modeldata/wa_churn.csv", "churn", "classes", "tune"),
    "credit": Source(
        _R + "modeldata/credit_data.csv", "Status", "classes", "tune"
    ),
    "computing": Source(
        _R + "modeldata/hpc_data.csv", "class", "classes", "tune"
    ),
    "jannis": Source(_SODA + "clf_num/jannis.csv", "class", "classes", "tune"),
    "bird_strikes": Source(
        _R + "openintro/birds.csv", "phase_of_flt", "classes", "tune"
    ),
    "cells": Source(
        _R + "modeldata/cells.csv", "class", "classes", "tune", ("case",)
    ),
    "elevators": Source(
        _SODA + "reg_num/elevators.csv", "Goal", "number", "confirm"
    ),
    "bikes": Source(
        _SODA + "reg_cat/Bike_Sharing_Demand.csv", "count", "number", "confirm"
    ),
    "ames": Source(
        _R + "modeldata/ames.csv", "Sale_Price", "number", "confirm"
    ),
    "board_games": Source(
        _TIDY + "2019/2019-03-12/board_games.csv",
        "average_rating",
        "number",
        "confirm",
        ("game_id", "image", "thumbnail"),
    ),
    "yprop": Source(
        _SODA + "reg_num/yprop_4_1.csv", "oz252", "number", "confirm"
    ),
    "loans": Source(
        _R + "openintro/loans_full_schema.csv",
        "interest_rate",
        "number",
        "confirm",
        # These columns are set from the interest rate or after the loan.
        (
            "grade",
            "sub_grade",
            "installment",
            "loan_status",
            "balance",
            "paid_total",
            "paid_principal",
            "paid_interest",
            "paid_late_fees",
        ),
    ),
    "adult": Source(
        _HUB + "scikit-learn/adult-census-income/resolve/main/adult.csv",
        "income",
        "classes",
        "confirm",
    ),
    "attrition": Source(
        _R + "modeldata/attrition.csv", "Attrition", "classes", "confirm"
    ),
    "remote_work": Source(
        _R + "modeldata/stackoverflow.csv", "Remote", "classes", "confirm"
    ),
    "road_safety": Source(
        _SODA + "clf_cat/road-safety.csv", "SexofDriver", "classes", "confirm"
    ),
    "eye_movements": Source(
        _SODA + "clf_cat/eye_movements.csv", "label", "classes", "confirm"
    ),
    "leaves": Source(
        _R + "modeldata/leaf_id_flavia.csv", "species", "classes", "confirm"
    ),
}


def _download(url: str, path: pathlib.Path) -> None:
    """Keeps the original file, so that later runs need no network."""
    if not path.exists():
        with urllib.request.urlopen(url, timeout=120) as reply:
            path.write_bytes(reply.read())


def _read(path: pathlib.Path) -> pd.DataFrame:
    """Reads a CSV file or the only one inside a ZIP file."""
    if path.suffix != ".zip":
        return pd.read_csv(path, low_memory=False)
    with zipfile.ZipFile(path) as archive:
        names = [n for n in archive.namelist() if n.endswith(".csv")]
        with archive.open(names[0]) as file:
            return pd.read_csv(file, low_memory=False)


def _clean(frame: pd.DataFrame, source: Source) -> pd.DataFrame:
    """Drops row numbers, columns named in the source and useless answers."""
    apart = [name for name in ("rownames", *source.drop) if name in frame]
    frame = frame.drop(columns=apart).dropna(subset=[source.target])
    if source.kind == "classes":
        counts = frame[source.target].map(frame[source.target].value_counts())
        frame = frame[counts >= _FEWEST_PER_CLASS]
    most = _MOST_TRAIN + _MOST_TEST
    if len(frame) > most:
        frame = frame.sample(most, random_state=0)
    return frame.reset_index(drop=True)


def prepare(folder: pathlib.Path, name: str) -> pathlib.Path:
    """Downloads and cleans one table, and returns the stored file."""
    ready = folder / "tables" / f"{name}.parquet"
    if not ready.exists():
        source = SOURCES[name]
        original = folder / "downloads" / f"{name}{source.url[-4:]}"
        for path in (ready, original):
            path.parent.mkdir(parents=True, exist_ok=True)
        _download(source.url, original)
        _clean(_read(original), source).to_parquet(ready)
    return ready


def split(
    folder: pathlib.Path, name: str, repeat: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns the training and test rows of one repeat."""
    frame = pd.read_parquet(prepare(folder, name))
    order = np.random.default_rng(repeat).permutation(len(frame))
    count = min(len(frame) // 5, _MOST_TEST)
    test, train = order[:count], order[count:][:_MOST_TRAIN]
    return (
        frame.iloc[train].reset_index(drop=True),
        frame.iloc[test].reset_index(drop=True),
    )
