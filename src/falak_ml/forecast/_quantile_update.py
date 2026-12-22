# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Copyright 2018-2019 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# Adapted from AutoGluon 1.6.4, timeseries/trainer/trainer.py (update).
# Modified to reuse issued quantiles and verify training and release boundaries.
"""Roll quantile selection forward without re-running unchanged windows."""

# Access frozen selection state without exposing mutable internals.
# pylint: disable=protected-access

import pandas as pd

from falak_ml.forecast import _quantile_candidates as candidates
from falak_ml.forecast import _quantile_series
from falak_ml.forecast import panel
from falak_ml.forecast.data import read_data

_KEYS = ["unique_id", "ds"]


def _training(previous, observed):
    """Check saved origins against a shared, publication-aware calendar."""
    if set(observed["unique_id"]) != set(previous._live["unique_id"]):
        raise ValueError("Changed series identifiers. Use refresh instead")
    keys = ["unique_id", "origin"]
    origins = pd.concat(
        [
            rows.drop_duplicates(keys)
            for rows in (previous._history, previous._live)
        ],
        ignore_index=True,
    )
    # An unpublished label in any series truncates all training windows.
    released = observed.groupby("ds")["available_at"].max().cummax()
    stops = released.searchsorted(origins["origin"], side="left")
    if (stops == 0).any() or not origins["train_end"].eq(
        released.index.take(stops - 1)
    ).all():
        raise ValueError("Changed training cutoff. Use refresh instead")
    lookup = observed[["unique_id", "ds", "y"]].copy()
    counts = observed.groupby("unique_id", sort=False).cumcount() + 1
    lookup["count"] = counts.clip(upper=previous._options["max_history"])
    joined = origins.merge(
        lookup.rename(columns={"ds": "train_end"}),
        how="left",
        on=["unique_id", "train_end"],
        validate="many_to_one",
    )
    if not (
        joined["reference"].eq(joined["y"])
        & joined["n_train"].eq(joined["count"])
    ).all():
        raise ValueError("Changed training span or reference. Use refresh")


def _validation(previous, labels):
    """Restore pending labels without altering previously scored outcomes."""
    history = previous._history.merge(
        labels,
        on=_KEYS,
        how="left",
        validate="many_to_one",
        suffixes=("_prior", ""),
    )
    released = history["available_at_prior"] < previous._cutoff
    if (
        history["available_at_prior"].ne(history["available_at"]).any()
        or (released & history["actual_prior"].ne(history["actual"])).any()
    ):
        raise ValueError("Changed validation evidence. Use refresh instead")
    return history.loc[
        history["origin"] > history["origin"].min(), previous._history.columns
    ]


def advance(previous, data, finish):
    """Slide one validation window, then rescore models and refit the blend."""
    if previous._rules is not None:
        raise ValueError(
            "advance needs a Predictor without max_gap, min_history and "
            "keep_ended. Use refresh instead"
        )
    source = read_data(data)
    options = previous._options
    policy = previous._policy
    horizon = options["horizon"][-1]
    step = policy["step"] or horizon
    current = panel.prepare(
        source, freq=options["freq"], allow_unequal_starts=True
    )
    if len(current.dates) < step or current.dates[-step] != previous._cutoff:
        raise ValueError(
            f"Expected exactly {step} new periods. Use refresh otherwise"
        )
    observed = current.frame
    _training(previous, observed)
    labels = observed[[*_KEYS, "y", "available_at"]].rename(
        columns={"y": "actual"}
    )
    retained = _validation(previous, labels)
    schema = previous._schema.copy()
    failures = None if previous._failures is None else previous._failures.copy()
    # The previous forecast is exactly the next validation origin only for
    # non-overlapping, consecutive windows. Otherwise evaluate one new origin.
    fresh, live, kept = candidates.run(
        _quantile_series.read(source),
        previous._models,
        previous._levels,
        options,
        schema,
        dict(policy, windows=1),
        failures=failures,
        predict=step == horizon,
    )
    if fresh is None:
        fresh = previous._live.merge(labels, on=_KEYS, validate="many_to_one")
    rows = pd.concat([retained, fresh], ignore_index=True)
    history = pd.concat(
        [rows.loc[rows["model"] == name] for name in kept], ignore_index=True
    )
    return finish(
        history,
        live,
        kept,
        previous._levels,
        options,
        schema,
        policy,
        legacy=previous._legacy,
        failures=failures,
        objective=previous._objective,
    )


def refresh(previous, data, compete):
    """Rerun all folds, keeping the original failure policy."""
    updated = compete(
        data,
        previous._models,
        objective=previous._objective,
        rules=previous._rules,
        quantiles=previous._levels,
        on_error="raise" if previous._failures is None else "skip",
        **previous._options,
        **previous._policy,
    )
    if updated._cutoff < previous._cutoff:
        raise ValueError("Cannot refresh before the selection cutoff")
    if previous._failures:
        updated._failures.update(previous._failures)
    return updated
