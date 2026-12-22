# SPDX-License-Identifier: SUL-1.0
"""Demonstrates four controls on a reproducible synthetic market."""

import argparse
import datetime
import functools
import json
import pathlib
import random
import statistics
import tempfile

from falak_ml import canary
from falak_ml import lockbox
from falak_ml import modelcard
from falak_ml.cv import lookahead
from falak_ml.cv import walkforward
from falak_ml.lockbox import local

_DAY = datetime.timedelta(days=1)
_HORIZON = 4
Steps = dict[str, dict[str, str]]
Folds = tuple[walkforward.FoldSplit, ...]


def _detected(steps: Steps, name: str, detail: str) -> None:
    print(f"{name} caught {detail}")
    steps[name] = {"status": "caught", "detail": detail}


def _prices(length: int, seed: int) -> list[float]:
    generator = random.Random(seed)
    prices = [100.0]
    for _ in range(length - 1):
        prices.append(prices[-1] + generator.gauss(0, 1))
    return prices


def _audit(
    days: list[datetime.datetime], prices: list[float], steps: Steps
) -> Folds:
    decisions, ends = days[:-_HORIZON], days[_HORIZON:]
    # Today's decision precedes the closing price needed for this return.
    feature = prices[1] / prices[0] - 1
    try:
        lookahead.check_availability(
            decisions, available_at=days[1 : len(decisions) + 1]
        )
    except lookahead.LookaheadError:
        _detected(
            steps, "Availability guard", f"tomorrow's return ({feature:.4g})"
        )
    else:
        raise AssertionError("Future return accepted")
    splitter = walkforward.CombinatorialPurgedSplitter(
        n_groups=4, n_test_groups=1, embargo=2 * _DAY
    )
    folds = tuple(splitter.split(decisions, label_ends=ends))
    fold = folds[1]
    if not fold.purged_indices or not fold.embargoed_indices:
        raise AssertionError("Expected overlapping and embargoed labels")
    _detected(
        steps,
        "Purge and embargo",
        f"{len(fold.purged_indices)} overlapping labels and "
        f"{len(fold.embargoed_indices)} rows inside the embargo in fold 2",
    )
    return folds


def _leaky_fit(labels: tuple[int, ...], *, folds: Folds) -> list[float]:
    # Rebuild the feature from each shuffle. Joining labels before the
    # split lets the predictor recover even a randomly assigned target.
    future = [2 * value - 1 for value in labels]
    predictions = [float("nan")] * len(labels)
    for fold in folds:
        slope = sum(
            future[row] * (labels[row] - 0.5) for row in fold.train_indices
        ) / len(fold.train_indices)
        for row in fold.test_indices:
            predictions[row] = 0.5 + slope * future[row]
    return predictions


def _shuffle(labels: tuple[int, ...], folds: Folds, steps: Steps) -> bool:
    """Returns whether the shuffled-label canary detected a target join."""
    clean = canary.run(
        labels, fit=lambda values: [0.5] * len(values), permutations=3, seed=8
    )
    print(f"Constant predictor passed {len(clean)} shuffles.")
    try:
        canary.run(
            labels,
            fit=functools.partial(_leaky_fit, folds=folds),
            permutations=3,
            seed=8,
        )
    except canary.LeakageCanaryError as error:
        _detected(steps, "Shuffled-label canary", f"a target join. {error}")
        return True
    return False


def _holdout(start: datetime.date, end: datetime.date) -> int:
    return len(_prices((end - start).days + 1, seed=2))


def _open_once(
    spec: lockbox.LockboxSpec, run: pathlib.Path, steps: Steps
) -> None:
    # A fresh client must still see the first client's committed claim.
    store = run / "claims.sqlite"
    rows = lockbox.evaluate_once(
        spec, claim=local.LocalClaims(store), evaluate=_holdout
    )
    try:
        lockbox.evaluate_once(
            spec, claim=local.LocalClaims(store), evaluate=_holdout
        )
    except lockbox.LockboxAlreadyOpened:
        _detected(steps, "Lockbox", f"reuse of {rows} reserved dates")
    else:
        raise AssertionError("Second look succeeded")


def _write_diagnostics(
    run: pathlib.Path,
    labels: tuple[int, ...],
    folds: Folds,
    *,
    leak_detected: bool,
) -> None:
    # Score the original labels. The shuffle is only a negative control.
    predictions = _leaky_fit(labels, folds=folds)
    losses = [
        (probability - label) ** 2
        for probability, label in zip(predictions, labels, strict=True)
    ]
    calibration = []
    held_out = []
    for fold in folds:
        rows = fold.test_indices
        held_out.extend(rows)
        calibration.append(
            {
                "fold": fold.fold_id + 1,
                "n_test": len(rows),
                "mean_probability": statistics.fmean(
                    predictions[i] for i in rows
                ),
                "event_rate": statistics.fmean(labels[i] for i in rows),
                "brier": statistics.fmean(losses[i] for i in rows),
            }
        )
    complete = sorted(held_out) == list(range(len(labels)))
    # Weight each prediction equally. The last fold can contain extra rows.
    report = {
        "run_id": "synthetic-market",
        "oos_brier_aggregated": statistics.fmean(losses),
        "oos_hit_rate_aggregated": statistics.fmean(
            (probability >= 0.5) == label
            for probability, label in zip(predictions, labels, strict=True)
        ),
        "oos_base_rate_aggregated": statistics.fmean(labels),
        "walkforward_calibration_report": {
            "n_folds": len(folds),
            "meets_done": complete,
            "folds": calibration,
        },
        # One candidate was evaluated. No portfolio returns or model search
        # were recorded, so neither DSR nor PBO can be estimated.
        "validation": {
            "n_trials": 1,
            "n_scored_folds": len(calibration),
            "selection_eligible": complete and not leak_detected,
            "selection_reason": (
                "The predictor recovered shuffled labels from a target join."
                if leak_detected
                else "Selection requires complete folds and a clean canary."
            ),
        },
    }
    (run / "walk_forward_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _write(
    run: pathlib.Path,
    steps: Steps,
    spec: lockbox.LockboxSpec,
    research: list[datetime.datetime],
) -> None:
    manifest = {
        "run_id": "synthetic-market",
        "model": "Linear predictor with a deliberately leaked feature",
        "intended_use": "Demonstrate validation controls.",
        "data_source": "Seeded random walk on a daily synthetic calendar.",
        "assumptions": (
            "Every calendar day is a session. The event is a price increase "
            "over the next four days."
        ),
        "training_period": "Eligible dates outside each purged test window.",
        "validation_period": (
            f"{research[0].date()} to {research[-_HORIZON - 1].date()}"
        ),
        "methodology": (
            "Four purged folds with four-day labels and a two-day embargo. "
            "Training can use dates on both sides of the test window."
        ),
        "limitations": (
            "The feature contains the target. Perfect held-out scores show "
            "leakage and cannot establish predictive skill."
        ),
        "remediation": "Remove the target join and repeat the checks.",
        "decision": "Reject the leaking predictor.",
        "overall_ok": False,
        "steps": steps,
        "lockbox": {
            "applied": True,
            "research_end": spec.research_end.isoformat(),
            "data_end": spec.data_end.isoformat(),
            "look_count": 1,
        },
    }
    (run / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    card = run / "card.md"
    modelcard.write_report(run, card)
    print(f"Model card written to {card}")


def main() -> None:
    """Runs a new synthetic experiment and writes its records and model card.

    Raises:
        AssertionError: A planted leak escaped detection.
        OSError: Cannot create the run directory or write its files.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=pathlib.Path, help="New run directory")
    run = parser.parse_args().output
    if run is None:
        run = pathlib.Path(tempfile.mkdtemp(prefix="leak-demo-"))
    else:
        run.mkdir(parents=True, exist_ok=False)
    start = datetime.datetime(2020, 1, 1, tzinfo=datetime.UTC)
    timeline = [start + index * _DAY for index in range(240)]
    dates = [point.date() for point in timeline]
    spec = lockbox.resolve_research_window(
        window_start=dates[0],
        window_end=dates[-1],
        config=lockbox.LockboxConfig(months=1, embargo_sessions=2),
        sessions=dates,
    )
    research = [
        point for point in timeline if point.date() <= spec.research_end
    ]
    lockbox.enforce_research_end(research[-1].date(), spec)
    prices = _prices(len(research), seed=1)
    steps: Steps = {}
    folds = _audit(research, prices, steps)
    labels = tuple(
        int(prices[row + _HORIZON] > prices[row])
        for row in range(len(prices) - _HORIZON)
    )
    leak_detected = _shuffle(labels, folds, steps)
    _write_diagnostics(run, labels, folds, leak_detected=leak_detected)
    if not leak_detected:
        raise AssertionError("Target leaked through the feature builder")
    _open_once(spec, run, steps)
    _write(run, steps, spec, research)


if __name__ == "__main__":
    main()
