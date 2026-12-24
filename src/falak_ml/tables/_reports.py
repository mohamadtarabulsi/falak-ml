# SPDX-License-Identifier: SUL-1.0
"""Scores held-out rows and explains them without jargon."""

import math

import numpy as np
import pandas as pd
from scipy import stats

from falak_ml.tables import _answers

_NAMES = {
    "log_loss": "log loss",
    "roc_auc": "ROC AUC",
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced accuracy",
    "rmse": "RMSE",
    "mae": "mean absolute error",
}
# Parts of the rows that are left out in turn to see how much a gain varies.
_PARTS = 20
# How often chance may pass for a gain.
_LUCK = 0.05
# Most different numbers, and the lowest one, that may be codes.
_FEW = 30
_LOWEST = 100


def _spent(seconds: dict[str, float] | None, name: str) -> dict[str, float]:
    """Counts the time of a model, or of all models for their mix."""
    if seconds is None:
        return {}
    return {"seconds": seconds.get(name, sum(seconds.values()))}


def board(
    answers: _answers.Answers,
    actual: np.ndarray,
    predictions: dict[str, np.ndarray],
    seconds: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Orders models by the chosen score, best first."""
    rows = [
        {
            "model": name,
            **answers.scores(actual, values),
            **_spent(seconds, name),
            "loss": answers.loss(actual, values),
        }
        for name, values in predictions.items()
    ]
    table = pd.DataFrame(rows).sort_values("loss", kind="stable")
    return table.drop(columns="loss").reset_index(drop=True)


def gain(
    answers: _answers.Answers,
    actual: np.ndarray,
    predicted: np.ndarray,
    usual: np.ndarray,
) -> float:
    """Measures how much better than a guess a model is.

    The standard error comes from leaving out a twentieth of the rows at a time
    (the jackknife).

    Args:
        answers: The task and its score.
        actual: Encoded answers of rows that no model has seen.
        predicted: Predictions of the model for them.
        usual: Predictions that ignore the inputs.

    Returns:
        The gain in standard errors.
    """

    def saved(rows: np.ndarray) -> float:
        better = answers.loss(actual[rows], predicted[rows])
        return answers.loss(actual[rows], usual[rows]) - better

    order = np.random.default_rng(0).permutation(len(actual))
    if answers.classes:
        # Each part should hold its share of a rare class.
        order = order[np.argsort(actual[order], kind="stable")]
    parts = np.empty(len(actual), dtype=int)
    parts[order] = np.arange(len(actual)) % _PARTS
    count = len(np.unique(parts))
    error = math.sqrt(
        (count - 1) * np.var([saved(parts != part) for part in range(count)])
    )
    found = saved(parts >= 0)
    return found / error if error else math.copysign(math.inf, found or -1)


def clear(errors: float, tried: int = 1) -> bool:
    """Tells whether a gain is larger than chance makes it.

    Chance passes in one of twenty cases. Of 86 tables of pure noise with 600
    rows, the best of all models did in one. The best of many columns is lucky
    more often, so each has to pass a test that is stricter by their number
    (the Bonferroni correction).

    Args:
        errors: The gain in standard errors.
        tried: Columns among which this one was picked.
    """
    return bool(errors > stats.norm.isf(_LUCK / tried))


def _written(score: float) -> str:
    """Writes 62430.2 as 62,430 and 0.53249 as 0.5325."""
    return f"{score:,.0f}" if abs(score) >= 1000 else f"{score:.4g}"


def named(metric: str, score: float) -> str:
    """Writes a score with its name, such as log loss 0.53."""
    return f"{_NAMES[metric]} {_written(score)}"


def losses(answers: _answers.Answers, *found: float) -> tuple[str, ...]:
    """Writes losses as scores, the first one with its name."""
    name = _NAMES.get(answers.metric, answers.metric)
    first, *others = (_written(1 - x if answers.flip else x) for x in found)
    return f"{name} {first}", *others


def change(answers: _answers.Answers, without: float, error: float) -> str:
    """Compares the losses of quick models without and with a column."""
    before, after = losses(answers, without, error)
    return f"{before} without it, {after} with it"


def held(answers, actual, predicted, results) -> pd.DataFrame:
    """Lists held-out predictions in the order of the training rows."""
    table = pd.DataFrame({"row": results.rows, "fold": results.folds})
    if answers.classes:
        labels = pd.Index(answers.labels)
        table["actual"] = labels[actual]
        table["prediction"] = labels[answers.name(predicted)]
        for label, chance in zip(answers.labels, predicted.T):
            table[f"chance of {label}"] = chance
    else:
        table["actual"], table["prediction"] = actual, predicted[:, 0]
    return table.sort_values("row", ignore_index=True)


def margin(table: pd.DataFrame, level: float) -> float:
    """Returns the error that the requested share of rows stays within."""
    if not 0 < level < 1:
        raise ValueError("Expected level strictly between zero and one")
    errors = np.sort((table["actual"] - table["prediction"]).abs())
    rank = math.ceil(level * (len(errors) + 1))
    if rank > len(errors):
        raise ValueError(f"Too few rows for a {level:.0%} range")
    return float(errors[rank - 1])


def _codes(actual: pd.Series) -> bool:
    """Tells whether numbers may be codes, such as 110, 120 and 410."""
    distinct = actual.nunique()
    return (
        distinct <= min(_FEW, len(actual) / 10)
        and bool(actual.mod(1).eq(0).all())
        and actual.min() >= _LOWEST
    )


def _task(target: str, answers: _answers.Answers, actual: pd.Series) -> str:
    if not answers.classes:
        task = f"Predicts {target} as a number."
        if _codes(actual):
            task += (
                f" It has only {actual.nunique()} different values. If they "
                "are codes and not amounts, write them as words such as G110 "
                "and start again."
            )
        return task
    count = len(answers.labels)
    names = ", ".join(map(str, answers.labels[:5]))
    more = ", ..." if count > 5 else ""
    return f"Predicts which of {count} classes {target} is: {names}{more}."


def _comparison(
    answers: _answers.Answers, table: pd.DataFrame, sure: bool
) -> list[str]:
    """Compares the chosen model with a guess that ignores the inputs."""
    metric = answers.metric
    name = _NAMES.get(metric, metric)
    scores = table.set_index("model")[metric]
    best = table.loc[table["model"] != "average", "model"].iat[0]
    guess = "always guessing the class shares"
    if not answers.classes:
        guess = "always guessing the average"
    verdict, advice = "beats", []
    if table["model"].iat[0] == "average":
        verdict = "does not beat"
        advice = ["Don't use it. The inputs don't explain the answer."]
    elif not sure:
        verdict = "is about as good as"
        advice = ["Don't use it. So small a gain can be chance."]
    usual, found = (_written(scores[model]) for model in ("average", best))
    return [
        f"The best choice, {best}, {verdict} {guess}: {name} {found} against "
        f"{usual}.",
        *advice,
    ]


def explain(
    target, answers, columns, table, sure, failures, tested, doubts=()
) -> str:
    """Describes the task, the result and every automatic change."""
    lines = [
        _task(target, answers, tested["actual"]),
        *([answers.note] if answers.note else []),
        *_comparison(answers, table, sure),
        f"Scores come from {len(tested):,} rows no model was trained on.",
    ]
    if doubts:
        lines += ["", "Check this before you use it:"]
        lines += [f"- {doubt}" for doubt in doubts]
    noted = [item for item in columns if item.note]
    if noted:
        lines += ["", "What was noticed about the columns:"]
        for item in noted:
            lines.append(f"- {item.name} ({item.role}): {item.note}")
    if failures:
        lines += ["", "Models left out:"]
        lines += [f"- {name}: {why}" for name, why in failures.items()]
    return "\n".join(lines)
