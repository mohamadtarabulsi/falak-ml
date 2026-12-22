# SPDX-License-Identifier: SUL-1.0
"""Scores held-out rows and explains them without jargon."""

import math

import numpy as np
import pandas as pd

from falak_ml.tables import _answers

_NAMES = {
    "log_loss": "log loss",
    "roc_auc": "ROC AUC",
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced accuracy",
    "rmse": "RMSE",
    "mae": "mean absolute error",
}


def board(
    answers: _answers.Answers,
    actual: np.ndarray,
    predictions: dict[str, np.ndarray],
    seconds: dict[str, float],
) -> pd.DataFrame:
    """Orders models by the chosen score, best first."""
    rows = [
        {
            "model": name,
            **answers.scores(actual, values),
            "seconds": seconds.get(name, sum(seconds.values())),
            "loss": answers.loss(actual, values),
        }
        for name, values in predictions.items()
    ]
    table = pd.DataFrame(rows).sort_values("loss", kind="stable")
    return table.drop(columns="loss").reset_index(drop=True)


def change(answers: _answers.Answers, without: float, error: float) -> str:
    """Compares the losses of quick models without and with a column."""
    flip = _answers.METRICS[answers.task][answers.metric].flip
    before, after = (1 - x if flip else x for x in (without, error))
    name = _NAMES[answers.metric]
    return f"{name} {before:.4g} without it, {after:.4g} with it"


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


def _task(target: str, answers: _answers.Answers) -> str:
    if not answers.classes:
        return f"Predicts {target} as a number."
    count = len(answers.labels)
    names = ", ".join(map(str, answers.labels[:5]))
    more = ", ..." if count > 5 else ""
    return f"Predicts which of {count} classes {target} is: {names}{more}."


def _comparison(answers: _answers.Answers, table: pd.DataFrame) -> list[str]:
    """Compares the chosen model with a guess that ignores the inputs."""
    metric, name = answers.metric, _NAMES[answers.metric]
    scores = table.set_index("model")[metric]
    best = table.loc[table["model"] != "average", "model"].iat[0]
    guess = "always guessing the class shares"
    if not answers.classes:
        guess = "always guessing the average"
    better = table["model"].iat[0] != "average"
    usual = scores["average"]
    verdict = "beats" if better else "does not beat"
    lines = [
        f"The best choice, {best}, {verdict} {guess}: {name} "
        f"{scores[best]:.4g} against {usual:.4g}."
    ]
    if not better:
        lines.append("Don't use it. The inputs don't explain the answer.")
    return lines


def explain(target, answers, columns, table, failures, count) -> str:
    """Describes the task, the result and every automatic change."""
    lines = [_task(target, answers), *_comparison(answers, table)]
    lines.append(f"Scores come from {count:,} rows no model was trained on.")
    noted = [item for item in columns if item.note]
    if noted:
        lines += ["", "What was noticed about the columns:"]
        for item in noted:
            lines.append(f"- {item.name} ({item.role}): {item.note}")
    if failures:
        lines += ["", "Models left out:"]
        lines += [f"- {name}: {why}" for name, why in failures.items()]
    return "\n".join(lines)
