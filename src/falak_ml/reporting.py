# SPDX-License-Identifier: SUL-1.0
"""Walk-forward feature ablations and self-contained validation reports."""

import dataclasses
import html
import itertools

from sklearn import base

from falak_ml import comparison
from falak_ml import dataset
from falak_ml import training


@dataclasses.dataclass(frozen=True)
class Report:
    """Results for a fixed estimator and a fixed set of test windows.

    Attributes:
        evaluation: Evaluation with all supplied columns.
        importance: Feature and change in held-out loss when omitted.
        interval: Optional paired comparison against fold constants.
        task: Binary classification or regression.
    """

    evaluation: training.Evaluation
    importance: tuple[tuple[str, float], ...]
    interval: comparison.PairedComparison | None
    task: str

    def html(self) -> str:
        """Returns an offline report without raw predictions or input values."""
        result = self.evaluation
        folds = []
        for number, group in itertools.groupby(
            result.predictions, key=lambda row: row.fold
        ):
            rows = tuple(group)
            folds.append(
                f"<tr><th>{number}</th><td>{len(rows)}</td>"
                f"<td>{training.score(rows, self.task):.6g}</td>"
                f"<td>{training.score(rows, self.task, reference=True):.6g}"
                "</td></tr>"
            )
        features = "".join(
            f"<tr><th>{html.escape(name)}</th><td>{change:+.6g}</td></tr>"
            for name, change in self.importance
        )
        summary = ""
        if self.interval:
            pair = self.interval
            summary = (
                f"<p>Model minus baseline {pair.difference:+.6g}. "
                f"{pair.confidence:.0%} paired block bootstrap interval "
                f"[{pair.lower:+.6g}, {pair.upper:+.6g}] using "
                f"{pair.resamples} resamples of {pair.block_size} timestamps "
                f"per block (seed {pair.seed}). Check sensitivity to block "
                "length. The interval is conditional on these forecasts.</p>"
            )
        body = "".join(folds)
        dataset_id = html.escape(result.dataset_fingerprint or "Unavailable")
        model_id = html.escape(result.model_fingerprint or "Unavailable")
        return f"""<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy"
content="default-src 'none'; style-src 'unsafe-inline'">
<title>Falak ML · Walk-forward evaluation</title>
<style>
body{{font:17px/1.6 system-ui;color:#142b43;margin:auto;
max-width:48rem;padding:5%}}
h1,h2{{line-height:1.25}}h2{{margin-top:2em}}b{{color:#006854}}
table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}
th,td{{text-align:right;padding:.5em;border-bottom:1px solid #d5e0ef}}
th:first-child{{text-align:left;overflow-wrap:anywhere}}
code{{overflow-wrap:anywhere}}
</style>
<main><b>FALAK ML / WALK-FORWARD</b>
<h1>{html.escape(result.metric)} &nbsp; {result.score:.6g}</h1>
<p>Baseline {result.reference_score:.6g} · {len(result.predictions)} predictions
across {result.folds} folds.
Lower loss is better. Each observation has equal weight.</p>
{summary}
<h2>Loss by test window</h2>
<table><thead><tr><th>Fold</th><th>Rows</th><th>Model</th>
<th>Baseline</th></tr></thead>
<tbody>{body}</tbody></table>
<h2>Feature importance</h2>
<p>Positive changes mean loss rose when the feature was removed and the model
retrained. Removing the only feature uses the training baseline. Correlated
features can mask one another. These changes do not establish causality.</p>
<table><thead><tr><th>Omitted feature</th><th>Loss change</th></tr></thead>
<tbody>{features}</tbody></table>
<h2>Run identity</h2>
<p>Data<br><code>{dataset_id}</code></p>
<p>Estimator<br><code>{model_id}</code></p>
</main></html>"""


def _without(data: dataset.Dataset, column: int) -> dataset.Dataset:
    keep = [i for i in range(len(data.features)) if i != column]
    spec = data.schema
    if spec:
        spec = dataclasses.replace(
            spec, features=tuple(spec.features[i] for i in keep)
        )
    return dataclasses.replace(
        data,
        x=data.x[:, keep],
        features=tuple(data.features[i] for i in keep),
        schema=spec,
        feature_times=tuple(
            tuple(times[i] for i in keep) for times in data.feature_times
        ),
    )


def analyze(
    data: dataset.Dataset,
    *,
    model: base.BaseEstimator | None = None,
    task: str = "binary",
    train_days: int = 28,
    test_days: int = 7,
    embargo_days: int = 0,
    block_size: int | None = None,
) -> Report:
    """Measures feature importance by retraining in each expanding window.

    Args:
        data: Labeled development history, excluding the final holdout.
        model: Cloneable estimator that accepts reduced feature sets.
        task: Either binary or regression.
        train_days: Initial training span.
        test_days: Width and step of subsequent test windows.
        embargo_days: Additional gap before testing.
        block_size: Optional bootstrap block length in distinct test times.

    Returns:
        Scores, feature ablations ranked by loss increase and optional interval.
    """

    def evaluate(sample):
        return training.evaluate(
            sample,
            model=model,
            task=task,
            train_days=train_days,
            test_days=test_days,
            embargo_days=embargo_days,
        )

    result = evaluate(data)
    interval = (
        comparison.paired(result, block_size=block_size)
        if block_size is not None
        else None
    )
    changes = []
    for column, name in enumerate(data.features):
        loss = (
            result.reference_score
            if len(data.features) == 1
            else evaluate(_without(data, column)).score
        )
        changes.append((name, loss - result.score))
    changes.sort(key=lambda item: item[1], reverse=True)
    return Report(result, tuple(changes), interval, task)
