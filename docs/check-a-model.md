# Check a finished model

`check_model` tests a model that is already trained and says pass, fail or not
checked for each check, with the next step. It never trains or changes the
model. Use it before you rely on a model, whoever built it.

```python
import numpy as np
import pandas as pd
from sklearn import linear_model

from falak_ml import checks

random = np.random.default_rng(0)


def houses(count):
    frame = pd.DataFrame(
        {
            "size": random.normal(100, 20, count).round(1),
            "age": random.integers(0, 80, count).astype(float),
        }
    )
    noise = random.normal(0, 20, count)
    frame["price"] = 3 * frame["size"] - 1.5 * frame["age"] + noise
    return frame


train, test = houses(500), houses(500)
inputs = ["size", "age"]
model = linear_model.LinearRegression().fit(train[inputs], train["price"])

check = checks.check_model(
    model,
    test,
    target="price",
    training=train,
    checks=["baseline", "leaks", "seen", "repeat", "missing"],
)
print(check.report())
```

```text
Model check (regression): 4 passed, 1 failed

FAIL         Copes with missing values: It stops with an error for missing values in 'size' and 'age': Input X contains NaN. LinearRegression does not accept missing values encoded as NaN natively. For supervised learning, you might want to consider...
             Next: Fill or map such values in a step before the model, learned from the training data.
PASS         Beats a trivial guess: Its average error is 74% lower than always answering the median, over 500 rows.
PASS         No input gives the answer away: None of 2 inputs does on its own.
PASS         Tested on rows it was not trained on: No sign of tested rows in the training data.
PASS         Gives the same answer twice: Asked twice, it gives the same answers.
```

Pass rows that the model has not been trained on. Without `checks`, every check
that fits the task runs. `check.failures` names the failed checks,
`check.table` holds every line, and `check.save("folder")` writes both.

## What you can pass as a model

- A fitted model with `predict` or `predict_proba`, such as a scikit-learn
  pipeline.
- A function that takes a table and returns one answer per row.
- A model saved by Falak ML, joblib or pickle, or an ONNX forecaster from
  `forecast.export_onnx`.
- Predictions, with one row for each row of the data. Checks that have to ask
  the model again are then not checked.
- For forecasts, a fitted `forecast.Predictor`, or a function that takes the
  history and returns forecasts. It is replayed from past dates, and `horizon`
  and `windows` set how far and how often.
- A fitted [`survival.SurvivalPredictor`](survival.md). Leave out `target`, as
  it knows its own columns.
- A fitted [`recommend.Recommender` or `Pipeline`](recommend.md). The data are
  the events that came after the training.
- A fitted [`effects.UpliftPredictor`](whom-to-treat.md#check-it-on-the-next-campaign),
  or any function that returns the expected change per row. The data are newer
  rows that were treated or not.
- A fitted [`groups.GroupFinder`](groups.md#check-the-groups-later). The data
  are items that came later, or newer data of the same ones.

```sh
falak-ml check-model model.joblib new-rows.csv --target price --trusted
```

Opening a joblib or pickle file runs code from it. `--trusted`, or
`trusted=True`, says that you trust its author.

## Pick checks

`checks.checks()` lists them all. `checks.checks("forecast")` lists those for a
task, such as `"survival"` for predicting when something happens,
`"recommend"` for recommendations, `"effects"` for whom to treat or `"groups"`.

| Name | What must hold | Tasks |
| --- | --- | --- |
| `answers` | Every row gets a usable answer | all |
| `baseline` | Better than a trivial guess | all |
| `leaks` | No input gives the answer away | all |
| `seen` | Tested rows are not in the `training` data | tables |
| `groups` | Holds in every group, or for every item | all |
| `latest` | Not worse on the latest dates | all |
| `probabilities` | Chances mean what they say | classes |
| `ranges` | Ranges hold as often as they claim | numbers, forecasts |
| `bias` | Neither too high nor too low | forecasts |
| `future` | Later rows don't change earlier answers | all |
| `order` | Row, column or item order doesn't matter | all |
| `alone` | A row alone gets the same answer | tables |
| `noise` | Tiny changes stay tiny | all |
| `units` | Another unit gives the same forecast | forecasts |
| `irrelevant` | Columns that you name don't matter | tables |
| `repeat` | The same question gets the same answer | all |
| `missing` | Copes with missing values | all |
| `categories` | Copes with new categories | tables |
| `speed` | Answers within `slowest` seconds | all |

Some checks need to know more. Name the date column with `time`, the customer
with `key`, columns whose groups must all do well with `group`, and columns
that must not matter with `irrelevant`. Pass the rows used for training as
`training`.

## Add your own check

A check is a function that gets a case with `model`, `data`, `target`,
`training` and `options`, and returns `checks.passed(text)`,
`checks.failed(text, next_step)` or `checks.unknown(text, next_step)`. The task
can be a new word. `survival`, `recommend`, `groups` and `effects` are taken by
the models of Falak ML.

```python
import pandas as pd

from falak_ml import checks


def few_blanks(case):
    share = case.data.isna().mean().mean()
    text = f"{share:.0%} of the values are blank."
    if share > 0.1:
        return checks.failed(text, "Fill them.")
    return checks.passed(text)


checks.register("blanks", "Few blank values", few_blanks, tasks=["surveys"])
data = pd.DataFrame({"age": [31, 58, None], "happy": [1, 0, 1]})
print(checks.check_model(None, data, task="surveys"))
```

```text
Model check (surveys): 1 failed

FAIL         Few blank values: 17% of the values are blank.
             Next: Fill them.
```

A model can name its task itself with an attribute `check_task`.

## What to watch out for

- **The rows decide.** If the tested rows were used for training, the scores
  are too good. Pass `training` so that `seen` can look for that.
- **Not checked is not a pass.** Read the next step to see what is missing. A
  difference that could be luck can end up there too.
- **A pass covers these rows only.** Repeat the check on new rows, or
  [watch for drift](monitoring.md).
