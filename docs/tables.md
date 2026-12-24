# Predict a column of an ordinary table

Use `TablePredictor` when each row is its own case, such as a customer, a house
or a loan. Rows need no dates. To predict future values of a series, use
[`Predictor`](predictor.md).

```sh
python -m pip install "falak-ml[tables]"
```

This example makes 400 customers whose chance of leaving rises with support
calls and falls with time as a customer. `region` has no effect.

```python
import numpy as np
import pandas as pd

from falak_ml import tables

rng = np.random.default_rng(0)
customers = pd.DataFrame({
    "calls": rng.poisson(2, 400),
    "months": rng.integers(1, 48, 400),
    "region": rng.choice(["north", "south", "west"], 400),
})
chance = 1 / (1 + np.exp(-(customers["calls"] - customers["months"] / 12)))
customers["left"] = np.where(rng.uniform(size=400) < chance, "yes", "no")

predictor = tables.TablePredictor("left").fit(customers, preset="fast")
print(predictor.report())
```

```text
Predicts which of 2 classes left is: no, yes.
The best choice, linear, beats always guessing the class shares: log loss 0.498 against 0.6903.
Scores come from 400 rows no model was trained on.
```

Pass a file name instead of a table to read CSV, Excel, Parquet or JSON.

```python
new = pd.DataFrame({"calls": [6, 0], "months": [3, 40], "region": "north"})
print(predictor.predict(new).tolist())
print(predictor.predict_chances(new).round(2).to_string(index=False))
print(predictor.importance(customers).round(3).to_string(index=False))
```

```text
['yes', 'no']
  no  yes
0.01 0.99
0.95 0.05
 input  importance  lowest  highest
 calls       0.217   0.189    0.249
months       0.196   0.162    0.217
region       0.010   0.010    0.011
```

Shuffling `calls` raises the log loss most, so it matters most. `region` has no
real effect, yet it scores a little above zero by chance. Treat values that
small as noise.

## What happens during training

1. Each column is read as a number, category, date, text,
   [photo or document](photos-and-documents.md). Columns that are constant,
   count the rows or differ in every row are left out. Amounts such as `$1,250`,
   `1.250,50 €`, `1 250 kg`, `72 °C` or `45 min` become numbers, and dates may
   start with the month or the day. `predictor.columns()` lists each choice. New
   rows may write them in another way, such as `37,6` after 37.6 or `24.03.2025`
   after real dates. A warning names text that can mean two things, such as
   `10/12/2025` or `1.019`.
   Answers written as `yes`, `Yes` and `Y` count as one, and the report says so.
2. A [`LeakageWarning`](input-leaks.md) names any input that nearly gives the
   answer on its own. The report also questions [inputs that may be filled in too
   late](#inputs-that-are-known-too-late).
3. Every model trains on four fifths of the rows and predicts the rest, five
   times. Gaps, categories and words are learned from the training part alone.
   In columns with more than 250 different names, such as job titles, names are
   also compared by their spelling. Rows with the same or nearly the same text
   stay on one side of each split. Texts that don't improve predictions are left
   out.
4. Models are mixed by their predictions for rows they haven't seen. The mix is
   kept only if it beats the best single model on rows that didn't choose its
   weights. A slow model that lowers the error by less than 0.1% is left out of
   it. `predictor.leaderboard()` shows every score and weight.
5. One model of each chosen kind learns from every row and predicts new ones.
   That is about as good as averaging the models of all five tests, and several
   times faster. The average stays where a time limit allowed fewer than 100
   trees, and beside pretrained models, which take nearly all of the time.

If nothing beats always guessing the average, the report says not to use the
model. It says the same if the gain is so small that it can be chance: smaller
than 1.65 times its standard error over the rows. If you tried several columns
as the answer and picked the best, say so with `beats_guess(tried=8)`. The best
of many looks good by luck more often, so it needs a larger gain.

## Inputs that are known too late

A collection fee is charged after a loan has gone wrong. A model that sees it
looks excellent in every test and is useless for a new loan. The report asks
about such inputs and gives the score without them:

```text
Check this before you use it:
- collection_fee is filled in for 90% of the rows where defaulted is yes and
  for hardly any other row. Leave it out if you don't know it yet when you
  predict defaulted (log loss 0.4587 without it, 0.1383 with it, with quick
  models).
```

It asks about an input that is only filled in for one answer, one that sounds
like the end of the matter and says a lot about the answer, one that does nearly
all of the work, and a text that removes more than nine tenths of the error,
such as a note that says "Asked to end the contract". Leave them out with
`--ignore collection_fee`, or with `roles={"collection_fee": "ignored"}` in
Python. `falak-ml loans.csv` asks you before it trains.

A total that is the sum of other columns needs no model, and neither does an
amount that is a price times a number of pieces. The report then says, for
example, "cost is materials + labor + shipping in nearly every row". Work such a
column out, or leave out the parts that you don't know yet. This needs version
0.11 or later.

## Equal rows and rows about the same customer

A file that was exported or joined twice holds every row more than once. A model
that has seen a copy of a test row looks better than it is. If more than a
fiftieth of the rows equal another one, answer included, copies stay on one side
of each test and the report says how many there are. A column that differs in
every row, such as an order number, doesn't count. Few different values repeat
in any table, so rows that are equal by chance aren't taken for copies.

Rows about one customer look alike too, even if none is a copy. A model then
recognizes the customer and repeats the answer it knows. The report asks about it
if quick models lose more than half of what they learned for new customers:

```text
- Several rows share each customer_id, and models recognize them. Quick models
  reach log loss 0.001565 for a customer_id in this table but 0.6581 for a new
  one. Name customer_id as the group to test on new ones.
```

Do that with `--group customer_id`, or with
`TablePredictor("churned", group="customer_id")` in Python, unless you only want
answers for customers who are in the table. Without a column that names the
customer, nothing is found.

## Inputs that stopped helping

With `time`, an input is left out if it clearly helped in earlier rows, does
nothing for the latest sixth, and the latest rows are predicted better without
it. A branch code that once stood for risky customers is an example. In 400
made-up tables without such a change, no input was left out. Where one of the
inputs had lost its link in the last third of the rows, 90% were found.

The report also says so if the latest rows were harder to predict than all of
them together.

## Choose how long to train

| Preset | Models |
| --- | --- |
| `fast` | Linear, boosted trees and random forest from scikit-learn |
| `balanced` | Adds extra trees and, where installed, LightGBM, CatBoost and XGBoost, which replace the boosted trees |
| `best` | Adds pretrained table models |

`balanced` is the default. Pass your own scikit-learn models by name with
`fit(data, {"mine": estimator})`.

`time_limit=120` ends training after about two minutes. Each model may use half
of the time that is left, including its last training on every row. Boosted
trees stop in time and take larger steps if there is time for only a few. Other
models that would take too long are left out, and `report()` says which. Without
a limit, every model trains on every fold. That can take `best` hours on a large
table without a GPU, so set one. If the leaderboard gets clearly better with
twice the time, the limit was too short: on a made-up table of 20,000 rows and
four classes, 25 seconds gave a 17% higher log loss than 60.

`best` needs the `table-models` extra, which installs PyTorch and downloads
weights from Hugging Face on first use. These models read training rows as
examples instead of adjusting weights, and they gave the largest gains in a
[comparison on 24 public tables](tables-benchmark.md).

| Model | License | Without a GPU | With a GPU |
| --- | --- | --- | --- |
| [Kumo Tabular](https://huggingface.co/nvidia/Kumo-Tabular) | OpenMDW 1.1 | Smallest version, 10,000 rows | Largest version, 50,000 rows |
| [TabICL v2](https://huggingface.co/jingang/TabICL) | BSD 3-clause | 10,000 rows | 50,000 rows |
| [TabSil 1.5](https://huggingface.co/aiden-jeon/tabsil-1-5) | Apache 2.0 | Not used | 50,000 rows |

All three allow commercial use. With a time limit they read as many rows as fit,
and every model is then scored on a sample of about 3,000 rows. They keep the
rows they read, so a saved predictor holds training data. Pass
`{"kumo": tables.KumoTabular(True, "large", device="cuda")}` to choose for
yourself, with `False` for numbers.

## Change what is tested

- `TablePredictor("price", metric="mae")` ranks models by average error in the
  units of the target. Numbers use `rmse` or `mae`. Classes use `log_loss`,
  `accuracy`, `balanced_accuracy` or, for two classes, `roc_auc`. Or pass your
  own function of the answers and the predictions that is lower when they are
  better, such as `metric=lambda y, p: abs(y - p).max()`. For classes it gets the
  chances, one column per class.
- `sample_weight="trust"` names a column that says how much each row counts in
  training, such as 0.5 for rows you trust half as much. Scores count every row
  once.
- `group="customer"` keeps all rows of a customer on one side of each split.
  Without it, a model can recognize the customer and look better than it is.
- `time="signed_on"` tests each model on later rows than it was trained on, then
  trains the chosen ones on every row. The tests start once every class has
  occurred. `importance` then judges the inputs on the latest rows.
- `roles={"store_id": "category"}` overrides how a column is read.

Two calls score rows that were not in the training table. `evaluate(later)` gives
every score of the mix, and `leaderboard(later)` compares the models. Train with
`fit(data, keep="all")` to have all models in it, not only those in the mix, and
to predict with one of them: `predict(new, model="forest")`.

For numbers, `predict_range(new, level=0.8)` adds a lower and an upper bound. Its
width comes from errors on unseen rows and is the same for every row.

Rows without an answer, with an empty cell in the column to predict, are left
out of the training, and a warning says how many. A number such as -999 or
999999 counts as an empty cell too, if several rows hold it and it is far from
all other answers. The report names it.

The command `falak-ml table train.csv --target price --new new.csv` trains
on a file and writes the report, every score and the predictions to a new
folder. Without `--new`, it predicts the rows of `train.csv` whose `price` is
empty. `--quality`, `--group` and `--time` work as above.

`save(path)` keeps the fitted predictor. The file holds Python objects, so
`TablePredictor.load(path, trusted=True)` should only open files you trust.
