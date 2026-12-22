# Choose whom to treat

A coupon may win some customers, change nothing for others and cost money for
all of them. `UpliftPredictor` learns from a past campaign how much each kind of
customer reacts and ranks whom to treat next.

It needs a table in which some rows were treated and others weren't. An A/B test
is best. Without one, every important reason for the treatment must be a column,
as explained in [what an action changed](effects.md#what-it-needs-from-you).

In this example, a coupon helps customers in their first year and changes
nothing for the others. Chance decided who got it, and each coupon costs 2.

```python
import numpy as np
import pandas as pd

from falak_ml import effects

rng = np.random.default_rng(1)
people = pd.DataFrame({
    "months": rng.integers(0, 48, 3_000),
    "age": rng.integers(18, 80, 3_000),
    "coupon": rng.choice(["yes", "no"], 3_000),
})
helps = 8 * (people["months"] < 12) * (people["coupon"] == "yes")
people["sales"] = 20 + helps + rng.normal(0, 8, 3_000)

who = effects.UpliftPredictor("coupon", "sales", random=True, cost=2)
who.fit(people)
print(who.report())
print(who.rank(people.drop(columns="sales")).head(3).round(1).to_string())
```

```text
On average, coupon=yes raises sales by 1.81 (90% range 1.32 to 2.3).
The effect differs between rows, and s_learner predicts for whom. On unseen rows, treating the best 30% improves sales by 1.85 per row of the table. A random 30% improves it by 0.544 and everyone by 1.81.
Treating the 25% who should improve by more than 2 is worth 1.37 per row after a cost of 2 each (90% range 1.12 to 1.61), against -0.188 for everyone.
Scores come from 3,000 rows no model was trained on.

Watch out:
- This assumes that chance alone decided who was treated.
- The prediction for a single row is rough. Use it to choose groups, and leave a random part untreated to check the choice later.
      months  age coupon  expected_change  treat
63         5   51     no              9.5   True
287        6   51    yes              9.5   True
2386       4   51     no              9.5   True
```

`who.policies()` compares treating nobody, everyone, random rows and the chosen
rows. `who.curve()` shows what treating the best tenth, fifth and so on brings.
All of it is measured on rows that the models hadn't seen.

## Check it on the next campaign

[`checks.check_model`](check-a-model.md) tests the finished model on newer rows
that were treated or not. It doesn't train it again.

```python
from falak_ml import checks

campaign = people.sample(1_500, random_state=0)
campaign["sales"] = 20 + rng.normal(0, 8, 1_500)  # The coupon stopped working.
print(checks.check_model(who, campaign, checks=["chance", "ranking", "picks"]))
```

```text
Model check (effects): 1 passed, 2 failed

FAIL         Ranks first those who improve most: Treatment improved the 24% it expects most from by -1.73 on average, and the others by 0.182. A random order is as good.
             Next: Treat everyone or nobody, and train it again on recent rows.
FAIL         Beats treating everyone or nobody: Treating the 24% that it picks is worth -0.912 per row, against -2.28 for everyone and 0 for nobody.
             Next: Do whichever is worth most, and check the cost.
PASS         Treated rows have fair counterparts: 49% of the rows were treated, and no input predicts which.
```

A model from another library works too, as a function that returns the expected
change per row. Say what was done, and which column it may have changed:

```python
check = checks.check_model(
    lambda rows: 8 * (rows["months"] < 12),
    people,
    task="effects",
    options={
        "treatment": "coupon", "outcome": "sales", "random": True, "cost": 2
    },
    checks=["ranking", "picks", "sizes"],
)
print(check)
```

```text
Model check (effects): 3 passed

PASS         Ranks first those who improve most: Treatment improved the 25% it expects most from by 7.58 on average, and the others by -0.0773.
PASS         Beats treating everyone or nobody: Treating the 25% that it picks is worth 1.38 per row, against -0.188 for everyone and 0 for nobody.
PASS         Expected changes have the right size: Among 5 groups of rows with similar expected changes, the measured one is 0.431 off on average, no more than by luck.
```

## Models to pick from

Pass names with `models=["t_learner", "r_linear"]`. By default all of them are
scored on unseen rows and the best is used.

| Name | What it does |
| --- | --- |
| `same_for_all` | Expects the average effect everywhere |
| `s_learner`, `t_learner`, `x_learner` | One model for everyone, one per group, or each group judged by the model of the other |
| `r_learner`, `r_linear`, `r_curved`, `effect_forest` | Relate leftover outcome to leftover treatment with boosted trees, lines, curves or a random forest |
| `dr_learner` | Learns doubly robust effects per row |

The two or three best can also be averaged as `blend`.

Your own model needs `fit(inputs, treated, outcome)` and `predict(inputs)`:

```python
class NewCustomers:
    """Expects one effect for new customers and none for the others."""

    def fit(self, inputs, treated, outcome):
        new = inputs["months"] < 12
        with_it = outcome[new & (treated == 1)].mean()
        self.effect = with_it - outcome[new & (treated == 0)].mean()
        return self

    def predict(self, inputs):
        return np.where(inputs["months"] < 12, self.effect, 0)


who.fit(people, {"mine": NewCustomers()})
print(who.leaderboard().round(2).to_string(index=False))
```

```text
       model  gain  ranking  low  high  seconds  used
        mine 10.95     0.71  0.6  0.82      0.0  True
same_for_all  0.00     0.00  0.0  0.00      0.0 False
```

A forest from [EconML](https://github.com/py-why/EconML) fits in the same way:
call its `fit(outcome, treated, X=inputs)` and `effect(inputs)` inside the two
methods.

## What to watch out for

- **Effects per row are faint.** Small tables rarely show who reacts more than
  others. The report then says that the ranking could be luck.
- **Predictions for one row are rough.** Use them to choose groups.
- **Keep testing.** Leave a random part of the chosen customers untreated next
  time, and compare.
- `goal="lower"` is for outcomes you want to reduce, such as leaving.

We tested 280 made-up tables of 1,500 rows. The 90% range for the value of the
chosen rows held the truth in 89% of them. When all rows reacted alike, the
report still claimed a useful ranking in 7%. If chance didn't decide who was
treated, trust `extra` in `who.curve()` less than its range suggests. It held the
truth in 84% of cases.
