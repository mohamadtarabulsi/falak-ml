# Find out what an action changed

"Did the discount raise sales, or would those customers have bought more
anyway?" Use `EffectEstimator` when something was done to some rows of a table,
such as customers or orders.

- To learn whom to treat next, see [choose whom to treat](whom-to-treat.md).
- If a whole store, region or website changed on one day, see
  [measure a change in one place](test-by-region.md).
- For ad budgets, see [marketing spend](marketing-spend.md).

This example makes 1,000 customers. Frequent visitors spend more and are also
more likely to get the discount. The discount itself adds 5 to sales.

```python
import numpy as np
import pandas as pd

from falak_ml import effects

rng = np.random.default_rng(0)
visits = rng.poisson(6, 1_000)
customers = pd.DataFrame({
    "visits": visits,
    "age": rng.integers(18, 80, 1_000),
    "city": rng.choice(["Austin", "Boston", "Denver"], 1_000),
})
gets_it = rng.uniform(size=1_000) < 1 / (1 + np.exp(4 - visits / 1.5))
customers["discount"] = np.where(gets_it, "yes", "no")
customers["sales"] = 10 * visits + 5 * gets_it + rng.normal(0, 10, 1_000)

estimator = effects.EffectEstimator("discount", "sales").fit(customers)
print(estimator.report())
```

```text
discount=yes raised sales by 4.71 (90% range 3.3 to 6.12). That is 7.93% of what it would have been without it.
The plain difference between the groups is 32.7. 28 of it is there because the groups differed to begin with.

How: Each row was compared with what similar rows of the other group would lead you to expect.
14 of 1,000 rows have no counterpart in the other group and were left out. The answer says nothing about them.
Test with 3 fake treatments that did nothing: the method finds 0.0146 on average, the plain difference 27.3. Passed.

Watch out:
- This is right only if every important reason for the treatment that also changes sales is a column of the table. The data can't prove that.
- Columns that the treatment itself changed hide part of its effect. Leave them out by giving them the role "ignored".
- A hidden cause would have to explain 15.1% of what the columns leave open in both to bring the effect to zero, or 10.9% to make it unclear.
- One as strong as visits would move the effect by up to 17.6.
```

A plain comparison of the two groups is far off. Comparing similar customers
gets close to 5.

```python
print(estimator.leaderboard().round(1).to_string(index=False))
print(estimator.hidden_causes().round(2).to_string(index=False))
```

```text
        model  effect  low  high  used
   difference    32.7 30.3  35.1 False
     adjusted     5.0  4.0   6.1 False
    weighting     5.6  0.6  10.5 False
doubly_robust     4.7  3.3   6.1  True
    double_ml     5.1  3.8   6.4 False
 input  treatment_share  outcome_share  shift
visits             0.32           0.80  17.65
   age             0.01           0.01   0.23
  city             0.00           0.00   0.01
```

## What it needs from you

- **Every important reason must be a column.** The method compares customers
  that look alike in your table. If managers gave the discount to people they
  expected to spend more, and that hunch isn't in the table, the answer is
  wrong and no check can prove it. The report says how strong such a hidden
  reason would have to be.
- **Only use columns known before the treatment.** Visits after the discount
  are part of its effect. Leave them out with `roles={"visits_after":
  "ignored"}`.
- **Both groups need similar rows.** If every frequent visitor got the
  discount, nobody is left to compare with. `estimator.overlap()` counts both
  groups by their chance of treatment, and rows without a counterpart are left
  out.

If chance alone decided who was treated, as in an A/B test, pass `random=True`.
The other columns then only make the range narrower. If you know the chance,
pass `share=0.5` or the name of a column that holds it.

## Other questions

- An amount instead of yes and no, such as a discount in percent, gives the
  change per unit. It assumes that each unit has about the same effect.
- `on="treated"` measures the effect on those who were treated. It needs fewer
  counterparts and suits questions such as "was this campaign worth it?"
- `estimator.by(customers, "city")` gives the effect in each city.
- `group="customer"` keeps the orders of one customer together, so that ranges
  aren't too narrow.

## How far to trust the range

We tested it on made-up tables where the true effect is known. A 90% range
should hold the truth in 90% of them.

| 500 rows each | Plain difference | `EffectEstimator` |
| --- | --- | --- |
| Straight patterns | 0% | 88% |
| Curved patterns with sudden jumps | 0% | 85% |
| Amounts instead of yes and no | 0% | 89% |
| One in seven treated, yes or no outcome | 11% | 85% |

With curved patterns or rare treatments the range is a little too narrow, also
with 2,000 rows (83%). Treat a range that barely misses zero as unclear.

In a classic study of
[job training](https://doi.org/10.1080/01621459.1999.10473858), chance decided
who was trained, and earnings rose by $1,794. If the trained people are
compared with a survey of the public instead, the plain difference says they
lost $8,498. `EffectEstimator` finds a gain of $1,447 from the same comparison
(90% range $366 to $2,528).

## Models to pick from

`effects.models()` lists them. Pass names with `models=["double_ml"]`.

| Name | What it does |
| --- | --- |
| `difference` | Compares the groups as they are |
| `adjusted` | Accounts for the other columns with straight lines. Default for random treatments |
| `weighting` | Counts rows more if their treatment was unlikely |
| `doubly_robust` | Corrects predicted outcomes by weighted errors (AIPW). Default for yes and no |
| `double_ml` | Relates what the other columns leave open in outcome and treatment. Expects one effect for all rows. Default for amounts |

Your own method is a function that gets the inputs, the treatment as 0 and 1 and
the outcome, and returns the effect and its standard error:
`models={"mine": function}`. `learners={"mine": (regressor, classifier)}`
replaces the scikit-learn models that find similar rows.

## From the command line

```sh
falak-ml effect customers.csv --treatment discount --outcome sales
```

This prints the report and saves the tables in a new folder. Add `--random` for
an A/B test and `--who` to rank the rows too.
