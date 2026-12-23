# Compare table predictions with AutoGluon

[`TablePredictor`](tables.md) and AutoGluon Tabular 1.6.4 trained on the same
rows of 24 public tables. Each run had two minutes and the same two processor
cores, without a graphics card. Each table was split once, so small differences
can be chance. These are the runs we made while improving `TablePredictor`. The
finished code has not been run again on all 24 tables.

| Preset | Score | Elo (95% range) | Lowest error | Training, usual and longest | Rows predicted a second | Failed runs |
| --- | --- | --- | --- | --- | --- | --- |
| Falak ML `best` | 1.00 | 1,445 (1,359 to 1,635) | 21 | 107 s, 123 s | 320 | 0 |
| Falak ML `balanced` | 0.93 | 954 (862 to 1,051) | 2 | 74 s, 118 s | 1,200 | 0 |
| AutoGluon `medium` | 0.87 | 912 (827 to 985) | 0 | 92 s, 129 s | 5,600 | 1 |
| AutoGluon `best` | 0.86 | 891 (815 to 949) | 0 | 131 s, 139 s | 940 | 1 |
| AutoGluon `high` | 0.86 | 797 (670 to 891) | 1 | 136 s, 146 s | 4,800 | 1 |

A score of 1 is the lowest error on a table and 0 is guessing the class shares
or the mean. The Elo rating averages 1,000 over the rows, and 400 points mean
ten tables won for each one lost.

Most of the lead comes from two pretrained models in `best`,
[Kumo Tabular](https://arxiv.org/abs/2611.23001) and
[TabICL v2](https://arxiv.org/abs/2602.11139). AutoGluon's `extreme` preset also
uses pretrained models but needs a graphics card, so it isn't listed. Without
one it failed on six of the nine small tables we tried. On the other three its
errors were higher than those of `best` in Falak ML, and on two of them lower
than those of AutoGluon's other presets. With a graphics card, more cores or
more time the order may change.

## Every table

Errors are log loss for classes and root mean squared error for numbers. Lower
is better. A negative difference means that `best` beats every AutoGluon preset
in the row.

| Table | Training rows | Falak ML `best` | AutoGluon `medium` | AutoGluon `best` | AutoGluon `high` | Difference to the lowest of them |
| --- | --- | --- | --- | --- | --- | --- |
| leaves | 1,526 | 0.002983 | 0.04105 | 0.02901 | 0.02618 | -88.6% |
| eye_movements | 6,087 | 0.3211 | 0.5969 | 0.5987 | 0.6033 | -46.2% |
| board_games | 8,426 | 0.5324 | failed | failed | failed | all failed |
| ames | 2,344 | 17,548 | 21,628 | 21,227 | 21,816 | -17.3% |
| computing | 3,465 | 0.2932 | 0.3691 | 0.347 | 0.3499 | -15.5% |
| attrition | 1,176 | 0.3125 | 0.3684 | 0.3612 | 0.3697 | -13.5% |
| cpu_act | 6,554 | 1.911 | 2.2 | 2.233 | 2.163 | -11.7% |
| car_prices | 644 | 1,920 | 2,132 | 2,164 | 2,108 | -8.9% |
| bikes | 13,904 | 38.37 | 41.26 | 41.02 | 41.17 | -6.4% |
| elevators | 13,280 | 0.00175 | 0.00187 | 0.00195 | 0.001956 | -6.4% |
| cells | 1,616 | 0.3128 | 0.3543 | 0.3334 | 0.3293 | -5.0% |
| house_sales | 17,291 | 0.1549 | 0.1616 | 0.1623 | 0.1633 | -4.1% |
| jannis | 40,000 | 0.427 | 0.4467 | 0.4451 | 0.4452 | -4.1% |
| abalone | 3,342 | 1.986 | 2.068 | 2.119 | 2.129 | -4.0% |
| loans | 8,000 | 3.473 | 3.613 | 3.639 | 3.642 | -3.9% |
| road_safety | 40,000 | 0.4074 | 0.4154 | 0.4428 | 0.4436 | -1.9% |
| churn | 5,635 | 0.4108 | 0.4166 | 0.4153 | 0.4183 | -1.1% |
| remote_work | 4,476 | 0.2918 | 0.2946 | 0.2954 | 0.2962 | -1.0% |
| yprop | 7,108 | 0.02655 | 0.02678 | 0.02693 | 0.02691 | -0.9% |
| bird_strikes | 14,007 | 0.6225 | 0.6269 | 0.6781 | 0.6827 | -0.7% |
| salaries | 7,383 | 6,550 | 6,583 | 6,912 | 6,913 | -0.5% |
| adult | 26,049 | 0.2706 | 0.2713 | 0.2715 | 0.2725 | -0.2% |
| credit | 3,564 | 0.4311 | 0.4317 | 0.4341 | 0.4354 | -0.2% |
| ikea | 2,956 | 340.5 | 353.4 | 341.7 | 337.5 | +0.9% |

On board_games, the table with long texts, AutoGluon's `best` ended with an
error. We stopped `medium` after 17 minutes, as it had not finished.

## Where Falak ML is worse

- **ikea.** AutoGluon's `high` has a 0.9% lower error.
- **Close tables.** On churn, remote_work, yprop, bird_strikes, salaries, adult
  and credit the lead is about 1% or less. Another split could turn it.
- **Without pretrained models.** `balanced` beats every AutoGluon preset on only
  8 of the 24 tables. Its error is 29% higher on leaves, 18% on ikea and 9% on
  computing.
- **Speed of predictions.** The pretrained models in `best` need 500 to 2,900
  microseconds per row. That is why `best` predicts far fewer rows a second than
  AutoGluon. `balanced` leaves them out and has become faster since the table
  above. On the 23 tables that AutoGluon's `medium` finishes, it now predicts
  5,150 rows a second instead of 1,370. `medium` predicts 7,250 in the same test.
  Most of the gap is one table: with the 32 classes of leaves, `balanced` needs
  4.2 seconds for 381 rows. Without it, `balanced` predicts 8,170 rows a second
  and `medium` 7,320, but `medium` is still faster on 18 of the 23 tables. The
  errors of `balanced` stayed the same or fell a little: by 0.2% on average over
  the 12 tables that were not used to choose the changes.

## How the comparison works

- **Tables.** Between 800 and 50,000 rows of numbers, categories and text from
  [Rdatasets](https://github.com/vincentarelbundock/Rdatasets),
  [TidyTuesday](https://github.com/rfordatascience/tidytuesday),
  [skrub](https://github.com/skrub-data/skrub-data-files),
  [scikit-learn](https://huggingface.co/scikit-learn) and the
  [Inria benchmark](https://huggingface.co/datasets/inria-soda/tabular-benchmark).
  The script downloads them. Nothing is bundled.
- **Splits.** A random fifth of the rows, at most 10,000, is held out. At most
  40,000 rows are for training.
- **Scoring.** The script scores both tools with the same formula. A failed run
  gets the error of a guess.
- **Ranges.** The Elo range covers 95% of 1,000 draws of 24 tables with
  replacement.
- **Two halves.** We chose changes to Falak ML on 12 tables and kept those that
  also helped on the other 12. Both halves shaped the result, so expect smaller
  gains on new tables.

## Run it again

Each tool needs its own environment, as they accept different versions of
scikit-learn. Run these commands from the repository root.

```sh
python -m venv falak
falak/bin/pip install -e ".[table-models]" xgboost-cpu
python -m venv autogluon
autogluon/bin/pip install "autogluon.tabular[all]==1.6.4"

RUNS=~/tables-benchmark
SCRIPT=benchmarks/tables_vs_autogluon.py
falak/bin/python $SCRIPT run $RUNS --tool falak --presets balanced best
autogluon/bin/python $SCRIPT run $RUNS --tool autogluon --presets medium best
falak/bin/python benchmarks/tables_report.py $RUNS/results.jsonl \
  --methods "falak best" "autogluon medium" "autogluon best" "autogluon high"
```

AutoGluon's `best` run also gives `high`, which only trains the chosen models
once more. Each table is split three times, with new rows each time.
`--repeats 0` makes one split, as here. Use `--tables ames churn` for some of
the tables, `--seconds 600` for more time and `--cores 0 1 2 3` for more cores.
Finished runs are skipped, so you can stop and continue. Close other programs,
as a busy computer changes the results.
