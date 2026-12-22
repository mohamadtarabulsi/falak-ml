# Daily bike rental forecasts

The [historical check](../benchmarks/historical.py) compares each held-out
forecast from `training.evaluate` with an independent NumPy calculation.
It uses 731 consecutive days of observed rentals from 2011 and 2012.

| Forecast | Mean absolute error in rentals per day |
| --- | ---: |
| Ridge with two lagged counts | 991.786681 |
| Latest strictly available count | 1109.621170 |
| Training median | 2022.218663 |

The latest available count is two days old. The training median uses
only outcomes known strictly before each fold starts. A separate check
rebuilds those medians and compares every constant prediction.

All three scores pool the same 359 days from January 8 through December 31, 2012.
The largest absolute difference between the two ridge implementations in
the reference run was 1.73 × 10⁻¹¹ rentals. The comparison tests this
implementation and timing convention on one historical series. Results
on other series or with a different reporting delay can differ.

## Reproduce the check

Run these commands from the repository root with uv and curl installed.

```sh
uv sync --locked --python 3.11 --extra train
curl -fL \
  'https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip' \
  -o /tmp/bike-validation.zip
uv run --no-sync python benchmarks/historical.py /tmp/bike-validation.zip
```

Before parsing, the script checks that the uncompressed `day.csv` matches
this SHA-256 digest.

```text
a6bcf826782d3c0fbfdcbeead17cd0884185a0dafe8ff10cd48a874ee7ba18be
```

The script reads only `dteday` and `cnt`. It builds a temporary CSV with
[feature metadata](schema.md) and removes it after loading. The repository
includes no raw observations from this dataset.

## What each forecast can use

The check assigns midnight UTC to each date and assumes the day's rental
total becomes available exactly one day later. These are modeling choices.
The archive does not establish the actual publication schedule, time zone
of delivery or revision history.

For a decision on day D, the target is that day's total. The count for
D − 1 resolves exactly at the decision and fails the strict cutoff. The
two inputs are the counts for D − 2 and D − 7, available at midnight on
D − 1 and D − 6 respectively. The persistence forecast copies D − 2.

The first seven days supply history, leaving 724 rows starting on January
8, 2011. The first split considers 365 days and fits on 364 after dropping
the unresolved label at the cutoff. Training expands by 28 days per fold.
Within each fold the model stays fixed while lagged counts update daily.
The 13 test blocks comprise twelve full 28-day blocks and a final 23 days.

## Independent calculation

The reference constructs both lag columns directly from the original
array of counts. For a zero-based test start `s` in `range(365, 724, 28)`,
it fits on rows `[:s-1]` and predicts rows `[s:s+28]`. Each fit uses only
the training means and population standard deviations to scale inputs.
NumPy solves the ridge normal equations with a penalty of one on both
slopes and zero on the intercept.

The script checks the features, target, timestamps and split membership.
It compares each row ID, fold, date and actual count exactly. Predictions,
absolute errors and pooled mean absolute error must match within 10⁻⁸
rentals with zero relative tolerance. It also checks that persistence
errors sum to 398,354 rentals. A mismatch exits with a nonzero status.

## Data credit

Hadi Fanaee-T (2013), [Bike Sharing](https://doi.org/10.24432/C5W894),
UCI Machine Learning Repository, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The benchmark
derives lagged counts and assigns the timestamps described above.
