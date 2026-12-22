# Compare Polars training features

Run these commands from the repository root to compare one-step training
rows on a regular panel. The second run adds a two-day publication delay.

```sh
export POLARS_MAX_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked --group benchmarks --extra columnar python benchmarks/polars_reference.py --profile
uv run --locked --group benchmarks --extra columnar python benchmarks/polars_reference.py --delay 2 --profile
```

The default panel contains 250 series with 1,000 daily observations each.
Targets are Gaussian draws with seed 31. Each method builds two lags, year,
month, day and weekday. Before timing, the script requires exact equality of
all shared columns, including IDs, timestamps and targets. It sorts the rows,
converts Falak IDs to integers and changes the reference weekday index to
Monday zero. A mismatch stops the run.

Use `--delay d` for a release delay of zero to five days. The lags are
`1 + d` and `7`, so both inputs are available strictly before each forecast
origin. Falak applies its release checks using `available_at` for positive
delays. MLForecast receives only ID, date and target. For comparison the
script removes its final `d` unpublished labels per series outside the timed
call. Expect 248,250 matching rows with immediate releases and 247,750 with
a two-day delay.

The script times `preprocess_polars(...).to_frame()` and
`MLForecast.preprocess(...)`. It reports median wall time and process CPU
time over 11 runs, alternating order. Setup, input generation, equality
checks and model training are outside the measurement. Use `--series`,
`--dates` and `--repeats` to vary the workload. With `--profile` the script
prints an extra instrumented run for each method. Times for nested calls
overlap. This comparison covers dense, aligned lag features only.
