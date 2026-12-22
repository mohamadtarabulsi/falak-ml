# Historical checks on energy use and air quality

The [series benchmark](../benchmarks/series.py) checks every held-out
prediction from the default ridge regression model against a separate NumPy
calculation. Two recorded series extend the [daily bike rental check](historical.md)
to higher frequencies, missing readings and partial final windows.

## Reproduce the checks

Run from the repository root on Python 3.11. The downloads stay under the
ignored `local/` directory. The script opens each ZIP in place and verifies
the uncompressed CSV against a pinned SHA-256 digest before parsing it.

```sh
uv sync --locked --extra train --python 3.11
. .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p local
curl -fLsS https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip -o local/energy.zip
curl -fLsS https://archive.ics.uci.edu/static/public/381/beijing+pm2+5+data.zip -o local/beijing.zip
python benchmarks/series.py energy local/energy.zip
python benchmarks/series.py beijing local/beijing.zip
```

| Series | Usable rows | Initial days | Test days per fold | Folds | Predictions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Appliance energy | 18,727 | 60 | 14 | 6 | 10,087 |
| Beijing PM2.5 | 38,665 | 365 | 90 | 17 | 31,418 |

## What the scores mean

Each score is mean absolute error over the same held-out rows for that
series. A lower error is better. The training median stays fixed throughout
each test fold. Persistence uses the most recent strictly available reading,
which updates within the fold as new observations arrive.

| Series | Ridge | Training median | Persistence |
| --- | ---: | ---: | ---: |
| Appliance energy (Wh) | 36.916546 | 45.100625 | 37.541390 |
| Beijing PM2.5 (µg/m³) | 20.750996 | 65.709339 | 20.120631 |

Ridge improves on the median in both checks. Persistence has the lowest
error in Beijing. Each row uses its own measurement units, so the magnitudes
across rows are incomparable.

## Timing assumptions and verification

1. Read the timestamp and the measured target only. Treat the source clock
   as a fixed time grid, using UTC as a coordinate without converting civil
   time. The decision for a reading occurs at its recorded timestamp.
2. Assume every reading becomes available one sampling interval later.
   A reading released exactly at the decision is excluded. The latest usable
   measurement is therefore two intervals old, 20 minutes for energy or
   two hours for PM2.5. The sources do not establish these publication delays.
3. Add lags of one day and seven days. Match all three lags by timestamp
   before filtering rows. Drop a decision if its target or any lag is missing.
   Never interpolate through gaps. This evaluates forecasts only at times
   with all required observations.
4. Expand training history at fixed calendar boundaries. Fit the scaler
   and ridge weights on rows whose labels end strictly before each cutoff.
   Hold weights fixed throughout a test window. Earlier measured outcomes
   can enter subsequent lagged inputs once released.
5. Independently locate each boundary by binary search and recompute
   standardized ridge predictions with augmented least squares. Compare
   row and fold membership, observed targets, training medians, every
   prediction and both pooled errors. The absolute tolerance for the
   regression comparison is `1e-8` in the original units.

## Data credits

- L. Candanedo (2017), [Appliances Energy Prediction](https://doi.org/10.24432/C5VC8G),
  UCI Machine Learning Repository. The benchmark uses ten-minute
  `Appliances` readings from `energydata_complete.csv`.
- S. Chen (2015), [Beijing PM2.5](https://doi.org/10.24432/C5JS49), UCI
  Machine Learning Repository. The benchmark uses hourly `pm2.5` readings
  from `PRSA_data_2010.1.1-2014.12.31.csv`.

Both sources use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The benchmark derives lagged features, filters missing observations and
reports aggregate errors. The original archives remain with UCI.
