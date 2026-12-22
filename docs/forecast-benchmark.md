# Compare forecasts with AutoGluon

[`Predictor`](predictor.md) and AutoGluon TimeSeries 1.6.4 forecast the same
rows in 43 tasks from [fev-bench](https://github.com/autogluon/fev), a benchmark
made by the authors of AutoGluon. The tasks use 39 public datasets, because some
forecast two different columns of one dataset. The benchmark's own code scored
both. We fixed the list of tasks before the first result: every one whose first
test has fewer than 50,000 rows. We never changed Falak ML to do better on them.

| Preset | Elo (95% range) | Lowest error | Error of `best` against it |
| --- | --- | ---: | ---: |
| Falak ML `best` | 1,315 (1,221 to 1,576) | 40 of 43 | |
| AutoGluon `best_quality` | 883 (765 to 945) | 2 of 43 | 16.1% lower |
| AutoGluon `high_quality` | 803 (668 to 865) | 1 of 43 | 18.6% lower |

`best` had a lower error than both AutoGluon presets on 40 of the 43 tasks.
Against the better of the two on each task its error was 14.6% lower on
average, and 13.7% lower for the forecast without its range. On two tasks the
difference is under 1%, which is a tie.

## Where the lead comes from

Mostly from one pretrained model. `best` prefers [Chronos-3 small](chronos.md)
and only leaves it when past tests favor another model or a blend. AutoGluon
1.6.4 uses the older Chronos-2. We ran Chronos-3 small alone on 38 of the
tasks. Its error was 13.0% lower than that of the better AutoGluon preset,
and it won 31. The other models, the tests and the blending in `best` took off
another 1.7%, and `best` beat Chronos-3 alone on 26 of the 38. A future
AutoGluon with the same model could close most of the gap.

## Where Falak ML loses

- **uk_covid_nation_1W/new.** 25% higher error than AutoGluon's `high_quality`
  on new weekly cases. `best` still beat `best_quality` there.
- **world_tourism.** 13% higher error on yearly visitors, where each country has
  few rows. AutoGluon's two presets gave the same forecast.
- **us_consumption_1M.** 3.5% higher error on monthly spending.
- **ecdc_ili.** Version 0.7.0 stopped on this flu task, because one country
  had too few rows for a test. We fixed that and ran the task again. The row
  below is from the fixed version. No other result was repeated.

## Every task

The error is the scaled quantile loss, so it judges the forecast and its range.
Lower is better. A negative difference means that `best` beats both AutoGluon
presets.

| Task | Falak ML `best` | AutoGluon `best_quality` | AutoGluon `high_quality` | Difference to the better AutoGluon |
| --- | ---: | ---: | ---: | ---: |
| australian_tourism | 0.676 | 0.700 | 0.696 | -2.8% |
| bizitobs_l2c_1H | 0.270 | 0.301 | 0.295 | -8.6% |
| ecdc_ili | 2.266 | 2.607 | 3.030 | -13.1% |
| ercot_1D | 0.752 | 0.860 | 0.848 | -11.4% |
| ercot_1M | 0.764 | 0.833 | 0.873 | -8.2% |
| ercot_1W | 0.930 | 1.078 | 1.190 | -13.7% |
| ETT_1D | 1.102 | 1.270 | 1.355 | -13.2% |
| ETT_1W | 2.279 | 2.343 | 2.343 | -2.8% |
| favorita_stores_1M | 1.725 | 1.745 | 1.754 | -1.1% |
| favorita_transactions_1M | 0.839 | 1.257 | 1.257 | -33.2% |
| favorita_transactions_1W | 1.013 | 1.154 | 1.245 | -12.2% |
| fred_md_2025/cee | 3.133 | 3.489 | 6.394 | -10.2% |
| fred_md_2025/macro | 4.904 | 5.309 | 5.417 | -7.6% |
| fred_qd_2025/cee | 1.742 | 2.210 | 2.317 | -21.2% |
| fred_qd_2025/macro | 3.320 | 3.537 | 3.393 | -2.1% |
| gvar | 0.541 | 0.557 | 0.566 | -2.8% |
| hierarchical_sales_1W | 0.608 | 0.617 | 0.619 | -1.4% |
| hospital | 0.660 | 0.683 | 0.683 | -3.5% |
| hospital_admissions_1D | 0.553 | 0.555 | 0.558 | -0.3% |
| hospital_admissions_1W | 0.576 | 0.577 | 0.577 | -0.1% |
| jena_weather_1D | 1.023 | 1.319 | 1.321 | -22.4% |
| kdd_cup_2022_1D | 0.697 | 0.726 | 0.960 | -3.9% |
| LOOP_SEATTLE_1D | 0.726 | 0.774 | 0.774 | -6.2% |
| M_DENSE_1D | 0.615 | 0.661 | 0.672 | -6.9% |
| proenfo_gfc14 | 0.246 | 0.445 | 0.426 | -42.3% |
| rohlik_orders_1D | 0.876 | 1.084 | 0.960 | -8.8% |
| rohlik_orders_1W | 1.453 | 1.657 | 1.558 | -6.8% |
| solar_1D | 0.597 | 1.054 | 1.054 | -43.4% |
| solar_1W | 1.228 | 1.592 | 1.592 | -22.9% |
| solar_with_weather_1H | 0.643 | 0.708 | 0.690 | -6.8% |
| uci_air_quality_1D | 1.015 | 1.168 | 1.138 | -10.8% |
| uci_air_quality_1H | 0.701 | 0.829 | 0.821 | -14.6% |
| uk_covid_nation_1D/cumulative | 5.961 | 7.611 | 7.394 | -19.4% |
| uk_covid_nation_1D/new | 2.014 | 2.065 | 2.117 | -2.4% |
| uk_covid_nation_1W/cumulative | 2.444 | 3.131 | 3.863 | -21.9% |
| uk_covid_nation_1W/new | 3.792 | 4.481 | 3.039 | +24.8% |
| uk_covid_utla_1W/cumulative | 15.845 | 21.641 | 21.641 | -26.8% |
| us_consumption_1M | 1.441 | 1.393 | 1.410 | +3.5% |
| us_consumption_1Q | 1.554 | 1.818 | 1.867 | -14.5% |
| us_consumption_1Y | 3.135 | 11.134 | 15.463 | -71.8% |
| world_co2_emissions | 2.566 | 4.402 | 4.606 | -41.7% |
| world_life_expectancy | 0.997 | 1.226 | 1.242 | -18.7% |
| world_tourism | 2.721 | 2.410 | 2.410 | +12.9% |

## How the comparison works

- **Settings.** Falak ML ran `Predictor.fit_quantiles(data, preset="best")` with
  the horizon and the known inputs of each task. Empty values took the last
  one before them. AutoGluon ran with the code that its authors wrote for this
  benchmark.
- **Time.** Four processor cores and no graphics card. AutoGluon had up to 15
  minutes to train on each task and usually took 7 with `high_quality` and 8
  with `best_quality`. Falak ML had no limit and usually took 2. Its forecasts
  were slower to make: usually 57 seconds a task, against 25 to 29.
- **Not tested.** AutoGluon's `extreme` preset needs a graphics card. Larger
  tasks, more time or a graphics card may change the order.
- **Several columns.** Tasks that ask for more than one column count each as
  a separate series, for both tools.
- **Weather.** Four tasks give the models measured weather for future days,
  which nobody has in real life. Without them the difference is 14.0%.
- **Overlap.** Chronos-3 is a pretrained model. Its authors say that they
  [removed every series of this
  benchmark](https://huggingface.co/amazon/chronos-3-small) from its training
  data.
- **Elo.** 400 points mean ten tasks won for each one lost. The average over
  the rows is 1,000. The range covers 95% of 1,000 draws of the data sources
  with replacement.
