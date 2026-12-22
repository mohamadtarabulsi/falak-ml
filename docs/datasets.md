# Try a forecast with public data

Discover the available series locally. The first download happens when you
call `load_dataset`. Install the [forecast extra](../README.md) to use this
workflow.

```python
from falak_ml.forecast import list_datasets, load_dataset, run, seasonal

catalog = list_datasets().set_index("name")
print(catalog[["description", "freq", "series", "periods", "missing"]])
```

## Forecast bike rentals

Compare yesterday's demand with the same day last week. The daily series
contains 731 observations from Washington, DC. A cache lets you reuse the
download for a second forecast by rider category.

```python
import tempfile

with tempfile.TemporaryDirectory() as cache:
    rentals = load_dataset("bike_sharing", cache_dir=cache)
    riders = load_dataset("bike_riders", cache_dir=cache, offline=True)

assert riders.groupby("ds").y.sum().equals(rentals.set_index("ds").y)
models = {"yesterday": seasonal(1), "last_week": seasonal(7)}
result = run(
    rentals,
    models,
    freq=catalog.at["bike_sharing", "freq"],
    horizon=7,
    windows=8,
    ensemble=False,
)
print(result.leaderboard[["model", "n", "mae"]])
print(result.future.query("model == 'auto'")[["ds", "prediction"]])
```

Each model makes 56 predictions across the final eight seven-day windows.
Repeating the last observed count misses by 1,050 rentals on average. The
same-weekday baseline misses by 1,413. Add your own model to `models` and
compare its mean absolute error on exactly these dates. The `auto` rows
show the choice made from earlier released results at each horizon.

Pass `riders` instead of `rentals` to forecast casual and registered riders
separately. The two categories sum to total rentals on each date. Including
them as contemporaneous features for the total would reveal the target.

## Choose a series

| Interval | Names |
| --- | --- |
| Sub-minute | `heart_rate` (500 ms), `gas_rate_co2` (9 seconds) |
| Ten minutes | `appliances`, `house_temperatures` (nine sensors), `weather` (21 measurements) |
| Fifteen minutes | `ettm1`, `ettm2` (seven sensors each), `electricity` (370 clients), `zurich_electricity` |
| Thirty minutes | `taylor`, `new_york_taxi` |
| Hourly | `beijing_pm25`, `etth1`, `etth2` (seven sensors each), `energy` (28 measurements), `traffic` (862 sensors), `uber_tlc_hourly` (262 locations) |
| Daily | `bike_sharing`, `bike_riders` (two categories), `melbourne_temperature`, `exchange_rate`, `uber_tlc_daily` (262 locations) |
| Weekly | `ilinet` (11 measurements), `us_gasoline` |
| Monthly | `air_passengers`, `nottingham`, `sunspots`, `uk_driver_casualties`, `us_accidents`, `ice_cream_heater`, `monthly_milk`, `monthly_milk_incomplete`, `wine` |
| Quarterly | `australia_population`, `johnson_earnings`, `presidents`, `uk_gas`, `ausbeer`, `australian_tourism`, `wool` |
| Annual | `annual_sunspots`, `discoveries`, `lake_huron`, `lynx`, `nile` |

Each call returns a fresh DataFrame with `unique_id`, `ds` and `y`. A single
series uses the dataset name as its ID. For multiple series the original
column names identify the targets. Calendar dates retain source clock time
without a timezone. Monthly, quarterly and annual dates mark period starts.
For example, the Australian population data begin in April 1971.

Check `catalog["calendar"]` before creating calendar features. The
`relative` series start at an arbitrary origin in 1970. For example,
`exchange_rate` uses one day per observation and cannot identify weekdays
or trading holidays. The `documented` series reconstruct the index from
a published start and cadence. [Australian tourism](https://robjhyndman.com/papers/hiertourism.pdf)
covers 36 quarters beginning in 1998. Taylor electricity demand starts on
June 5, 2000, with one reading every half hour.

Source files do not supply publication times. By default, `run` treats each
target as released one nanosecond before the next period. Supply a verified
`available_at` column for delayed reporting. Convert local timestamps to UTC
before joining other sources that use different timezones.

Missing measurements remain on the calendar. The Beijing series has 2,067
missing observations and the presidential approval series has six. Inspect
these before fitting, then use a [gap policy](calendar-gaps.md) that keeps
imputed values out of evaluation.

```python
from falak_ml.forecast import inspect_gaps

approval = load_dataset("presidents")
gaps = inspect_gaps(approval, freq=catalog.at["presidents", "freq"])
assert len(gaps) == 6
print(gaps)
```

## Load just the columns you need

For Portuguese electricity demand, two customers give 280,512 rows instead
of 51,894,720. Falak downloads and verifies the full archive once, reads
only the requested columns and keeps them in the order you specify.

```python
from falak_ml.forecast import load_dataset

meters = load_dataset(
    "electricity",
    targets=["MT_370", "MT_001"],
    cache_dir=".falak-data",
)
assert len(meters) == 280512
```

Use `list_datasets()` to look up the target names. For exploratory analysis
of `electricity`, `active_only=True` trims leading and trailing zeros
independently for each client. Zeros between readings stay in the data.
Leave it off for backtests because the last active date uses future data.

The `weather` and `ilinet` files omit nine and four timestamps respectively.
Falak restores those dates with missing values. The Spanish `energy` file
contains generation, demand and prices in different units. Pick related
columns before comparing absolute errors.

## Count pickups by location

The [NYC Taxi and Limousine Commission records via FiveThirtyEight](https://github.com/fivethirtyeight/uber-tlc-foil-response)
contain 14,270,479 trips from January through June 2015. Both views use
the same 71 MB download. Falak counts trips in chunks, so you can select
locations without loading the entire CSV into memory.

```python
from falak_ml.forecast import load_dataset

hourly = load_dataset("uber_tlc_hourly", targets=["1", "2"], cache_dir="data")
daily = load_dataset("uber_tlc_daily", targets=["1", "2"], cache_dir="data",
                     offline=True)
```

Each location has 4,344 hours or 181 days. A gap between observed pickups
counts as zero. Dates before the first pickup and after the last stay
missing. For exploration, `active_only=True` trims these outer gaps per
location. That choice uses the last pickup in the full file, so keep the
complete calendar for backtesting. The source does not specify a separate
license for the trip data.

## Reproduce a download

The catalog includes each view's source page, author credit, license,
download URL, file size in bytes and SHA-256 digest. For ZIP archives the
digest covers the original download. Views of the same archive reuse one
file. The loader reads only the specified member and checks the timestamps,
row count and number of missing readings.

- Omit `cache_dir` to keep data in memory for one call.
- Use a persistent directory such as `cache_dir=".falak-data"` to reuse
  downloads across runs. Keep raw data out of version control.
- Add `offline=True` to require a cached file. A missing file raises
  `FileNotFoundError`.
- Every read verifies the size and digest. If a cached file fails, check
  the path in the error and remove the corrupted copy before downloading
  again. If the publisher has changed the file, verification will also
  reject a new download.

## Sources and reuse

The UCI sources below carry the [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/).
The loader selects target columns, converts dates and reshapes observations
to long format. Retain attribution and describe any further changes when
sharing the data.

- H. Fanaee-T (2013), [Bike Sharing](https://doi.org/10.24432/C5W894).
- L. Candanedo (2017), [Appliances Energy Prediction](https://doi.org/10.24432/C5VC8G).
- A. Trindade (2015), [ElectricityLoadDiagrams20112014](https://doi.org/10.24432/C58C86).
- S. Chen (2015), [Beijing PM2.5](https://doi.org/10.24432/C5JS49).

The additional benchmarks use [Unit8's pinned mirror](https://github.com/unit8co/darts/tree/dcdde2414f07f13b3bbb095428d9c6cc41492588/datasets).
See [Caltrans PeMS](https://pems.dot.ca.gov/) for traffic, the
[Max Planck Institute in Jena](https://www.bgc-jena.mpg.de/wetter/) for
weather, the [CDC](https://www.cdc.gov/fluview/overview/) for ILINet and
[Nicholas Jhana's compilation](https://www.kaggle.com/datasets/nicholasjhana/energy-consumption-generation-prices-and-weather)
of ENTSO-E and Red Eléctrica de España data for Spanish electricity.

Several monthly, quarterly and annual series come from the R datasets package via
[Rdatasets](https://vincentarelbundock.github.io/Rdatasets/#license).
The mirror does not establish distribution rights for individual datasets.
Those rows read `Unspecified for data`. Check each original reference via
`catalog.at[name, "source"]` before redistribution.

Haoyi Zhou and colleagues publish the [ETT-small data](https://github.com/zhouhaoyi/ETDataset)
under [CC BY-ND 4.0](https://creativecommons.org/licenses/by-nd/4.0/).
Keep attribution with the original data. Avoid redistributing adaptations.
The [ETT guide](ett.md) shows the standard split dates and how to use the
load measurements as historical inputs.
