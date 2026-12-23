# Convert multivariate histories and simulation paths

Use `Components` when a dense array or a MultiIndex table holds related
series on a shared calendar. Each value has a timestamp, component ID and
sample number. A deterministic series has a single sample. The storage
order is time, component, sample. Labels follow the UTC and series ID
rules of [panel preparation](../src/falak_ml/forecast/panel.py).

## Prepare a history

```python
import numpy as np
import pandas as pd

from falak_ml.forecast.components import Components

days = pd.date_range("2025-01-01", periods=4)
history = Components.from_array(
    [[5, 2], [6, 3], [4, 2], [8, 4]],
    dates=days,
    components=["north", "south"],
    available_at=np.column_stack([days, days + np.timedelta64(6, "h")]),
)
indexed = history.to_frame(multi_index=True)
restored = Components.from_frame(indexed)
panel = restored.to_panel(freq="D")
assert panel.frame.iloc[-1]["available_at"].hour == 6
assert history.to_array(axes=("component", "time")).shape == (2, 4)
print(history)
```

```text
Components(4 dates from 2025-01-01 to 2025-01-04; 2 components: north, south; release times)
```

`from_frame` accepts long rows with `ds`, `y`, optional `unique_id`, `sample`
and `available_at`. A named MultiIndex may supply the keys. Set `value="sales"`
to read a different value column. Conversion requires one finite number
per cell and consistent release times across samples. External tables sort
by timestamp, string ID and sample number. In-memory exports preserve the
ID order and names of static fields in pandas attributes. File formats such
as CSV lose these attributes. Pass `static=["region"]` when reading fixed
attributes from an external long table, and use `select` to set ID order.
Other extra columns are discarded. For irregular lengths or future
covariates keep the original long rows.

`to_panel` checks the frequency and requires one observation per cell.
Supply real publication times for delayed labels. If omitted, the panel
uses the final nanosecond of each period. Array export returns values only.
Keep the frame or a labeled DataArray to retain publication times.

## Read a wide table with fixed attributes

A wide table has an increasing timestamp index and one column per ID.
A named Series uses its name as the ID, and an unnamed Series uses
`"series"`. To include multiple draws, use two column levels in
`(unique_id, sample)` order. Samples run from zero through the last draw.

```python
locations = pd.DataFrame(
    {"region": ["coast", "hills"], "stores": [4, 7]},
    index=["south", "north"],
)
sales = Components.from_wide(
    history.to_wide(),
    available_at=history.available_at.iloc[::-1, ::-1],
    static=locations,
)
assert sales.static.loc["north", "stores"] == 7
assert sales.available_at.loc[days[2], "south"].hour == 6
reloaded = Components.from_wide(
    sales.to_wide(), available_at=sales.available_at, static=sales.static
)
pd.testing.assert_frame_equal(reloaded.to_frame(), sales.to_frame())
```

Wide values, release times and fixed attributes are separate tables.
Releases match by date and ID. Fixed attributes match by ID and must be
constant, complete text, numeric or boolean columns. Use `to_frame()` to
export all three in a single table. `to_panel()` uses observations and
releases for training. Keep the static table for models that accept it.

## Fill a table that has gaps

`Components` holds a complete grid and refuses missing values. Turn a wide
table with gaps into long rows, let `split_gaps` interpolate each short gap,
and read the result. `min_gap_size=3` fills gaps of up to two periods and
starts a new segment at a longer one.

```python
from falak_ml.forecast import split_gaps

holes = history.to_wide().astype(float)
holes.iloc[1, 0] = np.nan
rows = holes.reset_index(names="ds")
rows = rows.melt("ds", var_name="unique_id", value_name="y")
segments = split_gaps(rows, min_gap_size=3)
filled = Components.from_frame(next(segments).all_rows)
middle = (holes.iloc[0, 0] + holes.iloc[2, 0]) / 2
assert filled[1:2].to_wide().iloc[0, 0] == middle
name = holes.columns[0]
assert filled.available_at.loc[days[1], name] >= days[2]
```

The filled value counts as known only once the report after the gap is out.
`holes.interpolate()` in pandas gives the same number and loses that date.
Use `prepare_gaps(rows, max_gap=2)` to repeat the last report instead. Then
`Components.from_frame(panel.all_rows)` works the same way. The longest run
without a gap is
`max(split_gaps(rows), key=lambda part: len(part.frame))`.
See [separate outages](segments.md) and [calendar gaps](calendar-gaps.md).

## Slice, align and append observations

Square brackets take rows or components. A slice of positions leaves out its
end, as in a list. A slice of dates includes both ends. A date without a time
means midnight UTC, unlike in pandas, so add the time to keep the last day of
hourly data. A single string is always a component name.

```python
assert sales["2025-01-02":"2025-01-03"].dates.equals(days[1:3])
assert sales[1:3] == sales["2025-01-02":"2025-01-03"]
assert sales[-1].dates[0] == days[3]
assert sales[["south", "north"]].components == ("south", "north")
assert "2025-01-03" in sales
```

The methods below take an integer for a zero-based position, a fraction for
a share of the range from first to last position, or a UTC timestamp.
Fractions round down. In a calendar gap, both split methods put the earlier
observation on the left and the next on the right. An exact match goes on
the right for `split_before` and on the left for `split_after`.

```python
past, later = sales.split_before("2025-01-03")
assert past.dates[-1] == days[1]
assert later.dates[0] == days[2]
assert sales.split_after(1)[0].dates.equals(past.dates)
assert sales.drop_after(2).dates.equals(past.dates)
assert sales.drop_before(2, keep_point=True).dates.equals(later.dates)
assert sales.slice_n_points_before(days[2], 2).dates.equals(days[1:3])
assert sales.tail(1, axis="component").components == ("south",)
rebuilt = Components.concat([past, later.select(components=["south", "north"])])
pd.testing.assert_frame_equal(rebuilt.to_frame(), sales.to_frame())

north = sales.select(start=days[1], end=days[2], components=["north"])
south = sales.select(components=["south"])
north, south = north.align(south, on="time")
paired = Components.concat([north, south], axis="component")
assert paired.shape == (2, 2, 1)
doubled = (2 * paired).rename({"north": "north x2", "south": "south x2"})
both = Components.concat([paired, doubled], axis="component")
assert both.to_wide().loc[days[1], "south x2"] == 6
assert both.drop(["south", "south x2"]).components == ("north", "north x2")
```

`select` includes both endpoints. Selection and splitting use observation
times. For a training cutoff use `sales.to_panel().window(origin, horizon)`
so unpublished labels stay out of the fit. `align` intersects times and
IDs in left-hand order by default. Set `on="time"` or `on="component"` to
intersect only one axis. It takes any number of series, as in
`a, b, c = a.align(b, c)`. Empty results raise an error. Alignment leaves
gaps untouched. See [calendar gaps](calendar-gaps.md) to inspect them.

`concat` joins increasing, nonoverlapping dates by default. Component joins
require disjoint IDs on exactly the same dates. Both operations match
scenarios by position, so make sure draw numbers refer to the same
scenarios. Every input must agree on whether it tracks releases and fixed
attributes. When an ID appears in multiple inputs, its fixed attributes
must agree. Component joins require matching static column names and types.
All these operations preserve the inputs and return independent copies.

## Change the observation frequency

Group the four daily observations into two-day totals or interpolate a
value between each pair of dates. Each simulated path keeps its own values.

```python
totals = history.resample("2D", method="sum")
np.testing.assert_equal(totals.to_array()[:, :, 0], [[11, 5], [12, 6]])
south_release = totals.to_frame()["available_at"].iloc[1]
assert south_release == pd.Timestamp("2025-01-02 06:00")

half_days = history.resample("12h", method="interpolate")
np.testing.assert_equal(half_days.to_array()[1, :, 0], [5.5, 2.5])
```

The first south total is labeled January 1. It becomes usable at 06:00
on January 2, when the second observation arrives. Linear interpolation
also waits for both inputs. Pass `method_kwargs={"kind": "nearest"}`,
`"previous"` or `"next"` to copy one of the two neighbors instead. There are
no curved kinds such as cubic. Use the default `pad` to carry the previous
observation forward. Set `source_freq` for short or irregular inputs without
release times.

`origin`, `offset`, `closed` and `label` control bin boundaries and dates.
Summaries include partial bins. Empty bins raise an error. For complete
calendar periods in a long table, use [resample](resampling.md) instead.

## Convert simulated paths

```python
from falak_ml.forecast.sample_hierarchy import aggregate_samples

paths = Components.from_array(
    np.arange(12).reshape(3, 2, 2),
    axes=("sample", "time", "component"),
    dates=pd.date_range("2025-01-05", periods=2),
    components=["north", "south"],
)
samples = paths.to_samples(origin="2025-01-05", model="simulation")
totals = aggregate_samples(samples, {"all": ["north", "south"]})
assert totals["prediction"].tolist() == [1, 9, 17, 5, 13, 21]
predictions = Components.from_samples(samples)
np.testing.assert_array_equal(paths.to_array(), predictions.to_array())
```

```python
first = paths.select(samples=[0])
rest = paths.select(samples=[1, 2])
merged = Components.concat([first, rest], axis="sample")
pd.testing.assert_frame_equal(merged.to_frame(), paths.to_frame())
assert merged.mean().to_wide().loc["2025-01-05", "north"] == 4
assert merged.quantile(0.25).to_wide().loc["2025-01-05", "north"] == 2
```

Sample joins require matching timestamps, IDs and release times. Selecting
or joining draws numbers them from zero in the output order. `mean()`
and `quantile(q)` summarize draws separately for each time and component.
Quantiles use linear interpolation.

Keep each scenario on the same sample number across all series and leads.
`to_samples` builds leads 1 through the number of timestamps in order.
`from_samples` extracts one model at one origin with consecutive leads.
It retains predictions, dates and component IDs. Keep the original forecast
table for scoring, observed outcomes and run metadata. See also
[joint simulation](joint.md) and [coherent totals](sample_hierarchy.md).

## Measure spread and event probabilities

Each reduction leaves one value per time and component, preserving releases
and fixed attributes. On January 5 the northern draws are 0, 4 and 8.

```python
def north_first(result):
    return result.to_wide().loc["2025-01-05", "north"]


assert north_first(paths.min()) == 0
assert north_first(paths.median()) == 4
assert north_first(paths.max()) == 8
assert north_first(paths.var(ddof=1)) == 16
assert north_first(paths.std(ddof=1)) == 4
assert north_first(paths.probability_above(4)) == 1 / 3
assert north_first(paths.probability_above(4, inclusive=True)) == 2 / 3
```

Each draw has equal weight. Variance divides the sum of squared deviations
by the draw count minus `ddof`, which defaults to zero. Set `ddof=1` for
sample variance with at least two draws. Standard deviation is the square
root of that variance. A finite threshold applies to individual cells.
Integer thresholds must be exactly representable in binary64. For a
probability about an aggregate, first sum the relevant series within each
scenario, then count exceedances.

## Save and reload a complete grid

Use `save` for an exact round trip of a dense history or simulated paths
without flattening the sample axis. Files can have any extension.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as directory:
    file = Path(directory) / "sales.fvc"
    sales.save(file)
    loaded = Components.load(file)
    pd.testing.assert_frame_equal(loaded.to_frame(), sales.to_frame())

    paths.save(file)
    simulated = Components.load(file)
    np.testing.assert_array_equal(simulated.to_array(), paths.to_array())
    assert simulated.components == paths.components
```

The versioned file stores component and sample order, binary64 values,
timestamps, optional release times and typed fixed attributes. As in the
in-memory object, timestamps are UTC nanoseconds without zone labels.
Both occurrences of a repeated local hour stay distinct. To display local
times, use `loaded.dates.tz_localize("UTC").tz_convert("America/New_York")`.

Saving replaces the destination atomically after writing in its directory.
Fixed attributes support ordinary strings, booleans, integers through 64 bits
and floating-point values through 64 bits, including pandas nullable types
without missing values. Convert unsupported extension types before saving.
The format allows up to 16 MiB of JSON metadata and 512 MiB of uncompressed
arrays. Loading checks the file size, SHA-256 checksum, schema, array shapes
and usual grid rules without running stored code. Invalid files raise
`ValueError`. A checksum detects accidental corruption and cannot authenticate
the sender.

## Exchange xarray DataArrays

With `xarray` installed, name the dimensions `time`, `component` and `sample`.
Only time is mandatory. Provide time and component coordinates for their
axes. Sample labels, if supplied, must run from zero to the last draw.

```python
cube = history.to_xarray().transpose("component", "time", "sample")
recovered = Components.from_xarray(cube)
pd.testing.assert_frame_equal(recovered.to_frame(), history.to_frame())
```

The optional `available_at` coordinate has time and component dimensions
for multivariate series. Each fixed attribute is a coordinate on the
component axis. Conversion materializes a copy in memory.
