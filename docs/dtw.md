# Compare series with dynamic time warping

Use dynamic time warping (DTW) to find similar shapes when peaks arrive at
different times or last for different durations. For example, compare a new
demand curve against a library of past promotions. Keep the original dates for
forecast evaluation. Shifting a peak to match the outcome can hide a late
prediction.

## Inspect the matched rows

```python
from falak_ml.forecast.dtw import dtw, dtw_distance

observed = [1, 1, 3, 5, 2]
template = [1, 3, 5, 5, 1]
match = dtw(observed, template, window=1)

print(match.path.tolist())
# [[0, 0], [1, 0], [2, 1], [3, 2], [3, 3], [4, 4]]

a, b = match.warped()
assert a.tolist() == [1, 1, 3, 5, 5, 2]
assert b.tolist() == [1, 1, 3, 5, 5, 1]
assert match.distance == 1
assert match.mean_distance == 1 / 6
assert dtw_distance(observed, template, window=0) == 5
```

Each row of `path` holds zero-based positions in the left and right series.
A repeated position stretches that observation across several matches.
`warped()` returns new NumPy arrays with their original component dimensions.
Inputs may be finite numeric vectors, matrices, pandas Series or DataFrames.
Rows follow the supplied order. Sort and resample first when timestamps matter.
For two DataFrames, column labels must match in order.

The path runs from the first pair to the last using steps of (1, 0), (0, 1)
or (1, 1). The exact optimization minimizes total cost within the window.
`mean_distance` divides this total by the resulting number of pairs. It can
vary across tied paths. Ties favor a diagonal predecessor, then the previous
left-series row, then the previous right-series row. Distinct series can
have a distance of zero when they differ only in repeated observations.

## Compare multivariate series

Every component shares the same path. The default `"manhattan"` cost sums
absolute differences over components. `"euclidean"` sums per-pair Euclidean
norms along the path. `"squared_euclidean"` sums squared norms without taking
a final square root. Select weights or scale components according to their
units. Fit any scaling on the historical data available at the decision time.

```python
import numpy as np

from falak_ml.forecast.dtw import dtw_distance, itakura_window

a = np.array([[0, 0], [1, 2], [2, 4], [3, 2], [4, 0]])
b = a[[0, 1, 1, 1, 2, 3, 4]]


def weighted_cost(left, right):
    return abs(left[0] - right[0]) + 0.5 * abs(left[1] - right[1])


distance = dtw_distance(a, b, cost=weighted_cost, window=itakura_window(2))
assert distance == 0
```

A custom cost receives two floats for a single component, or two read-only
one-dimensional arrays for multiple components. It must return a finite,
nonnegative real number. Argument order is preserved for asymmetric costs.

## Bound the alignment

- `window=None` admits every pair.
- `window=r` uses the Sakoe–Chiba band `abs(i - j) <= r`. The nonnegative
  integer radius must cover the difference in sequence lengths. Zero
  forces a diagonal path for equal lengths.
- `window=itakura_window(s)` bounds slopes measured from each endpoint
  between `1 / s` and `s` in normalized time. Both axes span zero to one.
  This constrains the allowed cells, while individual steps can still
  be horizontal or vertical.
- A function `window(i, n_left, n_right)` can return any contiguous range
  of permitted right-series indices as `(start, stop)`, excluding `stop`.
  The solver raises `ValueError` when no complete path fits.

For example, permit a template event to occur up to two rows after the
observed event, but never earlier.

```python
from falak_ml.forecast.dtw import dtw


def later_only(i, n_left, n_right):
    return i, min(n_right, i + 3)


match = dtw([1, 3, 4], [1, 1, 3, 4], window=later_only)
assert match.distance == 0
assert all(0 <= j - i <= 2 for i, j in match.path)
```

## Memory and runtime

For `K` allowed pairs and `p` components, built-in costs take `O(K p)` time.
Unrestricted alignment visits the product of the two lengths. A radius of
`r` visits at most `2r + 1` cells per left row. For a custom callback, total
time depends on the cost of each call.

Both methods copy the inputs to double precision. With maximum row width
`w`, `dtw_distance` needs `O(w p)` additional working memory. Use it to
rank many candidate templates, then call `dtw` on the best match to inspect
the path. Path recovery stores one predecessor byte per allowed cell,
per-row metadata and the output positions. Long unrestricted alignments
can exhaust memory. Choose a window that matches the expected timing error.

## Align long series at several resolutions

Use `fast_dtw` when the full grid is expensive and the timing shift is
unknown. It pools adjacent rows, aligns the coarser series and searches around
the projected path at each finer resolution. The result has the same
`Alignment` interface as `dtw`. Run
`python -m pip install "falak-ml[diagnostics]"` to plot either result.

```python
from falak_ml.forecast import fast_dtw, plot_alignment

left = [6, 0, 1, 3, 7, 4]
right = [4, 5, 4, 6, 0, 6]
narrow = fast_dtw(left, right, radius=0)
match = fast_dtw(left, right, radius=2)
assert narrow.distance == 18 and match.distance == 12

figure = plot_alignment(match, max_links=5)
figure.savefig("alignment.png")
```

The radius controls how far to search around the projected path. Even zero
allows shifts. A wide search may cost more than exact alignment. When the
shorter series has fewer than `radius + 2` rows the search is exact.
Otherwise the distance gives an upper bound on the exact optimum. Recheck
close matches with `dtw` before ranking them.

Rows of a multivariate series are pooled by time, keeping components
separate. Custom costs must also accept averages. For an odd number of rows
the last observation is carried into the next coarser series unchanged.
Use `component=1` to inspect the second component. The left plot limits
connectors to `max_links` while the right plot shows the complete path.

The coarse search and overlay adapt [Darts 0.48.1 dynamic time
warping](https://github.com/unit8co/darts/tree/dcdde2414f07f13b3bbb095428d9c6cc41492588/darts/dataprocessing/dtw)
under Apache 2.0. Falak uses double precision and compact predecessor rows.
Rounding can select a different path when two costs nearly coincide.
