# Encode fixed attributes for new series

Use floor area and region to forecast sales for a shop with just one week
of history. Fit the encoder on established shops so the new shop cannot
change the training scales or add columns to the model.

```python
import pandas as pd
from falak_ml import forecast


def shop(name, area, region, days):
    return pd.DataFrame(
        {
            "unique_id": name,
            "ds": pd.date_range(end="2026-01-31", periods=days),
            "y": [area / 5 + day % 7 for day in range(days)],
            "area": area,
            "region": region,
            "static_at": "2025-12-31",
        }
    )


training = pd.concat([shop("A", 20, "north", 22), shop("B", 40, "west", 14)])
encoder = forecast.fit_static_encoder(
    training,
    numeric=["area"],
    categorical=["region"],
    unknown="ignore",
)
assert encoder.categories == {"region": ("north", "west")}
model = forecast.fit_regression(
    encoder.transform(training), horizon=3, static=encoder.feature_names
)

new = shop("C", 35, "east", 7)
encoded = encoder.transform(new)
print(encoded[list(encoder.feature_names)].iloc[0].to_dict())
print(model.transfer(encoded).predict())
```

Each shop contributes one floor area to the mean and population standard
deviation. With areas 20 and 40 the mean is 30 and the deviation is 10,
so the new shop's area becomes 0.5. A constant field uses a divisor of
one. Use `scale=False` to keep numeric values in their original units.

Region contributes one indicator per observed training label, in the
order shown by `encoder.categories`. The default `unknown="error"` rejects
east. Here `unknown="ignore"` sets both indicators to zero. This lets the
[global regression](global.md) use the new shop's area and recent sales
without learning a separate effect for east. Use this option only if
that fallback is sensible for the data.

## What the encoder checks

- Supply `ds` and the selected attributes on each row. Use `unique_id`
  for multiple series. A dated table with one row per ID also works.
  Fit on the training split of each fold. If `y` is present during fit
  it must be fully observed. At transform time `y` may be blank or absent.
- Each attribute must stay constant within its series. Use finite numeric
  values and complete string or integer labels. Keep the label type
  consistent between fitting and [transfer](transfer.md). CSV fields
  arrive as text, including labels that look like numbers.
- Set `static_at` to the latest publication time of the selected attributes
  for each ID. It must be constant and strictly earlier than the series'
  first `ds`, after conversion to UTC. Keep supplying it if used at fit.
  Without `static_at` you certify these values were available in advance.
  If a shop moves or its selling area changes, use time-varying features.
- The encoder checks training IDs against their original records. New IDs
  are checked within each call and never added to the fitted encoder.
  Reuse the same source records for subsequent updates.
- `transform` preserves input rows and appends dense numeric columns. It
  rejects name collisions. Pass only `encoder.feature_names` as `static`.
  Avoid one-hot encoding identifiers or other fields with many labels.

## Deploy the encoder with the model

Save both artifacts from the same fit. The encoder's JSON contains the
settings, training IDs and one row of selected attributes per ID, including
any `static_at`. Protect it as training data. Loading recomputes the scales
and vocabulary from those rows, without access to sales or new shops.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as directory:
    folder = Path(directory)
    encoder.save(folder / "shops.json")
    forecast.save_regression(model, folder / "sales.zip")

    # In the serving process, load the matching pair.
    shops = forecast.StaticEncoder.load(folder / "shops.json")
    sales = forecast.load_regression(folder / "sales.zip")
    pd.testing.assert_frame_equal(
        sales.transfer(shops.transform(new)).predict(),
        model.transfer(encoded).predict(),
    )

# Recover a shop's attributes from just the model inputs.
west = shop("D", 35, "west", 7)
inputs = shops.transform(west).drop(columns=["area", "region"])
restored = shops.inverse_transform(inputs)
assert restored["region"].eq("west").all()
assert restored["area"].eq(35).all()
pd.testing.assert_frame_equal(shops.inverse_transform(encoded), new)
```

Keep the original dates, IDs and publication times in the inputs.
`inverse_transform` validates the encoded values, removes the generated
columns and appends any missing source attributes. Numeric reconstruction
for a new ID can incur floating-point rounding. Keep the raw columns when
exact source values or dtypes matter. In particular, all unseen regions
share the same all-zero encoding. Keep the original `region` column for
such rows or inversion will raise an error.
