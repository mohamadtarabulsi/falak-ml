# SPDX-License-Identifier: SUL-1.0
"""Checks which label columns a Polars panel accepts and what errors say."""

import datetime

import pytest
from sklearn.linear_model import Ridge

pl = pytest.importorskip("polars")

# pylint: disable-next=wrong-import-position
from falak_ml import forecast

_OPTIONS = {
    "horizon": 2,
    "lags": (1, 7),
    "known": ("promo",),
    "past": ("weather",),
    "static": ("format",),
    "categorical": ("promo", "weather", "format"),
}
_DAY = pl.col("ds") == datetime.date(2024, 2, 20)
_OTHER = pl.col("unique_id") == "b"


def _panel():
    """Two stores with 60 observed days and a plan for the next two."""
    rows = []
    for store, layout in (("a", "city"), ("b", "mall")):
        for day in range(62):
            sale = day % 5 == 0 and day % 3 > 0
            weather = ("sun", "rain", "wind")[day * day % 3]
            level = 20 + day % 7 + 6 * sale - 2 * (weather == "rain")
            rows.append(
                {
                    "unique_id": store,
                    "ds": datetime.date(2024, 1, 1)
                    + datetime.timedelta(days=day),
                    "y": float(level) if day < 60 else None,
                    "promo": "sale" if sale else "none",
                    "weather": weather if day < 60 else None,
                    "format": layout,
                    "known_at": datetime.date(2023, 12, 31),
                }
            )
    return pl.DataFrame(rows)


def _change(name, value, rows):
    return pl.when(rows).then(pl.lit(value)).otherwise(name).alias(name)


def _blend(data, **options):
    run = forecast.polars_run(
        data,
        {"light": Ridge(1.0), "strong": Ridge(100.0)},
        windows=3,
        **{**_OPTIONS, **options},
    )
    return run.blend().deploy()


@pytest.mark.parametrize(
    "name, value, rows, message",
    [
        ("promo", None, _DAY, "promo has no label for a on 2024-02-20 and 1 "),
        ("weather", None, _DAY & _OTHER, "weather. It has no label for b on 2"),
        ("format", None, _OTHER, "format. It has no label for b on 2024-01-01"),
        ("promo", "  ", _DAY & _OTHER, "promo is blank for b on 2024-02-20"),
        ("format", "city", _OTHER & _DAY, "format changes within b"),
    ],
)
def test_first_wrong_label_is_named(name, value, rows, message):
    """A user can go to the row without searching the whole panel."""
    with pytest.raises(ValueError, match=message):
        _blend(_panel().with_columns(_change(name, value, rows)))


def test_wrong_columns_are_named():
    """Types, roles and repeated names each point to the column to change."""
    data = _panel()
    with pytest.raises(ValueError, match="promo holds Float64 values"):
        _blend(data.with_columns(promo=pl.lit(0.5)))
    with pytest.raises(ValueError, match="Also list 'weather' in known, past"):
        _blend(data, past=())
    with pytest.raises(ValueError, match="'promo' is listed twice"):
        _blend(data, categorical=("promo", "promo"))
    with pytest.raises(ValueError, match="max_categories=1 with 2 labels"):
        _blend(data, max_categories=1)
    with pytest.raises(ValueError, match="Missing known_at. Add the date"):
        _blend(data.drop("known_at"))
    with pytest.raises(TypeError, match="Polars or pandas table"):
        _blend(data.to_dict(as_series=False))


def test_later_rows_use_the_original_names():
    """Plans and updates never mention the indicator columns."""
    model = _blend(_panel())
    plan = _panel().filter(pl.col("y").is_null())
    later = plan.with_columns(y=pl.lit(20.0), weather=pl.lit("sun"))
    with pytest.raises(ValueError, match="promo has no label for a on 2024-0"):
        model.predict(plan.with_columns(promo=pl.lit(None)))
    with pytest.raises(ValueError, match=r"Missing columns \['promo'\]"):
        model.predict(plan.drop("promo"))
    with pytest.raises(ValueError, match=r"Missing columns \['weather'\]"):
        model.update(later.drop("weather"))
    with pytest.raises(ValueError, match="no 'kiosk', the label of b on 2024"):
        model.update(later.with_columns(_change("format", "kiosk", _OTHER)))


def test_true_and_false_are_labels(tmp_path):
    """A yes or no column gives the forecasts of the same words as text."""
    data = _panel().with_columns(promo=pl.col("promo") == "sale")
    model = _blend(data)
    assert model.categories["promo"] == ("false", "true")
    words = _blend(data.with_columns(pl.col("promo").cast(pl.String)))
    assert model.predict().equals(words.predict())
    path = tmp_path / "stores.falak"
    model.save(path)
    plan = data.filter(pl.col("y").is_null())
    loaded = forecast.PolarsRun.load_blend(path)
    assert loaded.predict(plan).equals(model.predict())
    swapped = loaded.predict(plan.with_columns(~pl.col("promo")))
    assert not swapped["prediction"].equals(model.predict()["prediction"])


def test_leads_without_a_plan_need_no_label(tmp_path):
    """An empty label is fine where the model ignores the planned column."""
    model = _blend(_panel(), known_by_horizon={2: ()})
    plan = _panel().filter(pl.col("y").is_null())
    last = pl.col("ds") == pl.col("ds").max()
    open_end = plan.with_columns(_change("promo", None, last))
    path = tmp_path / "stores.falak"
    model.save(path)
    for source in (model, forecast.PolarsRun.load_blend(path)):
        assert source.predict(open_end).equals(model.predict())
        with pytest.raises(ValueError, match="Missing known"):
            source.predict(plan.with_columns(_change("promo", None, ~last)))


def test_a_plan_for_some_leads_names_its_column():
    options = {**_OPTIONS, "known_by_horizon": {1: ("promo",)}}
    model = forecast.fit_categorical_polars(_panel(), **options)
    plan = model.make_future_dataframe().with_columns(
        promo=pl.lit(None, pl.String),
        format=pl.lit("city"),
        known_at=pl.lit(_panel()["known_at"].min()),
    )
    with pytest.raises(ValueError, match="values. No promo for"):
        model.predict(plan)


@pytest.mark.parametrize(
    "options, message",
    [
        ({"known": ("model",)}, "'model' can't be .* Forecasts use that"),
        ({"known": ("opened_at",)}, "'opened_at' can't be .* publication"),
        ({"known": ("*",)}, r"'\*' can't be .* name each one"),
        ({"known": ("^pro.*$",)}, "can't be .* name each one"),
        ({"known": (" ",)}, "' ' can't be .* not a column name"),
        ({"known": (["promo"],)}, r"\['promo'\] can't be .* not a column"),
        ({"known": ("promo", "format")}, "'format' .* It is listed twice"),
        ({"sample_weight": "promo"}, "'promo' .* It is listed twice"),
    ],
)
def test_refused_names_are_quoted(options, message):
    with pytest.raises(ValueError, match=message):
        forecast.fit_categorical_polars(_panel(), **{**_OPTIONS, **options})


@pytest.mark.parametrize(
    "days, lead, when",
    [(0, 1, "before"), (1, 2, "more than 1 period before")],
)
def test_late_plans_are_explained(days, lead, when):
    late = _panel().with_columns(
        known_at=pl.col("ds") - datetime.timedelta(days=days)
    )
    message = f"at lead {lead}. No plan was .* must be {when} ds at this lead"
    with pytest.raises(ValueError, match=message):
        forecast.fit_categorical_polars(late, **_OPTIONS)
    numbers = late.with_columns(promo=(pl.col("promo") == "sale").cast(int))
    options = {"horizon": 2, "lags": (1, 7), "known": ("promo",)}
    with pytest.raises(ValueError, match=message):
        forecast.fit_polars(numbers, **options)
    ignored = {lead: () for lead in range(days + 1, 3)}
    fitted = forecast.fit_polars(numbers, known_by_horizon=ignored, **options)
    assert fitted.make_future_dataframe().height == 4
