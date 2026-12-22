# SPDX-License-Identifier: SUL-1.0
"""Pins smaller forecasting benchmarks and describes their time axes."""

from falak_ml.forecast._benchmark_datasets import MIRROR
from falak_ml.forecast._dataset_spec import Dataset

_DOCS = (
    "https://github.com/unit8co/darts/blob/"
    "dcdde2414f07f13b3bbb095428d9c6cc41492588/datasets/"
)


def _benchmark(
    filename,
    name,
    description,
    freq,
    start,
    periods,
    targets,
    size,
    digest,
    *,
    credit="Darts dataset collection, Unit8",
    reference=None,
    **kwargs,
):
    """Describes a source snapshot without bundling or redistributing data."""
    return Dataset(
        name=name,
        description=description,
        freq=freq,
        start=start,
        periods=periods,
        targets=targets,
        size=size,
        sha256=digest,
        source=reference or _DOCS + filename,
        license="Unspecified for data",
        credit=credit,
        url=MIRROR + filename,
        **kwargs,
    )


_REGIONS = ("NSW", "VIC", "QLD", "SA", "WA", "TAS", "NT")
_PURPOSES = ("Hol", "VFR", "Bus", "Oth")
_BREAKDOWN = tuple(
    f"{region} - {purpose.lower()}"
    for purpose in _PURPOSES
    for region in _REGIONS
)
_TOURISM = (
    "Total",
    *_PURPOSES,
    *_BREAKDOWN,
    *(
        f"{label} - {area}"
        for label in _BREAKDOWN
        for area in ("city", "noncity")
    ),
    *_REGIONS,
)

CLASSICS = (
    _benchmark(
        "ausbeer.csv",
        "ausbeer",
        "Australian beer production",
        "QS",
        "1956-01-01",
        211,
        ("Y",),
        3176,
        "52e08974f8459ff2860d516ba6e507eb6e8fe967d4339368013c37d7a95e599b",
        time_column="date",
    ),
    _benchmark(
        "australian_tourism.csv",
        "australian_tourism",
        "Australian domestic visitor nights by state, purpose and area",
        "QS",
        "1998-01-01",
        36,
        _TOURISM,
        17012,
        "bb2e8c5f9725b6b7f51fcfa9bf6c2f7821b359fe37c93b7be93194ab48c391c4",
        calendar="documented",
        reference="https://robjhyndman.com/publications/hierarchical-tourism/",
        credit=(
            "Tourism Research Australia, Athanasopoulos, Ahmed and Hyndman. "
            "Aggregations by Unit8"
        ),
    ),
    _benchmark(
        "gasrate_co2.csv",
        "gas_rate_co2",
        "Gas flow and carbon dioxide in a gas furnace",
        "9s",
        "1970-01-01",
        296,
        ("GasRate(ft3/min)", "CO2%"),
        3382,
        "da1474ddd1de5133fe1735b1204bd5f3ab819787958e9edcddaecfd6f05c758d",
        calendar="relative",
        reference=(
            "https://search.r-project.org/CRAN/refmans/"
            "tfarima/html/seriesJ.html"
        ),
        credit="Box and Jenkins, gas furnace series J",
    ),
    _benchmark(
        "heart_rate.csv",
        "heart_rate",
        "Instantaneous heart rate (beats per minute)",
        "500ms",
        "1970-01-01",
        1800,
        ("Heart rate",),
        15976,
        "4b69ffa9300e7d2973928820c14b863d00482bee348ff5c60aee46e7f7980962",
        calendar="relative",
    ),
    _benchmark(
        "exchange_rate.csv",
        "exchange_rate",
        "Eight exchange rates, one step per observation",
        "D",
        "1970-01-01",
        7588,
        ("0", "1", "2", "3", "4", "5", "6", "7"),
        516795,
        "f790284d51ac8c3918d4c9754a4779744c5de287b492e9267ed6a2aa60fb70c5",
        calendar="relative",
        credit="Lai and colleagues, multivariate time series data",
        reference="https://github.com/laiguokun/multivariate-time-series-data",
    ),
    _benchmark(
        "ice_cream_heater.csv",
        "ice_cream_heater",
        "Monthly heater and ice cream sales",
        "MS",
        "2004-01-01",
        198,
        ("heater", "ice cream"),
        2993,
        "6fbf2e1915b262db49d45ce6dbd88c7a3665dbc369236d8ac9e7909e4f2ff493",
        time_column="Month",
        time_format="%Y-%m",
    ),
    _benchmark(
        "monthly-milk.csv",
        "monthly_milk",
        "Milk production in pounds per cow",
        "MS",
        "1962-01-01",
        168,
        ("Pounds per cow",),
        2378,
        "2f05b2188e47010e588c3e2789f87b5b5a0b510c2c6a3a856a6d7b4b3974241e",
        time_column="Month",
        time_format="%Y-%m",
    ),
    _benchmark(
        "monthly-milk-incomplete.csv",
        "monthly_milk_incomplete",
        "Milk production in pounds per cow with missing months",
        "MS",
        "1962-01-01",
        168,
        ("Pounds per cow",),
        2196,
        "77ce317a3136fd00fc9228fb2d1296e12aabaed6049ca36de54e0248567304d7",
        missing_dates=13,
        missing=13,
        time_column="Month",
        time_format="%Y-%m",
    ),
    _benchmark(
        "taylor.csv",
        "taylor",
        "Electricity demand in England and Wales (MW)",
        "30min",
        "2000-06-05",
        4032,
        ("Y",),
        24196,
        "0c9cbfcb414fc0897ea27773f1dabbb933184c09b90b750d2029631d4a451ed0",
        calendar="documented",
        credit="James W. Taylor (2003)",
        reference="https://pkg.robjhyndman.com/forecast/reference/taylor.html",
    ),
    _benchmark(
        "temps.csv",
        "melbourne_temperature",
        "Daily minimum temperature in Melbourne",
        "D",
        "1981-01-01",
        3652,
        ("Daily minimum temperatures",),
        55847,
        "24921d8f1bfcb3050566ec947a940faaf549bacbad43cae1270e37d34fda76fc",
        missing_dates=2,
        missing=2,
        time_column="Date",
        time_format="%m/%d/%Y",
    ),
    _benchmark(
        "us_gasoline.csv",
        "us_gasoline",
        "Weekly US gasoline consumption",
        "W-FRI",
        "1991-02-08",
        1578,
        ("Gasoline",),
        26373,
        "88247f57ae77f26c56db50ee9c212860f70a2394ac1f75758a8cad56691b9be9",
        descending=True,
        time_column="Week",
        time_format="%m/%d/%Y",
    ),
    _benchmark(
        "wineind.csv",
        "wine",
        "Australian wine sales",
        "MS",
        "1980-01-01",
        176,
        ("Y",),
        3003,
        "7ecf11e401f47eadd653a13f4dd186dca13c2e73cf7a1f69d15f49d7ef51bba5",
        time_column="date",
    ),
    _benchmark(
        "woolyrnq.csv",
        "wool",
        "Australian woollen yarn production",
        "QS",
        "1965-01-01",
        119,
        ("Y",),
        1915,
        "a2758780af6976de8356410fe2be1a426e8561b821218fc1b1bc927668ac8873",
        time_column="date",
    ),
    _benchmark(
        "taxi_new_york_passengers.csv",
        "new_york_taxi",
        "New York City taxi passengers",
        "30min",
        "2014-07-01",
        10320,
        ("#Passengers",),
        265773,
        "cac434404cfaaf7809c50e2160ebeda9f39bb383854e62914f46748dc7f7569c",
        time_column="time",
    ),
    _benchmark(
        "zurich_electricity_consumption.csv",
        "zurich_electricity",
        "Zurich electricity use and local weather",
        "15min",
        "2015-01-01",
        268705,
        (
            "Value_NE5",
            "Value_NE7",
            "Hr [%Hr]",
            "RainDur [min]",
            "StrGlo [W/m2]",
            "T [°C]",
            "WD [°]",
            "WVs [m/s]",
            "WVv [m/s]",
            "p [hPa]",
        ),
        22645247,
        "994d0b97cc062850231f9a8947e2a64cef10759422f47f4a318e55ec181f0b2c",
        credit="City of Zurich Open Data, prepared by Unit8",
        time_column="Timestamp",
    ),
)
