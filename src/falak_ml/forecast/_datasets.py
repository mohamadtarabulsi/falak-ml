# SPDX-License-Identifier: SUL-1.0
"""Records source files, schemas and clocks for the public dataset catalog."""

import dataclasses

from falak_ml.forecast._benchmark_datasets import BENCHMARKS
from falak_ml.forecast._classic_datasets import CLASSICS
from falak_ml.forecast._dataset_spec import Dataset
from falak_ml.forecast._pickup_datasets import PICKUPS

_UCI = "https://archive.ics.uci.edu/static/public/"
_BIKES = Dataset(
    name="bike_sharing",
    description="Washington, DC daily bike rentals",
    freq="D",
    start="2011-01-01",
    periods=731,
    targets=("cnt",),
    size=279992,
    sha256="b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401",
    source="https://doi.org/10.24432/C5W894",
    license="CC BY 4.0",
    credit="H. Fanaee-T (2013), Bike Sharing, UCI",
    url=_UCI + "275/bike+sharing+dataset.zip",
    member="day.csv",
)
_ENERGY = Dataset(
    name="appliances",
    description="Appliance energy use (Wh)",
    freq="10min",
    start="2016-01-11 17:00",
    periods=19735,
    targets=("Appliances",),
    size=11979507,
    sha256="2fccf354445d886e7917620b0195db1f3e3e34d5a067a93b844694a4c561255a",
    source="https://doi.org/10.24432/C5VC8G",
    license="CC BY 4.0",
    credit="L. Candanedo (2017), Appliances Energy Prediction, UCI",
    url=_UCI + "374/appliances+energy+prediction.zip",
    member="energydata_complete.csv",
)
_BEIJING = Dataset(
    name="beijing_pm25",
    description="Beijing PM2.5 concentration (µg/m³)",
    freq="h",
    start="2010-01-01",
    periods=43824,
    targets=("pm2.5",),
    size=2010658,
    sha256="40cdd29c24918e855133dce280ff59779bb0b5852898e05bafcf422a4cc0a175",
    source="https://doi.org/10.24432/C5JS49",
    license="CC BY 4.0",
    credit="S. Chen (2015), Beijing PM2.5, UCI",
    url=_UCI + "381/beijing+pm2+5+data.zip",
    member="PRSA_data_2010.1.1-2014.12.31.csv",
    missing=2067,
)


def _series(
    name: str,
    r_name: str,
    description: str,
    freq: str,
    start: str,
    periods: int,
    size: int,
    digest: str,
    *,
    missing: int = 0,
) -> Dataset:
    """Identifies an R time series with a fractional year clock."""
    manual = "https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/"
    mirror = "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/"
    return Dataset(
        name=name,
        description=description,
        freq=freq,
        start=start,
        periods=periods,
        targets=("value",),
        size=size,
        sha256=digest,
        source=f"{manual}{r_name}.html",
        license="Unspecified for data",
        credit=f"R datasets, {r_name} via Rdatasets",
        url=f"{mirror}{r_name}.csv",
        missing=missing,
    )


def _ett(file: str, size: int, digest: str) -> Dataset:
    """Identifies a complete hourly or quarter-hourly transformer record."""
    hourly = file.startswith("ETTh")
    return Dataset(
        name=file.lower(),
        description=f"Electricity transformer temperature and load ({file})",
        freq="h" if hourly else "15min",
        start="2016-07-01",
        periods=17420 if hourly else 69680,
        targets=("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"),
        size=size,
        sha256=digest,
        source="https://github.com/zhouhaoyi/ETDataset",
        license="CC BY-ND 4.0",
        credit="Haoyi Zhou et al., ETDataset",
        url=(
            "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/"
            "1d16c8f4f943005d613b5bc962e9eeb06058cf07/"
            f"ETT-small/{file}.csv"
        ),
    )


_DATASETS = (
    *BENCHMARKS,
    *CLASSICS,
    *PICKUPS,
    _ett(
        "ETTh1",
        2589657,
        "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066",
    ),
    _ett(
        "ETTh2",
        2417960,
        "a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b",
    ),
    _ett(
        "ETTm1",
        10360719,
        "6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e",
    ),
    _ett(
        "ETTm2",
        9677236,
        "db973ca252c6410a30d0469b13d696cf919648d0f3fd588c60f03fdbdbadd1fd",
    ),
    _BIKES,
    dataclasses.replace(
        _BIKES,
        name="bike_riders",
        description="DC bike rentals by rider category",
        targets=("casual", "registered"),
    ),
    _ENERGY,
    dataclasses.replace(
        _ENERGY,
        name="house_temperatures",
        description="Nine indoor and outdoor temperature sensors (°C)",
        targets=tuple(f"T{i}" for i in range(1, 10)),
    ),
    _BEIJING,
    _series(
        "air_passengers",
        "AirPassengers",
        "International airline passengers (thousands)",
        "MS",
        "1949-01-01",
        144,
        3032,
        "bdb98adbd418a6de6842a742e0602f363c3b841c26677e7e61a1e055e9509bd8",
    ),
    _series(
        "uk_driver_casualties",
        "UKDriverDeaths",
        "Car drivers killed or seriously injured in Great Britain",
        "MS",
        "1969-01-01",
        192,
        4264,
        "5ea8754082b2a4649966f6f639dc8a06fef2a1e2f7e3a41a372501986369179f",
    ),
    _series(
        "nottingham",
        "nottem",
        "Nottingham air temperature (°F)",
        "MS",
        "1920-01-01",
        240,
        5306,
        "634e2e374c5d59c1332e6e6de207d691cb4ebdcd007f7f0e2993ac2a19c90473",
    ),
    _series(
        "us_accidents",
        "USAccDeaths",
        "US accidental deaths",
        "MS",
        "1973-01-01",
        72,
        1580,
        "7eb8927b29341a5abe4420a278e4e21100af1a14212d700a0f296f7462377b29",
    ),
    _series(
        "sunspots",
        "sunspots",
        "Monthly sunspot numbers",
        "MS",
        "1749-01-01",
        2820,
        70782,
        "8db04db1d4406f8a005c00fc3a4647de1845fd3e7e7bbde4ad176a19037c9e60",
    ),
    _series(
        "australia_population",
        "austres",
        "Australian residents (thousands)",
        "QS",
        "1971-04-01",
        89,
        1596,
        "676629939eb52bae0ab9ce1cf6f094d0628eb79c8ee3627decbd550a97ece587",
    ),
    _series(
        "uk_gas",
        "UKgas",
        "UK gas consumption (million therms)",
        "QS",
        "1960-01-01",
        108,
        1732,
        "69ec013fbeeaf956a42603aaf8f68d943a3aab5f90b6ed89c5de2ed02eba59ff",
    ),
    _series(
        "johnson_earnings",
        "JohnsonJohnson",
        "Johnson & Johnson earnings per share",
        "QS",
        "1960-01-01",
        84,
        1266,
        "8d84846f400a24fd6bed71d80c5a89b9cda2e47702ef58c03610a538ca9157e7",
    ),
    _series(
        "presidents",
        "presidents",
        "US presidential approval (%)",
        "QS",
        "1945-01-01",
        120,
        1580,
        "e69d938cafd0ba2892da000605844af43f6506f2022c054944466de5de3bc5fc",
        missing=6,
    ),
    _series(
        "lake_huron",
        "LakeHuron",
        "Lake Huron level (feet)",
        "YS",
        "1875-01-01",
        98,
        1469,
        "7fe634970d5b28128ade898c3932dbc4015fecbeb6dabc443efaf88a2fd037d8",
    ),
    _series(
        "nile",
        "Nile",
        "Nile flow at Aswan (100 million m³)",
        "YS",
        "1871-01-01",
        100,
        1242,
        "d0452bea38c61e796a4eeb950bf91d20fb5c7f13d5822eadf5990fe54f9c8d07",
    ),
    _series(
        "lynx",
        "lynx",
        "Canadian lynx trappings",
        "YS",
        "1821-01-01",
        114,
        1438,
        "0766d4043eb8a20ac83afefff1c78063beff3891571c59e8e38d72503ca86cf1",
    ),
    _series(
        "annual_sunspots",
        "sunspot.year",
        "Annual sunspot numbers",
        "YS",
        "1700-01-01",
        289,
        3792,
        "f6d6b62da79feac7408cd876efff2bf9c9853fd6b76b59ed3717a51d997764f9",
    ),
    _series(
        "discoveries",
        "discoveries",
        "Scientific discoveries per year",
        "YS",
        "1860-01-01",
        100,
        1014,
        "02bb14a10cd308044c8b0427ce6ced50e06b1423b9624cd027473c1c4e7ffc8b",
    ),
)

CATALOG = {dataset.name: dataset for dataset in _DATASETS}
