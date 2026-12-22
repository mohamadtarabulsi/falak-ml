# SPDX-License-Identifier: SUL-1.0
"""Public panel benchmarks with stable column labels and source calendars."""

from falak_ml.forecast._dataset_spec import Dataset

MIRROR = (
    "https://raw.githubusercontent.com/unit8co/darts/"
    "dcdde2414f07f13b3bbb095428d9c6cc41492588/datasets/"
)

BENCHMARKS = (
    Dataset(
        name="electricity",
        description="Portuguese electricity consumption by client (kW)",
        freq="15min",
        start="2011-01-01 00:15",
        periods=140256,
        targets=tuple(f"MT_{i:03d}" for i in range(1, 371)),
        size=261335609,
        sha256=(
            "f6c4d0e0df12ecdb9ea008dd6eef3518"
            "adb52c559d04a9bac2e1b81dcfc8d4e1"
        ),
        source="https://doi.org/10.24432/C58C86",
        credit="A. Trindade (2015), ElectricityLoadDiagrams20112014, UCI",
        license="CC BY 4.0",
        url=(
            "https://archive.ics.uci.edu/static/public/321/"
            "electricityloaddiagrams20112014.zip"
        ),
        member="LD2011_2014.txt",
        extraction_limit=710998915,
        time_column="Unnamed: 0",
    ),
    Dataset(
        name="traffic",
        description="Hourly road occupancy from Bay Area freeway sensors",
        freq="h",
        start="2015-01-01",
        periods=17544,
        targets=tuple(str(i) for i in range(862)),
        size=104181441,
        sha256=(
            "9fbdd16bc504f396a7fe154f26677f11"
            "37681987459092f6d7e141ac4f3b59c0"
        ),
        source="https://pems.dot.ca.gov/",
        credit="Caltrans PeMS, hourly traffic benchmark via Unit8",
        license="See Caltrans PeMS terms",
        url=MIRROR + "traffic.csv",
        time_column="Date",
    ),
    Dataset(
        name="weather",
        description="Ten-minute weather observations in Jena, Germany",
        freq="10min",
        start="2020-01-01 00:10",
        periods=52704,
        targets=(
            "p (mbar)",
            "T (degC)",
            "Tpot (K)",
            "Tdew (degC)",
            "rh (%)",
            "VPmax (mbar)",
            "VPact (mbar)",
            "VPdef (mbar)",
            "sh (g/kg)",
            "H2OC (mmol/mol)",
            "rho (g/m**3)",
            "wv (m/s)",
            "max. wv (m/s)",
            "wd (deg)",
            "rain (mm)",
            "raining (s)",
            "SWDR (W/m²)",
            "PAR (µmol/m²/s)",
            "max. PAR (µmol/m²/s)",
            "Tlog (degC)",
            "CO2 (ppm)",
        ),
        size=7182595,
        sha256=(
            "e5187654cfcc5b6358bb916170a1f7ce"
            "29dffe388b6ad0a003e9ab56693523d0"
        ),
        source="https://www.bgc-jena.mpg.de/wetter/",
        credit="Max Planck Institute for Biogeochemistry, Jena, via Unit8",
        license="See source terms",
        url=MIRROR + "weather.csv",
        time_column="Date Time",
        time_format="%d.%m.%Y %H:%M:%S",
        missing_dates=9,
        missing=189,
    ),
    Dataset(
        name="energy",
        description="Spanish electricity generation, load and prices in UTC",
        freq="h",
        start="2014-12-31 23:00",
        periods=35064,
        targets=(
            "generation biomass",
            "generation fossil brown coal/lignite",
            "generation fossil coal-derived gas",
            "generation fossil gas",
            "generation fossil hard coal",
            "generation fossil oil",
            "generation fossil oil shale",
            "generation fossil peat",
            "generation geothermal",
            "generation hydro pumped storage aggregated",
            "generation hydro pumped storage consumption",
            "generation hydro run-of-river and poundage",
            "generation hydro water reservoir",
            "generation marine",
            "generation nuclear",
            "generation other",
            "generation other renewable",
            "generation solar",
            "generation waste",
            "generation wind offshore",
            "generation wind onshore",
            "forecast solar day ahead",
            "forecast wind offshore eday ahead",
            "forecast wind onshore day ahead",
            "total load forecast",
            "total load actual",
            "price day ahead",
            "price actual",
        ),
        size=6062625,
        sha256=(
            "6ccdba32b23e4ebb7fa4dc31b93848ea"
            "778e5c918007a5ebbb6fa2cc993886c5"
        ),
        source=(
            "https://www.kaggle.com/datasets/nicholasjhana/"
            "energy-consumption-generation-prices-and-weather"
        ),
        credit="Nicholas Jhana, ENTSO-E and Red Eléctrica de España, via Unit8",
        license="CC0 (Kaggle listing)",
        url=MIRROR + "energy_dataset.csv",
        time_column="time",
        missing=70529,
    ),
    Dataset(
        name="ilinet",
        description="US weekly outpatient influenza-like illness surveillance",
        freq="W-SUN",
        start="1997-10-12",
        periods=1305,
        targets=(
            "% WEIGHTED ILI",
            "%UNWEIGHTED ILI",
            "AGE 0-4",
            "AGE 25-49",
            "AGE 25-64",
            "AGE 5-24",
            "AGE 50-64",
            "AGE 65",
            "ILITOTAL",
            "NUM. OF PROVIDERS",
            "TOTAL PATIENTS",
        ),
        size=84653,
        sha256=(
            "a63fef36d97d9fc6fa9561c093bb48d5"
            "d8dc2bc36d6b80621a7387c3529ab811"
        ),
        source="https://www.cdc.gov/fluview/overview/",
        credit="CDC, US Outpatient Influenza-like Illness Network, via Unit8",
        license="See CDC data terms",
        url=MIRROR + "ILINet.csv",
        time_column="DATE",
        missing_dates=4,
        missing=1779,
    ),
)
