# SPDX-License-Identifier: SUL-1.0
"""Each check of a finished model must catch the fault it is named after."""

import warnings

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn import compose
from sklearn import ensemble
from sklearn import impute
from sklearn import linear_model
from sklearn import pipeline
from sklearn import preprocessing

from falak_ml import checks
from falak_ml import tables
from falak_ml.checks import _evidence

INPUTS = ["size", "age", "region"]


def houses(count: int, seed: int, start: str = "2024-01-01") -> pd.DataFrame:
    """Prices with a known formula and noise of 20."""
    random = np.random.default_rng(seed)
    days = np.sort(random.integers(0, 300, count))
    frame = pd.DataFrame(
        {
            "size": random.normal(100, 20, count),
            "age": random.integers(0, 80, count),
            "region": random.choice(["north", "south", "east"], count),
            "day": pd.Timestamp(start) + pd.to_timedelta(days, unit="D"),
        }
    )
    frame["price"] = truth(frame) + random.normal(0, 20, count)
    frame["sold"] = random.random(count) < chance(frame)
    return frame


def truth(frame: pd.DataFrame) -> pd.Series:
    """The best possible forecast of the price."""
    return (
        3 * frame["size"] - 1.5 * frame["age"] + 20 * (frame.region == "north")
    )


def chance(frame: pd.DataFrame) -> pd.Series:
    """The true chance of a sale."""
    return 1 / (1 + np.exp(-(frame["size"] - 100) / 15))


@pytest.fixture(name="train", scope="module")
def fixture_train():
    return houses(1500, 1)


@pytest.fixture(name="test", scope="module")
def fixture_test():
    return houses(1000, 2, "2025-01-01")


@pytest.fixture(name="model", scope="module")
def fixture_model(train):
    """A pipeline that copes with gaps and new categories."""
    return pipeline.make_pipeline(
        compose.make_column_transformer(
            (preprocessing.OneHotEncoder(handle_unknown="ignore"), ["region"]),
            remainder=impute.SimpleImputer(),
        ),
        ensemble.RandomForestRegressor(30, min_samples_leaf=5, random_state=0),
    ).fit(train[INPUTS], train["price"])


def verdict(model, data, name, target="price", **options):
    """Returns the only line of a check."""
    found = checks.check_model(model, data, target, checks=[name], **options)
    return found.table.iloc[0]


def fails(*args, **options):
    line = verdict(*args, **options)
    assert line["status"] == "fail", line["finding"]
    assert line["next_step"]
    return line["finding"]


def passes(*args, **options):
    line = verdict(*args, **options)
    assert line["status"] == "pass", line["finding"]
    return line["finding"]


def test_good_model_passes_every_check_that_applies(model, train, test):
    before = test.copy(deep=True)
    state = joblib.hash(model)
    found = checks.check_model(
        model, test, "price", training=train, time="day", irrelevant="sold"
    )
    assert found.failures == []
    assert found.passed
    assert found.task == "regression"
    unsure = found.table[found.table["status"] == "not checked"]
    assert unsure["name"].tolist() == ["ranges"]
    pd.testing.assert_frame_equal(test, before)
    assert joblib.hash(model) == state


def test_good_classifier_passes(train, test):
    model = linear_model.LogisticRegression().fit(
        train[["size"]], train["sold"]
    )
    found = checks.check_model(
        model, test, "sold", training=train, time="day", group="region"
    )
    assert found.task == "binary"
    # Logistic regression stops at missing values, as it should be told.
    assert found.failures == ["missing"]
    assert "'size'" in found.report()


def test_answers_counts_blanks_and_strange_chances(test):
    blanks = test["price"].where(test.index >= 7)
    assert "7 of 1,000 rows" in fails(blanks, test, "answers")
    chances = np.column_stack([1 - chance(test), chance(test)])
    chances[:5] = 0.9
    text = fails(chances, test, "answers", "sold")
    assert "5 of 1,000 rows don't have chances" in text
    assert "All 1,000" in passes(test["price"], test, "answers")


def test_baseline_compares_with_the_training_average(train, test):
    line = passes(truth(test), test, "baseline", training=train)
    usual = np.abs(test["price"] - train["price"].median()).mean()
    error = np.abs(test["price"] - truth(test)).mean()
    assert f"{1 - error / usual:.0%} lower" in line
    noise = np.random.default_rng(0).normal(200, 60, len(test))
    assert "higher" in fails(noise, test, "baseline")
    few = verdict(truth(test[:20]), test[:20], "baseline")
    assert few["status"] == "not checked"


def test_baseline_does_not_take_luck_for_skill():
    """Repeated rows of a few customers are not more evidence."""
    random = np.random.default_rng(3)
    data = pd.DataFrame({"customer": np.repeat(range(6), 100)})
    level = random.normal(0, 1, 6)[data["customer"]]
    data["y"] = level + random.normal(0, 0.1, 600)
    guess = data["y"].median() + 0.4 * np.sign(level) * (data["customer"] < 5)
    alone = verdict(guess, data, "baseline", "y")
    joined = verdict(guess, data, "baseline", "y", key="customer")
    assert alone["status"] == "pass"
    assert joined["status"] == "not checked"
    assert "luck" in joined["finding"]


def test_leaks_names_an_input_that_is_the_answer(model, test):
    data = test.assign(tax=test["price"] * 0.2 + 5)
    text = fails(lambda frame: frame["tax"] * 5 - 25, data, "leaks", time="day")
    assert text.startswith("'tax' almost gives 'price' away")
    assert "None of 3 inputs" in passes(model, test, "leaks")


def test_seen_finds_exact_copies(model, train, test):
    mixed = pd.concat([test, train[:60]], ignore_index=True)
    text = fails(model, mixed, "seen", training=train)
    assert "60 tested rows (6%) have the same inputs" in text


def test_seen_finds_near_copies(model, train, test):
    copies = train[:150].copy()
    copies["size"] += 1e-4
    mixed = pd.concat([test[:850], copies], ignore_index=True)
    assert "almost the same" in fails(model, mixed, "seen", training=train)


def test_seen_expects_repeats_where_inputs_have_few_values():
    """Honest rows repeat training inputs if there are few combinations."""
    random = np.random.default_rng(0)
    data = pd.DataFrame(random.integers(0, 4, (900, 3)), columns=list("abc"))
    data["y"] = data.sum(axis=1) + random.normal(size=900)
    text = passes(
        lambda frame: frame.sum(axis=1),
        data[:300],
        "seen",
        "y",
        training=data[300:],
    )
    assert "No sign" in text


def test_seen_finds_shared_dates_and_customers(model, train, test):
    options = {"training": train, "time": "day"}
    assert "No sign" in passes(model, test, "seen", **options)
    early = test.assign(day=test["day"] - pd.Timedelta(days=200))
    text = fails(model, early, "seen", **options)
    assert "of the tested rows are dated on or before 2024-10-26" in text
    train = train.assign(customer=np.arange(1500) // 5)
    shared = test.assign(customer=290 + np.arange(1000) // 5)
    text = fails(model, shared, "seen", training=train, key="customer")
    assert "5% of the tested rows are about a customer" in text
    # Known customers at later dates are what most models are for.
    options = {"training": train, "time": "day", "key": "customer"}
    passes(model, shared, "seen", **options)


def test_probabilities_catch_overconfidence(test):
    honest = chance(test)
    odds = np.log(honest / (1 - honest))
    passes(honest, test, "probabilities", "sold")
    text = fails(1 / (1 + np.exp(-4 * odds)), test, "probabilities", "sold")
    assert "When it says about" in text and "of the time" in text
    shifted = 1 / (1 + np.exp(-(odds + 1)))
    fails(shifted, test, "probabilities", "sold")
    named = verdict(test["sold"], test, "probabilities", "sold")
    assert "names a class without a chance" in named["finding"]


def test_probabilities_of_three_classes():
    random = np.random.default_rng(0)
    chances = random.dirichlet([1, 1, 1], 1500)
    draw = (random.random(1500)[:, None] > chances.cumsum(axis=1)).sum(axis=1)
    data = pd.DataFrame({"x": 1, "y": np.array(["a", "b", "c"])[draw]})
    passes(chances, data, "probabilities", "y")
    sharp = chances**3 / (chances**3).sum(axis=1, keepdims=True)
    fails(sharp, data, "probabilities", "y")


def test_ranges_count_misses(test):
    def table(width):
        middle = truth(test)
        return pd.DataFrame(
            {
                "prediction": middle,
                "lower": middle - width * 20,
                "upper": middle + width * 20,
            }
        )

    passes(table(1.2816), test, "ranges")
    assert "too narrow" in fails(table(0.6), test, "ranges")
    assert "wider than they need" in passes(table(3), test, "ranges")
    passes(table(0.6745), test, "ranges", level=0.5)
    turned = table(1).rename(columns={"lower": "upper", "upper": "lower"})
    assert "end below their start" in fails(turned, test, "ranges")


def test_groups_find_a_region_that_only_the_average_hides(test):
    test = test.drop(columns="sold")
    broken = truth(test)
    south = test["region"] == "south"
    broken[south] = np.random.default_rng(0).permutation(broken[south])
    text = fails(broken, test, "groups")
    assert "region south" in text
    assert "north" not in text
    assert "None of 3 groups" in passes(truth(test), test, "groups")


def test_groups_split_numbers_and_skip_small_groups(test):
    old = truth(test).where(test["age"] < 60, 400)
    text = fails(old, test, "groups", group=["age", "region"])
    assert "age (" in text
    rare = test["region"].where(test.index >= 10, "west")
    note = passes(truth(test), test.assign(region=rare), "groups")
    assert "1 group with under 30 rows left out" in note


def test_latest_finds_a_change_and_names_the_input(test):
    late = test["day"] >= test["day"].max() - pd.Timedelta(days=60)
    data = test.assign(size=test["size"] + 40 * late)
    stuck = truth(test) + 30 * late
    text = fails(stuck, data, "latest", time="day")
    assert "changed most are size" in text
    passes(truth(test), test, "latest", time="day")
    line = verdict(truth(test), test, "latest")
    assert line["next_step"] == 'Name it with time="date".'


@pytest.mark.parametrize(
    "growth, status", [(1.0, "pass"), (1.33, "not checked"), (2.0, "fail")]
)
def test_latest_tells_a_step_back_from_luck(growth, status):
    # Losses are the same in both parts, up to the growth of the later ones.
    days = pd.date_range("2025-01-01", periods=200)
    loss = np.tile([0.0, 1.0, 2.0, 1.0], 50)
    loss[160:] *= growth
    data = pd.DataFrame({"day": days, "wait": np.arange(200.0)})
    line = verdict(data["wait"] + loss, data, "latest", "wait", time="day")
    assert line["status"] == status, line["finding"]
    assert f"{growth - 1:.0%}" in line["finding"]
    assert ("could be luck" in line["finding"]) == (status == "not checked")


def test_order_finds_rows_that_lean_on_neighbors(model, train, test):
    text = fails(
        lambda frame: frame["size"].rolling(3, min_periods=1).mean(),
        test,
        "order",
    )
    assert "when the rows are shuffled" in text
    assert "columns get the same" in passes(model, test, "order")
    names = ["size", "age"]
    strict = linear_model.LinearRegression().fit(train[names], train["price"])
    assert "refuses columns" in passes(strict, test, "order")
    plain = passes(truth, test, "order")
    assert plain == "Shuffled rows and columns get the same answers."


def test_order_finds_columns_read_by_position(test):
    text = fails(
        lambda frame: frame.iloc[:, 0] * 3, test, "order", inputs=INPUTS[:2]
    )
    assert "when the columns come in another order" in text


def test_alone_finds_scales_from_the_tested_rows(test):
    def scaled(frame):
        size = frame["size"]
        return (size - size.mean()) / (size.std(ddof=0) or 1)

    fails(scaled, test, "alone")
    dated = verdict(scaled, test, "alone", time="day")
    assert dated["status"] == "not checked"
    passes(truth, test, "alone")


def test_future_finds_a_look_ahead(test):
    passes(
        lambda frame: frame["size"].expanding().mean(),
        test,
        "future",
        time="day",
    )
    text = fails(
        lambda frame: frame["size"].rolling(5, center=True).mean(),
        test,
        "future",
        time="day",
    )
    assert "when later rows are added" in text


def test_noise_finds_a_lookup_table(train):
    stored = dict(zip(train["size"], train["price"]))
    text = fails(
        lambda frame: frame["size"].map(stored).fillna(0), train, "noise"
    )
    assert "millionth" in text
    passes(truth, train, "noise")


def test_irrelevant_columns_must_not_matter(test):
    data = test.assign(file=np.arange(len(test)) % 7)
    sees = fails(
        lambda frame: truth(frame) + frame["file"],
        data,
        "irrelevant",
        irrelevant="file",
    )
    assert "with file, by up to 6" in sees
    passes(truth, data, "irrelevant", irrelevant=["file"])
    skipped = passes(
        truth, data, "irrelevant", irrelevant=["file"], inputs=INPUTS
    )
    assert "never sees file" in skipped


def test_repeat_finds_dice_and_changed_tables(test):
    random = np.random.default_rng(0)

    def dice(frame):
        return truth(frame) + random.normal(size=len(frame))

    fails(dice, test, "repeat")
    # Everything that compares two answers would blame the wrong cause.
    line = verdict(dice, test, "order")
    assert line["status"] == "not checked"

    def careless(frame):
        frame["size"] = frame["size"] * 2
        return frame["size"]

    before = test.copy(deep=True)
    assert "changes the table" in fails(careless, test, "repeat")
    pd.testing.assert_frame_equal(test, before)


def test_missing_values_must_not_break_it(model, train, test):
    passes(model, test, "missing")
    plain = linear_model.LinearRegression().fit(train[["size"]], train["price"])
    text = fails(plain, test, "missing")
    assert "stops with an error for missing values in 'size'" in text
    text = fails(lambda frame: 3 * frame["size"].fillna(-1e6), test, "missing")
    assert "far outside the usual range" in text


def test_new_categories_must_not_break_it(model, train, test):
    passes(model, test, "categories")
    strict = pipeline.make_pipeline(
        preprocessing.OneHotEncoder(), linear_model.Ridge()
    ).fit(train[["region"]], train["price"])
    assert "a new category in 'region'" in fails(strict, test, "categories")
    line = passes(truth, test, "categories", inputs=INPUTS)
    assert "sensibly" in line


def test_speed_measures_one_row(test):
    passes(truth, test, "speed")
    assert "The limit is" in fails(truth, test, "speed", slowest=1e-7)


def test_saved_models_need_trust(model, train, test, tmp_path):
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    with pytest.raises(ValueError, match="Pass trusted=True, or --trusted"):
        checks.check_model(path, test, "price")
    opened = checks.check_model(path, test, "price", trusted=True)
    given = checks.check_model(model, test, "price")
    unhurried = opened.table["name"] != "speed"
    pd.testing.assert_frame_equal(
        opened.table[unhurried], given.table[unhurried]
    )
    with pytest.raises(FileNotFoundError):
        checks.check_model(tmp_path / "none.joblib", test, "price")
    broken = tmp_path / "broken.joblib"
    broken.write_bytes(b"not a model")
    with pytest.raises(ValueError, match="Could not open broken.joblib"):
        checks.check_model(broken, test, "price", trusted=True)
    del train


def test_falak_table_models_and_files(train, test, tmp_path):
    trees = ensemble.HistGradientBoostingRegressor(
        max_iter=60, categorical_features="from_dtype"
    )
    fitted = tables.TablePredictor("price").fit(
        train[[*INPUTS, "price"]], models={"trees": trees}, folds=3, n_jobs=1
    )
    data = tmp_path / "test.csv"
    test.to_csv(data, index=False)
    found = checks.check_model(fitted, data, "price", training=train)
    assert found.failures == []
    ranges = found.table.set_index("name").loc["ranges"]
    assert ranges["status"] == "pass" and "claim 80%" in ranges["finding"]


@pytest.mark.parametrize(
    "name, separator",
    [("test.csv", ","), ("test.csv", ";"), ("A.TSV", "\t"), ("test.txt", ";")],
)
def test_a_plain_model_reads_any_text_table(
    train, test, tmp_path, name, separator
):
    model = pipeline.make_pipeline(
        compose.make_column_transformer(
            (preprocessing.OneHotEncoder(), ["region"]), remainder="passthrough"
        ),
        linear_model.LinearRegression(),
    )
    model.fit(train[INPUTS], train["price"])
    path = tmp_path / name
    test.to_csv(path, index=False, sep=separator)
    found = checks.check_model(
        model, path, "price", checks=["answers", "baseline"]
    )
    assert found.task == "regression"
    assert found.table["status"].tolist() == ["pass", "pass"]


def test_a_file_of_predictions(test, tmp_path):
    path = tmp_path / "predictions.csv"
    pd.DataFrame({"prediction": truth(test)}).to_csv(path, index=False)
    found = checks.check_model(path, test, "price")
    assert found.failures == []
    asked = found.table.set_index("name")["finding"]["order"]
    assert asked == "Stored predictions can't be asked again."


def test_report_and_folder(test, tmp_path):
    found = checks.check_model(
        truth(test) * 0, test, "price", checks=["answers", "baseline"]
    )
    assert found.failures == ["baseline"]
    assert not found.passed
    lines = found.report().splitlines()
    assert lines[0] == "Model check (regression): 1 passed, 1 failed"
    assert lines[2].startswith("FAIL")
    found.save(tmp_path / "out")
    assert (tmp_path / "out" / "report.txt").read_text().strip() == str(found)
    stored = pd.read_csv(tmp_path / "out" / "checks.csv")
    assert stored["name"].tolist() == ["answers", "baseline"]
    with pytest.raises(FileExistsError):
        found.save(tmp_path / "out")


def test_a_check_that_stops_does_not_stop_the_others(test):
    def picky(frame):
        if len(frame) == 1:
            raise RuntimeError("needs two rows")
        return truth(frame)

    found = checks.check_model(picky, test, "price").table.set_index("name")
    assert found.loc["alone", "status"] == "not checked"
    assert "needs two rows" in found.loc["alone", "finding"]
    assert found.loc["baseline", "status"] == "pass"


def test_a_registered_check_runs_for_its_own_task(monkeypatch):
    # pylint: disable=protected-access
    monkeypatch.setattr(
        checks._registry, "_CHECKS", dict(checks._registry._CHECKS)
    )

    class Splitter:
        check_task = "groups of rows"

    def enough(case):
        assert isinstance(case.model, Splitter)
        count, least = case.data["group"].nunique(), case.options["least"]
        if count < least:
            return checks.failed(f"Only {count} groups.", "Ask for more.")
        return checks.passed(f"{count} groups.")

    checks.register(
        "enough", "Has enough groups", enough, tasks=["groups of rows"]
    )
    data = pd.DataFrame({"group": [1, 1, 2]})
    found = checks.check_model(Splitter(), data, options={"least": 3})
    assert found.failures == ["enough"]
    assert checks.checks("groups of rows")["name"].tolist() == ["enough"]
    assert "enough" not in checks.checks("binary")["name"].tolist()
    found = checks.check_model(Splitter(), data, options={"least": 2})
    assert found.passed


@pytest.mark.parametrize(
    "change, message",
    [
        ({"target": None}, "Name the column with the answers"),
        ({"target": "cost"}, "No column 'cost'. The table has"),
        ({"checks": ["speling"]}, r"No check \['speling'\] for regression"),
        ({"checks": "speed"}, r"Pass a list, such as checks=\['speed'\]"),
        ({"group": "town"}, "No column 'town'"),
        ({"inputs": ["rooms"]}, "No column 'rooms' for the inputs"),
        ({"time": "size"}, "Expected dates in the time column 'size'"),
        ({"task": "ranking"}, "No checks for task 'ranking'"),
        ({"model": lambda frame: frame["rooms"]}, "stopped with KeyError"),
        ({"model": 5}, "Expected a fitted model with predict, a function"),
        ({"model": [1.0, 2.0]}, "Expected one prediction per row: 1000 rows"),
    ],
)
def test_wrong_inputs_say_what_to_do(change, message, test):
    options = {"model": truth, "data": test, "target": "price", **change}
    with pytest.raises(ValueError, match=message):
        checks.check_model(**options)


def test_models_trained_on_arrays_need_the_right_columns(train, test):
    names = ["size", "age"]
    fitted = linear_model.LinearRegression().fit(
        train[names].to_numpy(), train["price"]
    )
    with pytest.raises(ValueError, match=r"expects 2 inputs.*inputs=\["):
        checks.check_model(fitted, test, "price")
    passes(fitted, test, "baseline", inputs=names)


def test_class_labels_survive_a_text_file(train, test, tmp_path):
    fitted = linear_model.LogisticRegression().fit(
        train[["size"]], train["sold"]
    )
    words = test.assign(sold=test["sold"].map({True: "True", False: "False"}))
    first = passes(fitted, test, "baseline", "sold")
    assert passes(fitted, words, "baseline", "sold") == first
    with pytest.raises(ValueError, match="doesn't know the classes"):
        checks.check_model(fitted, test.assign(sold="maybe"), "sold")
    del tmp_path


def test_cluster_errors_match_the_textbook_formula():
    """Compares with a plain loop over the clusters."""
    random = np.random.default_rng(0)
    codes = random.integers(0, 9, 200)
    values = random.normal(size=200) + codes
    found = _evidence.mean(values, [codes])
    total = 0
    for code in range(9):
        total += (values[codes == code] - values.mean()).sum() ** 2
    assert found.error == pytest.approx(np.sqrt(total * 9 / 8) / 200)
    # Without groups it is the usual standard error.
    usual = _evidence.mean(values)
    assert usual.error == pytest.approx(values.std(ddof=1) / np.sqrt(200))
    marked = codes < 4
    gap = _evidence.difference(values, marked, ())
    parts = [values[marked], values[~marked]]
    error = np.sqrt(sum(item.var() / len(item) for item in parts) * 200 / 199)
    assert gap.value == pytest.approx(parts[0].mean() - parts[1].mean())
    assert gap.error == pytest.approx(error)


def test_clean_data_raise_no_warnings(model, test):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        checks.check_model(model, test[:200], "price", time="day")
