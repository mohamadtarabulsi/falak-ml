# Release notes

## Unreleased

- `falak-ml yourfile.csv` and `falak-ml explore` say "Don't rely on it yet" if
  the best of the columns they tried can be that much better than a guess by
  luck. `TablePredictor.beats_guess` takes the number of columns as `tried`.
- Both commands count how many of the rare answers a model names, such as fraud
  in 1 of 200 rows, and no longer round 99.5% of the rows up to 100%. With
  fewer than ten such rows, the report says that they are too few.
- A file with several tables below each other, or with a title above the column
  names, is named as such. Before, its second table became rows of the first
  one. This holds for every command and for `forecast.read_data`.
- Table predictions take a number such as -999 or 999999 in the column to
  predict for a missing answer, if several rows hold it and it is far from all
  others. The report names it.
- The report of a table says if the answer is a sum or a product of other
  columns, such as total = parts + labor. Before, it only praised the model.
- An answer that is y or n in some rows and yes or no in others counts as yes or
  no, even if a third answer such as maybe is there too.
- `TablePredictor.predict` and `falak-ml table --new` warn if most new cells of
  a column hold a word that no training row had, or text where the training rows
  have numbers. Before, they answered as if nothing was wrong.
- If an effect needs to know which of two words means that a row was treated, the
  message names both. Before, it could suggest the wrong one, such as
  `treated='no email'`.
- The report of `falak-ml time-to-event` names columns that may only have been
  filled in afterwards, as `falak-ml table` does. Before, it said nothing about
  a column that agreed with the answer in 97% of the rows.
- `falak-ml yourfile.csv` stops at a total or a change in how dates are written,
  and names the row. Before, it took such a sales file for a table without
  dates. With fewer rows than tests it says that there are too few.
- The local forecast server reads the rest of a request that it refuses, so
  that the reason also arrives on Windows.

## 0.10.0

- [Say what you want to know](docs/your-words.md): `falak-ml customers.csv "who
  will leave?"` finds the column that you mean, or the command that answers. A
  small language model reads the question on your computer. Install it with
  `falak-ml[forecast,words]`. In 256 questions about public tables that it had
  never seen, the right column was among the three it trains in 88%.
- `forecast.clean_data` and `falak-ml yourfile.csv` ask about a last value that
  is far below all earlier ones, such as a week with two days of sales.
- Table predictions ask about a text that almost tells the answer, such as a
  note on why a customer left, and give the score without it.
- [Equal rows](docs/tables.md#equal-rows-and-rows-about-the-same-customer) stay
  on one side of each test of a table, and the report counts them. A file that
  was joined twice made random answers look predictable. If a table has several
  rows per customer, the report says how much worse a new customer is predicted.
- `falak-ml explore --columns` trains the columns that you name. If no column
  can be learned, the error says why for each.
- `falak-ml yourfile.csv` and `falak-ml explore` keep their time limit on files
  with hundreds of thousands of rows. They read enough rows to choose the
  question, learn from as many as the time allows and say how many that were.
  Equal texts are read only once everywhere.
- Parquet files with photos or categories no longer end those two commands with
  "can't decode byte" or "Unordered Categoricals".
- A column such as `hour_of_day` or `days_since_order` isn't taken for the date
  of each row any more.
- `falak-ml yourfile.csv` no longer ends with an error for a table with one row
  per case that has a year beside a month. 0.9.0 took the two for one column.
- Tables with whole numbers of 20 digits or more, such as account numbers or
  amounts of a cryptocurrency, can be read. They ended `falak-ml yourfile.csv`
  and `TablePredictor` with "Integer out of range".
- If reading long texts takes all of the time, `falak-ml yourfile.csv` and
  `TablePredictor` still train one linear model and one of boosted trees. Before,
  a short `--minutes` or `time_limit` could end without any model.
- Parquet and JSON files with lists in their cells no longer end with
  "unhashable type" or take hours. `read_data` turns the lists into tuples.
- New rows can write yes and no in another way than the training table, such as
  1, t or yes instead of True. `TablePredictor`, `SurvivalPredictor` and
  `UpliftPredictor` took those for an unknown word and predicted wrongly.
- A column called `delivery month` keeps its values beside a date column called
  `delivery`. Before, the month of that date replaced them without a word. The
  same goes for `days`, `day`, `weekday`, `hour` and `words`.
- `forecast.predict`, `run` and `backtest` name `forecast.Predictor` when they
  refuse series that start on different dates.
- [Published data](docs/published-data.md) no longer points to ALFRED, whose
  terms don't allow use with machine learning.
- A test on past dates refuses an input whose first value came later than the
  date of the forecast. Before, the first value stood in for the blanks before
  it, which that forecast could not know.
- [Known forecasting mistakes](docs/gaps.md#we-test-for-these-known-forecasting-mistakes):
  tests repeat six bug reports of MLForecast, Darts and StatsForecast.

## 0.9.0

- [`falak-ml yourfile.csv`](docs/start.md) asks nothing any more. It answers the
  likeliest question right away and offers the others afterwards. `--ask` shows
  the questions first, as before, and `--minutes` limits the time.
- [Every column](docs/every-column.md): for a table with one row per customer,
  order or machine, it tries each column with a quick model, trains the three
  likeliest ones fully and shows how far off each one was beside a simple guess.
  `falak-ml explore` and `tables.try_columns` do this on their own.
- `falak-ml table` takes `--minutes`, too. `TablePredictor` has `beats_guess()`
  and `doubts()`.
- A table with codes such as `023e7987739980d2` no longer ends the program.
  pandas reads them as a number with a huge exponent and crashes.
- Training on several computers no longer fails now and then after one of them
  stopped. The model that was cut off could close the connections of the next
  try.

## 0.8.1

- `TablePredictor` predicts again with your own random forest or extra trees
  behind a step that returns a sparse table, such as a one-hot encoder. In 0.8.0
  it stopped with an error. Saved models of this kind work without a new fit.

## 0.8.0

- [One command for any table](docs/start.md): `falak-ml yourfile.csv` works out
  what the table can answer and lets you pick, or press Enter. It then cleans,
  trains, tests, explains and saves by itself. It also opens [saved
  models](docs/saved-models.md).
  It picks the question an expert would pick on 52 of 58 tables that no rule was
  written for, and on 116 of the 123 that we looked at.
  Blank cells in ordinary columns no longer come before the main question.
  For a prediction it [shows its three best
  guesses](docs/start.md#pick-the-column-to-predict) at the column you mean.
- [`falak-ml auto`](docs/auto.md#change-one-choice) also trains a new neural
  network if a table has 40,000 rows or more and PyTorch is installed.
- [Every decision with its reason](docs/start.md#see-why-it-chose-what-it-chose):
  results hold `decisions.csv`, which lists what was chosen, by whom, why, and
  what else fitted.
- [Skill or luck](docs/check-strategy.md): `falak-ml check-strategy` judges
  trades, daily results or the value of an account after everything you tried.
- [Honest chances](docs/check-chances.md): `falak-ml check-chances` compares
  prices of prediction markets, scores or forecasts with what happened.
- [Price risk](docs/price-risk.md): `falak-ml price-risk` tells how rough a price
  is, how much it loses on bad days and how often that was right before. It also
  names its calm and rough phases.
- [Chance to end above a price](docs/level-chance.md): `falak-ml level-chance`
  answers it, tests the same question on the past, and compares a contract that
  pays on it with its price and fee.
- [Prices that move together](docs/prices-together.md): `falak-ml together` tests
  every pair for a gap that closes again, and tells how much one force moves
  them all.
- [Option chains](docs/option-chains.md): `falak-ml options` reads volatility,
  Greeks, expected moves and quotes that contradict each other from the prices
  of any vendor. It uses our library Falak Options.
- [Order books](docs/order-books.md): `falak-ml order-book` measures the spread
  and the pressure, tests if they tell the next move, and compares that with what
  it costs to trade.
- [Table predictions](docs/tables.md#inputs-that-are-known-too-late) question
  inputs that may only be filled in after the answer, and show the score without
  them. With `time`, they leave out [inputs that stopped
  helping](docs/tables.md#inputs-that-stopped-helping). Answers such as yes, Yes
  and Y count as one.
- New commands: `clean` repairs a table and lists the changes, `unusual` finds
  [odd days or rows](docs/unusual.md), `use` predicts new rows with a saved
  model, and `find` turns a description into the right command or guide.
- [Claude and ChatGPT](docs/assistant.md) can now ask all the questions of the
  command line, with `list_questions` and `answer_question`.
- [Forecasts compared with AutoGluon](docs/forecast-benchmark.md) in 43 public
  tasks, with every result.
- `StaggeredPredictor.fit_quantiles` no longer stops when one series has too few
  rows for a test. That series gets [a forecast without a
  test](docs/staggered-predictor.md) and a warning. The error of
  `Predictor.fit_quantiles` now names the short series and `min_history`.
- TimesFM 3 now asks for acknowledge_license=True for a local folder too, as it
  did for the download, because Google's license covers local copies. The
  TimesFM 3 and TiRex guides say who may use the weights and which model to take
  for commercial work.
- The Toto 1, PatchTST-FM, density ratio and transfer interval modules now
  credit Datadog, IBM and MLForecast in the file, in THIRD_PARTY_NOTICES.md and,
  for the first three, in the guide.
- Corrected the license, the copyright year or the statement of changes in 19
  files with adapted code. The release check now fails if a header has such a
  mistake.
- Corrected line links and descriptions of changes in THIRD_PARTY_NOTICES.md.
  The guides now say which kinds of interpolation resample offers and that a
  training budget draws rows from the whole history.
- Polars forecasts no longer depend on the order of the rows. With
  scale="standard" or Box-Cox, sorted and shuffled copies of the same table
  could give LightGBM different splits and different forecasts.
- fit_polars, polars_run, polars_cv, tune_polars, predict and the other Polars
  functions now accept a pandas DataFrame directly. If dates sit in the index, a
  column mixes types or dates are periods, the message says what to write.
- date_features and time_features now take month_start, month_end,
  quarter_start, quarter_end, year_start, year_end and days_in_month, also under
  the pandas names such as is_month_end. An unknown name lists the valid ones
  and says how to add your own function of the date as a known column.
- The Polars functions now warn once when a series is too short, or published
  too late, to give a training row. The warning counts these series and names
  the first five. Forecasts do not change.
- Three error messages now name the next step: text columns point to
  categorical, metric="mape" or "rmse" in boosted cross-validation points to
  series_metric, and models without names get an example of the mapping.
- An unknown name in forecast.model now gives one short line with the closest
  Falak call. Names from Darts, StatsForecast, MLForecast, NeuralForecast and
  AutoGluon lead to the right one.
- When a local model cannot fit one series, the message now names that series
  and points to forecast.local_fallback where it helps. local_fallback now also
  covers models that find no usable fit.
- Option names of other libraries, such as season_length, K or p, now get an
  error that names the Falak option. Passing lags=12 or negative lags to
  regression now shows what to write instead.
- state_space_arima and sarimax accept a list of lags, for example order=([1,
  12], 1, 0) for last month and the same month last year.
- covariate_regression(lags=[1, 7]) now works without a covariate table. Its
  predict trains every lead on the same rows, like multi_models=True in Darts.
- The model card command now says which files the run folder must hold when the
  folder is missing.
- falak-ml forecast now names the columns it found and says which to rename to
  ds and y.
- A file at an http or https address can now be read without the cloud extra.
- clean_data and the automatic report now point out a single value that is more
  than 4 times any other value of its series. Nothing is changed.
- write_excel no longer stops when some series have no value on the past dates.
- Automatic mode now gives a range on short histories when the table has 50
  series or more. The report says on how many errors a range rests when they
  come from a single past date.
- `auto_mfles` fits several seasons much better: the number of harmonics follows
  the length of each period, and the level waits until the seasons are fitted.
  The mean scaled error on half-hourly electricity demand falls from 1.01 to
  0.29. `mfles` has a new setting `level_after` and accepts
  `fourier_order=None`, and saved models keep their forecasts.
- `auto_mfles` compares better settings. On M4 series that weren't used to
  choose them, its error falls by 22% on yearly, 4 to 6% on quarterly, 3% on
  monthly and 7 to 10% on daily data. It is now below AutoMFLES of StatsForecast
  at every frequency. The new setting `segment` of `mfles` is the fewest values
  on each side of a trend break.
- `auto_arima` and its quantile and sample versions now fit 18 common models to
  the whole history and keep the one with the lowest AICc. On 200 random M4
  series the mean scaled error falls from 1.02 to 0.86 for monthly data and from
  1.09 to 1.07 for quarterly data. Set `validation` to choose on reserved
  observations as before; saved models keep their forecasts.
- `forecast.transform` accepts `scale="mean_abs"`, which divides each series by
  its mean absolute value and keeps zero at zero. An unknown scale now lists the
  accepted names.
- `forecast.masked_tabular` now gives the model the last value before each
  forecast starts, which cut the MASE by 12 to 24% on daily, weekly and monthly
  M4 series. Forecasts of new fits change. Pass `latest=False` for the old
  columns; saved models forecast as before.
- `forecast.quantile_regression` accepts `strategy="masked"`: each quantile
  trains like `masked_tabular`, on one row per past date for any number of
  leads. This keeps training small for long horizons.
- Chronos functions now say which name to use for AutoGluon's copies, such as
  `autogluon/chronos-2`, and list the supported names for any other unknown one.
- `forecast.intermittent_quantiles("zero")` gives a range around a forecast of
  no demand, based on past sales. An unknown method now lists the ones that
  work.
- `forecast.neural` now names the likelihood or the linear model when dropout
  cannot be used with it.
- A `Predictor` now names the model that cannot use `sample_weight` or
  `known_by_horizon`, and the model that cannot be saved with `data_only=True`,
  and says what to do instead.
- prophet_samples no longer starts a new Python process for every forecast
  window, so backtests with Prophet paths are several times faster. The same
  seed gives the same paths as before, and your own NumPy random numbers stay
  untouched.
- Prophet with country= or holidays= now stops with a clear message when the
  dates have a time zone other than UTC, because Falak reads them in UTC and
  holidays could land on the wrong day. The message says how to remove the zone.
- forecast.harmonic and fit_harmonic now try up to 10 frequencies per cycle
  instead of 3, which lowers the error on hourly and half-hourly data with sharp
  peaks. Pass max_harmonics=3 for the old behaviour. Saved predictors keep their
  setting.
- forecast.tbats and forecast.bats now ignore known inputs instead of stopping
  the whole comparison, so you can compare them with Prophet on a table with
  prices or promotions. forecast.adjust_covariates(forecast.tbats(...)) adds the
  inputs.
- Two Prophet errors now say what to do: how to write a custom cycle, and which
  column logistic growth needs.
- forecast.tbats now uses the much faster engine of StatsForecast when that extra
  is installed and all periods are whole numbers. engine="tbats" keeps the
  earlier forecasts, and saved models keep their engine.
- The guide to Prophet, BATS and TBATS now points to the pages about ranges,
  inputs, uneven dates and missing days. The promotion example in the StatsForecast guide runs as
  written.
- The N4SID guide shows how to fit each series on its own with run_independent
  and which settings match Darts' KalmanForecaster.
- A new guide, docs/from-darts.md, names the Falak call for each of the 64 model
  classes of Darts 0.48.1 and for its common options.
- A new guide, docs/from-mlforecast.md, names the Falak call for each class, lag
  transform, target transform and common option of MLForecast 1.1.0.
- A new guide, docs/from-autogluon.md, names the Falak call for every time
  series model, ensemble and preset of AutoGluon 1.6.4, for the common arguments
  and methods, and for the basics of TabularPredictor.
- `forecast.stack` and the ridge layer of `layered_ensemble` now divide every
  series by its own past size before the regression and multiply the correction
  back. Large series no longer decide the correction of small ones, and models
  saved earlier forecast as before.
- `CatBoostRegressor`, `CatBoostClassifier` and other models that scikit-learn
  can clone now work in every recipe that takes an estimator, including
  `regression`, `stack`, `masked_tabular`, `direction_model` and `hurdle_model`.
  The guide on global models shows how to use LightGBM, XGBoost or CatBoost.
- `fit_boosted_regression`, `fit_boosted_cv` and `fit_polars_boosted_cv` have a
  new argument `params` for any training parameter of the engine, for example
  `{"num_leaves": 63, "min_data_in_leaf": 20}`. Names that Falak controls, such
  as the objective or the number of rounds, raise an error that says what to use
  instead.
- `boosted_joint`, `boosted_quantiles` and `boosted_samples` accept the same
  `params`, and their files keep them.
- `fit_boosted_regression(validation_size=0)` trains exactly `rounds` trees on
  all rows, native categories included, instead of holding back the newest
  dates.
- Predictors saved by 0.6.0 with `local_fallback` around `auto_theta` or
  `auto_ets` open again.
- Theta and FourTheta models now use the first and last half cycle when they
  estimate the season, which helps most with short histories. `legacy=True`
  keeps the forecasts of version 0.7, and saved predictors load with it by
  themselves.
- `forecast.model("theta")` now fits its smoothing rate and looks for a season
  of up to 24 values, or uses the `period` you give it. `alpha` alone still
  gives the model of version 0.7, for example `alpha=0.3`.
- `fft` with `required_matches="auto"` now also finds daily, weekly and yearly
  cycles on grids such as 2h, 15min or 2D. Before, it silently did nothing
  there. `legacy=True` keeps the forecasts of version 0.7.
- `auto_theta`, `fit_theta` and the theta member of `Predictor` now find a clear
  season in two or three cycles, for example in two years of monthly data.
  `legacy=True` keeps the test of version 0.7.
- Forecasts with scikit-learn's boosted trees no longer wait for other programs
  on a busy computer. On four processors with 30 programs waiting, one took 116
  s before and 0.09 s now, with the same numbers.
- Tables of up to 20,000 values are trained on one thread with scikit-learn
  versions before 1.10 too, which saves minutes on a busy computer.
- `check_model` loads the tasks survival, recommend, groups and effects by
  itself and names the predictor each one needs.
- Opening a file saved by a later version now says which version it needs.
- Importing a part of Falak ML without pandas now gives the install command.
- `StaggeredPredictor` files ranked by `mase` or `rmsse` open again, also those
  saved earlier.
- `Predictor` with `freq=1` and `mase` or `rmsse` can show its leaderboard,
  evaluate, and be saved and opened again.
- `evaluate`, `evaluate_quantiles`, `evaluate_intervals` and
  `feature_importance` now score the rows that have an outcome and warn how many
  were left out.
- The error for a short history now names a number of windows or a `min_history`
  that works, calibration windows included.
- One short series no longer leaves a preset with the last value only. Without
  `windows`, `fit` uses one or two past dates if that keeps more models, and a
  warning says so.
- `feature_importance` reports 0 at once for inputs that no model reads.
- With a time limit, presets start with the quick models, and a warning names
  the models that were not tried.
- `StaggeredPredictor` shares its `time_limit` between the end dates instead of
  giving each one the whole limit.
- `gru`, `lstm` and `rnn` networks now add a linear map of the past values. On
  hourly data `rnn` and `lstm` have less error. On monthly and quarterly data
  `gru` is about the same as before. Saved models keep their network;
  `linear_skip=False` trains the old one.
- New rows may write their dates in another style than the known table, such as
  `10.12.2025` beside real dates.
- Tables that were pasted twice are noticed also when they hold lists or no
  order numbers.
- Predictions for a spreadsheet leave out a total with any usual word in seven
  languages, also with a note below it. A company called Total stays, and so
  does a real last row whose number happens to be the sum of the others.
- A note asks about numbers such as `1.250 kg`, which can mean one or a
  thousand, and about another currency in the new rows.
- Each of several long answers has its own column with its chance in
  `predictions.csv`.
- Numbers such as `72 °C`, `80 km/h` and `1 250 kg` are read as numbers. Postal
  codes such as `811 01` stay text.
- Falak ML runs on pandas 3 as well as pandas 2, from 2.2.1, and on Python 3.15.
  A model saved with pandas 2 opens with pandas 3. If a file from pandas 3 can't
  be opened with pandas 2, the error names the versions that open it. The extras
  `statsforecast`, `toto` and `spark` still install pandas 2.
- With pandas 3, editing a table after `fit_polars` no longer changes the
  forecasts of the model.
- Automatic mode forecasts new opening days right up to a year after a shop
  began to open on them. Until now, a shop that opened on Sundays 14 weeks ago
  got Sunday forecasts up to 80% too high.
- With pandas 3, a table with day-first dates no longer reads `2025-12-10` in
  new rows as October 12.
- When days are added up to weeks or longer periods, the last period of a series
  that ends a few days before the others is left out. Its part total looked like
  a bad week and could halve the forecast.
- With a short history, automatic forecasts test a promotion or another input
  known ahead on three short past periods in place of one long one. They no
  longer drop it because the best model needs more examples to notice it.
- `ets` and `auto_ets` start each season at its average over all cycles and let
  a trend change more slowly, so hourly forecasts no longer explode. A trend
  starts with the flattest of three lines and has to improve the fit more, the
  faster it changes. On M4 series that weren't used to choose this, the error of
  `auto_ets` falls by 18% on yearly, 2% on quarterly, 4 to 8% on monthly and 36
  to 39% on hourly data, and stays the same on weekly data. Models saved by
  0.7.0 forecast as before. Pass `legacy=True` for the old start.
- `auto_ets` picks a structure with multiplicative errors only if they stay
  below a quarter of the forecast. Values near zero at night no longer spoil the
  day.
- `auto_ces` and `auto_ces_samples` start from averaged seasons, search more
  steadily and no longer drift away on long histories. The error falls by 7 to
  15% on half-hourly electricity demand, by up to a third on hourly data, by
  1 to 4% on yearly to monthly data and changes by at most 2% on daily data.
  Models saved by 0.7.0 forecast as
  before. Pass `legacy=True` for the old way.
- `ets` tries again with slower changes when a multiplicative structure reaches
  zero, instead of stopping the run.
- `time_limit` in `Predictor.fit` and `tune_predictor` now plans for the whole
  fit. A model that is still running is dropped, and time is kept for
  calibration and the final fit. A warning and `failed_models()` name what was
  left out. A limit of 20 seconds took 52 before and takes 19 now. The final fit
  can still end a little late: 68 seconds with a limit of 60 on hourly data.
- A series that repeats every week exactly no longer makes the default ridge
  model explode. A past average that hardly moves counts as constant.
- The leak check compares every match with the newest targets that were out by
  then. An honest old value or average of a very smooth series no longer counts
  as a leak.
- `forecast.stack` tests its corrections on earlier dates and uses them only as
  far as they lowered the error. On 200 hourly M4 series its scaled error falls
  from 1.61 to 1.16, the error of the best candidate. `fits` shows the choice,
  and `tested=False` corrects in any case.
- Known inputs need no `known_at` any more when they were planned ahead, such as
  holidays or prices. Without it they count as known before the first date of
  the table. With it, Falak still refuses inputs that came too late.
- `polars_cv`, `polars_run`, `tune_polars` and `auto_polars` no longer stop at a
  series that starts late. It stays out of the windows before it has enough
  history, and a warning names it. `fit_polars(short="skip")` does the same for
  the final fit.
- Shared fits on Ray and Spark take `short="skip"` to leave out series with too
  few rows or an early end, and name them in a warning. `as_of` defaults to the
  date after the last row.
- Input columns can hold words and blanks. Each word becomes one input, such as
  `offer=sale`, and a blank in a past row takes the value before it, with a
  warning. Blanks in the plan still stop the forecast.
- `TablePredictor` takes `sample_weight`, your own function as `metric` and
  `fit(keep="all")`. `evaluate(data)` and `leaderboard(data)` score new rows,
  and `predict(data, model=...)` uses one model. AutoGluon's names for
  arguments, methods and presets now give an error that says what to write
  instead, here and in `Predictor`.
- Without inputs known ahead, the pooled models of the presets learn the change
  since the last season and read values from the same time a week or a year ago.
  Boosted trees follow the metric that ranks them. Compared with 0.7.0, the mean
  scaled error of `high_quality` falls from 1.21 to 1.17 on daily, 2.48 to 2.06
  on weekly and 1.15 to 0.89 on hourly M4 series. On daily cash withdrawals it
  stays about the same. `best` changes little, because it mostly follows its
  pretrained model.
  The longer history costs time: a fit on daily series takes 1.2 to 1.4 times as
  long.
- `high_quality` can use a pretrained model: `fit(history,
  preset="high_quality", pretrained=True)` adds Chronos-3 small, with the
  `chronos` extra and a download of 311 MB. It is the same as
  `preset="pretrained_ensemble"`. Without the option nothing is downloaded.
- For weekly data without known inputs, `high_quality`, `best_quality`,
  `pretrained_ensemble` and `best` also try two tree models that know the time
  of the year. On weekly cash withdrawals the error fell by 3 to 8% on three of
  four past dates and rose by 5% on the fourth. Other weekly data changed by
  less than 2%.
- `auto_quantiles` and `Predictor.fit_quantiles` compare a third kind of boosted
  trees, the masked model, which sees the known inputs of each date next to the
  latest values. It can be saved with `data_only=True`, takes series that start
  on different dates and reads at most `max_samples` rows.
- Rows without an answer no longer stop [table predictions](docs/tables.md) or
  count as a class of their own. `TablePredictor.fit` leaves them out and says
  how many. `falak-ml table` predicts them if there is no `--new`.
- `falak-ml table` no longer calls a model better than a guess when the gain is
  within what chance does. It now asks for 1.65 standard errors instead of one.
- [Ad spend](docs/marketing-spend.md) also considers curves that rise steeply
  with the first bit of spend. For such channels, 87% of the ranges now hold the
  true return in our simulations. It was 38%. Most ranges are wider than before.
- [Recommendations](docs/recommend.md) show items a customer already bought if
  most of the latest purchases are such items. The report says which it is.
  Decide it with `repeat=True` or `repeat=False`.
- The guides install from PyPI, and say [where to get the files they
  read](docs/install.md#files-that-the-guides-read).
- `fit_polars`, `polars_cv` and the other Polars functions train faster with less
  memory. On 1,000 series of 1,000 days, 14 direct ridge models take 1.5 s and
  200 MiB instead of 3.3 s and 536 MiB. The forecasts are the same.
- `tune_distributed_frame` and `distributed_model` start each LightGBM training
  on Dask 0.2 s sooner. A search of four settings on two workers takes 4.4 s
  instead of 6.0 s.
- `TablePredictor` predicts several times faster with `fast` and `balanced`, at
  about the same error. One model per kind learns from every row instead of
  averaging five folds, and each saves part of its `time_limit` for that. Trees
  use every processor, and dates and names are read faster. Forests have 100
  trees instead of 300, and the mix leaves out slow models that lower the error
  by less than 0.1%.
- `patchtstfm_model` returns the median instead of the mean, and both PatchTST-FM
  functions average the forecasts from the whole history, its last 512 rows and
  its last 256 rows. The absolute error falls by 2% to 8% on seven public
  datasets. `point="mean"` and `average=False` give the forecasts of before.
- PatchTST-FM no longer pulls a forecast back to the old level [after a sudden
  jump](docs/patchtstfm.md#after-a-sudden-jump). On 139 daily series the error
  in the months after a jump falls by about half.
- The guide to TiDE has [settings for many hourly
  series](docs/neural-dense.md#settings-for-many-hourly-series). On 207 hourly M4
  series they lower the scaled error from 0.96 to 0.74.

## 0.7.0

### New

- [Forecast a spreadsheet with one command](docs/auto.md): `falak-ml auto
  sales.csv --horizon "4 weeks"`, or `forecast.auto` in Python. It finds the
  columns, repairs the rows, tests the models on past dates and gives the reason
  for every choice. While it runs, it names each model it tested and the time.
  [`advanced`](docs/advanced.md) leaves every choice to you.
- [Judge data before training](docs/can-it-be-predicted.md) with
  `forecast.can_predict` or `falak-ml can-predict`: how much a forecast can gain
  over repeating old values, which series are noise, and how long training takes.
- Ask [what happens if an input changes](docs/what-if.md) with
  `forecast.what_if`, and [why a forecast changed](docs/why-it-changed.md) with
  `forecast.explain_change`. Its reasons add up to the change.
- Write a forecast, its history and its accuracy into an
  [Excel workbook with charts](docs/excel-report.md) with
  `forecast.write_excel`.
- [Predict when something happens](docs/survival.md), such as a cancellation or
  a failure, with `survival.SurvivalPredictor` or `falak-ml time-to-event`. It
  learns from rows in which it hasn't happened yet, compares Cox, Weibull,
  log-normal, random forest and boosted models with one curve for everyone and
  warns about columns filled in afterwards. `CausePredictor` handles several
  causes.
- Find out [what an action changed](docs/effects.md) with
  `effects.EffectEstimator` or `falak-ml effect`, [whom to
  treat](docs/whom-to-treat.md) with `effects.UpliftPredictor`, [what changed in
  one store or region](docs/test-by-region.md) with `effects.event_effect`, which
  regions to pick for a test with `effects.plan_region_test`, and [what each ad
  channel brought](docs/marketing-spend.md) with `effects.spend_effect`. Every
  answer has a range, checks on made-up treatments or events, and a list of what
  could make it wrong.
- [Find groups](docs/groups.md) of customers, products or stores that behave
  alike with `groups.GroupFinder` or `falak-ml groups`. It compares several
  methods and numbers of groups on rows they haven't seen, says what sets each
  group apart, and says so if there are no real groups. Groups can be used in
  `Predictor` and `TablePredictor`.
- [Recommend what each customer should see next](docs/recommend.md) with
  `recommend.Recommender` or `falak-ml recommend`. It tests up to 14 methods on
  later events and gives a reason for each item.
- [Build your own recommendation algorithm](docs/build-your-own-algorithm.md)
  with `recommend.Pipeline` from candidates, filters, a score and rules, and
  test it against Falak's default with `recommend.compare`.
- [Compare past forecasts with what happened](docs/check-forecasts.md), from any
  tool or person, with `forecast.check_forecasts` or `falak-ml
  check-forecasts`: how far off they were, whether repeating old values would
  have done better, and what looks too good to be true.
- [Check a finished model](docs/check-a-model.md) without training it, with
  `checks.check_model` or `falak-ml check-model`. Pick checks by name, such as
  inputs that give the answer away or groups where it fails, and add your own
  with `checks.register`. It also covers models of when something happens,
  recommendations, whom to treat and groups.
- [Decide what to order](docs/order-plan.md) with `forecast.order_plan` or
  `falak-ml order-plan`: how many units of each item, when, and the chance of
  running out, within packs, minimum orders, shelf life and a shared budget. A
  replay on past dates compares the plan with a simple rule.
- [Forecast products without any sales yet](docs/new-products.md) with
  `forecast.forecast_new_items`. It learns from earlier launches and moves to
  the product's own sales as they come in.
- [Ranges that correct themselves](docs/ranges-that-adapt.md): the ranges of a
  `LivePredictor` widen after misses and narrow after hits, by series and by
  days ahead. `OnlineACI` no longer stops at 0% or 100% inside.
- [Try a new model beside the live one](docs/model-trial.md) with
  `forecast.ModelTrial`. It logs both forecasts before the outcomes arrive and
  says switch, keep or wait. The answer holds however often you look. `falak-ml
  model-trial` does the same with a file of past forecasts.
- [Forecast when an input is missing](docs/missing-inputs.md) with
  `Predictor(missing_inputs="fallback")`. It keeps a second model without the
  fragile inputs and uses it only for rows that lack one. `fallback_report`
  shows what that costs, and errors about missing inputs name the rows.
- [Log manual changes to forecasts](docs/adjustments.md) with
  `forecast.AdjustmentLog`, and see by person, reason, size and direction whether
  they helped.
- Use [photos, documents and long texts](docs/photos-and-documents.md) as columns
  of a table. `TablePredictor` recognizes file names, reads them with a pretrained
  model you can choose from `tables.media_models()`, keeps copies of a file on
  one side of each test and drops columns that don't help. `falak-ml table`
  trains and predicts from files. Fit predictors saved with 0.6.0 again.
- [Test your own features for later data](docs/input-leaks.md) with
  `forecast.check_features`. It changes the future, computes the features again
  and lists each one that moved.
- `falak-ml serve` lets Claude, the ChatGPT desktop app, Codex and other
  programs that speak the Model Context Protocol look at a table, judge whether
  it can be forecast, forecast it, predict a column, check past forecasts and
  explain a saved result. It works on this computer, only in the folders you
  allow, never replaces a file and sends nothing. There is an extension for
  Claude Desktop and a plugin for Claude Code.
- Keep [every version of a corrected figure](docs/published-data.md). Past
  forecasts use the version that was public on their day, for sales and for
  inputs such as weather forecasts.

### More accurate

- The linear model of `TablePredictor` no longer bends the effect of counts and
  other numbers with a common lowest value.
- Ranges of recursive quantile regressions no longer stop at the outer fitted
  quantiles, so an 80% range keeps its width at later steps. On a process with
  a known answer it now holds 79% instead of 74%. Series that were never
  negative stay at zero or above.
- The built-in classifier of `run_classification` no longer gives a chance of
  zero to a state that then happens. On a made-up process its log loss falls
  from 4.54 to 0.94, where 0.9 is about the best possible.
- `boosted_joint`, `boosted_quantiles` and `boosted_samples` learn each series
  at its own scale. The error of their quantiles falls by 60% on 60 hourly
  series and by 5% to 18% on 80 daily ones. `scale=False` keeps the old
  behavior, and saved files load as before.
- `crps` of sample forecasts and `energy` scores use the fair formula, so a
  model is no longer punished for drawing few samples. Scores are slightly
  lower than in 0.6.0.
- `run`, `tune` and their default models take the usual season from the
  calendar, such as 12 for months and 24 for hours, instead of always 7.
- `Predictor()` without a preset knows the season of the calendar. Its error
  fell by 73% on hourly and 10% on monthly M4 data. The blend also contains the
  value one season earlier.
- `Predictor()` without a preset lets ridge and extra trees learn the change
  since the last value when past dates favor it. The error fell by 22% on
  yearly and 11% on quarterly M4 data.
- The boosted models of the quantile presets train 2 to 25 times faster with a
  slightly lower loss, so `"best"` also handles 50,000 hourly rows or the next
  288 periods. They use small trees and a sample of long tables.
- Fixed: `quantile_regression(strategy="recursive")` and `regression_backtest`
  ignored the `training_budget` of a model and learned from every row, as did
  quantile models with `sample_weight`.
- `auto_ets`, `auto_theta` and their versions with ranges take `max_history`,
  the most periods to learn from. The presets read the latest 2,500, or three
  seasonal cycles: on nine long public datasets automatic ETS trains eight
  times faster and is as accurate on average, and Theta is more accurate.
- The presets for ranges learn from short histories:
  `fit_quantiles(preset="best")` shortens its lags to what 30 months leave for
  a forecast of 12, and leaves out models without a row to learn from. Before,
  it stopped with an error.
- `StaggeredPredictor.fit_quantiles` compares models of ranges for series that
  end on different dates. Each series is forecast from its own last value.
- `Predictor(sample_weight=...)` trains the Poisson, hurdle and negative
  binomial models with weights. An error names each candidate that takes none.
- `fit_quantiles` applies `sample_weight` and `known_by_horizon` to count
  models, including `preset="counts"`.
- Count models in `Predictor` accept series that start on different dates.
- `Predictor(known_by_horizon=...)` works with the direct and stacked Poisson,
  hurdle and negative binomial models.
- `differences="auto"` picks one first or one seasonal difference by which
  carries forward best. The scaled error fell from 1.00 to 0.94 over 21 test
  cases, and from 1.06 to 0.98 over six groups of other real series.
- Box-Cox powers are chosen between 0 and 2, and forecasts below the range of
  the power become zero instead of an error.
- `run.blend()` on Polars panels shares weights between series until each has
  shown its own. Pass `by=["unique_id", "horizon"]` for the separate weights
  that were the default before.
- Intervals of a Polars blend also learn from the scaled errors of the other
  series, so they exist after three windows and are narrower. Pass
  `by=["unique_id", "horizon"]` to use only each series' own errors.
- A store that reports a few days late no longer pulls its forecast down. Short
  gaps take the value of the same weekday before if that fits better, the last
  days of a late list of orders count as missing, and the report names the
  stores.
- Whole numbers can be predicted also when the highest one occurs once. New
  rows with `TRUE` or `ulm` are recognized as `True` and `Ulm`. Columns that
  hold lists are left out.
- Blank values in the history of a pretrained forecast get the last value or
  the one a season earlier, whichever is nearer in time. The error on hourly
  and daily data with gaps falls by about 10%.
- Toto 1 and Toto 2 read the latest 4,096 steps, the length they were trained
  for. Longer histories used to make forecasts worse.
- Toto 2 forecasts histories shorter than one patch of 32 values, and reads the
  first partial patch without padding.
- Tuning Chronos-3 with `validation_windows` now scores the forecast that you
  will use, with its repeated and mirrored readings, instead of the network's
  loss.

### Faster, in less memory

- `shap_values` and `historical_shap_values` explain tree models about four
  times faster with the same numbers.
- `regression_backtest` with `refit=False` or `refit=k` forecasts all dates
  between two fits together: 1,800 hourly dates take 0.4 instead of 18.7
  seconds.
- `auto_ets` and `auto_ets_samples` compare ten structures instead of 30, which
  is 3 to 5 times faster and more accurate on most data. `forms="all"` brings
  back the full search. Saved models keep it.
- Predictors on thousands of series check their data and predict many times
  faster: 10,000 daily series predict in 3 seconds instead of 103. Large
  predictors save in half a second instead of 37 and open in 5 instead of 14.
  They store long tables and forests as arrays, which earlier releases cannot
  open. This release opens their files.
- LightGBM, XGBoost and CatBoost read the lag table without copies. A fit on
  10,000 series needs 1.1 GiB instead of 1.8 GiB. `fit_boosted_regression` and
  `boosted_joint` train on all processors, or on GPUs with `device="cuda"` or
  `devices="all"`.
- `Predictor` and `falak-ml auto` test slow models side by side on all
  processors: 39 seconds instead of 130 for a small sales file, with the same
  report. Models of single series, such as ETS and Theta, share the processors
  too.
- `neural(devices="all")` trains one network on every NVIDIA GPU of a computer,
  `hub_model(devices="all")` splits the series over them, and
  `neural(mixed_precision=True)` trains wide networks in 16 bits. Tested with
  several processes on processors, not yet on GPUs.
- New guide: [Train faster and in less memory](docs/speed-and-memory.md).
  `benchmarks/speed_memory.py` measures time and memory of Falak ML, MLForecast
  and Darts.
- Scaling a panel with `fit_component_transform` is about 35 times faster when
  its series are released on the same days.
- `Components.map` runs NumPy functions such as `np.log` on all values at once.
- Rolling and expanding `std`, `var`, `skew`, `kurtosis`, `median` and
  `quantile` no longer slow down with the length of the window.
- Target transforms fit about twice as fast on panels of thousands of series.
- Blending many series is about ten times faster with the same weights when they
  are ranked by MAE, RMSE or sMAPE without lead weights.
- Forecasts stay fast while other programs use the processor (39 to 9 seconds
  in one test).
- Recipes for the same pretrained model share one copy of its weights, so a
  point and a quantile recipe need the memory of one.
- Toto 1 forecasts many series in one batch instead of one after another.
- Long Toto 1 forecasts keep what they computed for earlier steps, with the
  same numbers.
- Chronos-T5 draws its sample paths in small groups, so many series no longer
  fill the memory.
- Chronos and Toto recipes for the same weights share one copy in memory.
- Fits with `fitted=True` and differences or scales are 2 to 9 times faster in
  pandas and up to 3 times in Polars, with the same numbers.
- `from falak_ml import forecast` takes 0.06 s instead of 2.2 s. Pandas, SciPy,
  scikit-learn and the parts of the package load when a script first uses them.

### Automatic mode

- Automatic mode adds up columns such as `Paid`, `Spent` or `Total` when a date
  has several rows. It used to average them. It no longer takes invoice and
  order numbers for amounts.
- Automatic mode forecasts how many rows a period has if a list holds no
  amounts, such as visits or support tickets. Pass `target="rows"` to ask for it.
- Automatic mode reads numbers and dates from ordinary Excel files, leaves out
  blank rows and weekdays on which a store is closed (`skip_closed` in the
  settings), names the row of a total, says how to turn a table with one column
  per month around, and never writes over an existing result.
- `progress` of automatic mode also takes a function, `MediaSettings(only_in=)`
  limits the folders that photos and documents are read from, and
  `TablePredictor.importance` works for tables with a time column.
- Automatic mode reads numbered machines and stores, blank store names, and
  headers below several rows of titles. Settings that were saved earlier still
  work after a store opens or takes a long break, and a setting of the wrong
  kind is explained before any work starts.
- A horizon such as `1 month`, `1 quarter` or `1 year` ends on the right day,
  counted from the last date of the table, also when saved settings are used
  again. `30 rows` and `30 periods` work, too.
- Closed hours are left out like closed weekdays. If a shop began to open on
  another weekday, only the rows since then are used. Shops that open on a few
  weekdays only get a forecast.
- A promotion that is marked on some days only is used, and a blank counts as
  no. A gap in a plan is named with its store and date.
- `empty=0` works without `combine`, and the report suggests it for lists that
  hold only days with a sale.
- Rows without a store or with a date many years off are left out with a note.
  Missing weeks and months stay missing when dates lie off the calendar.
- Column names may be numbers, and a new store without any sale is left out
  with a note.
- Reports say "last week" or "last year", say when the plain average of the
  past does as well, and say which days a week or month stands for.
- Saved settings can be repeated for another horizon. The past dates to test on
  are then chosen again. Missing columns are named, and settings such as
  `freq="weekly"` or `horizon="4 weeks"` work.
- A blank promotion counts as none also when rows are added up or `empty=0`.
- Words that differ only in capitals or spaces count as one in the inputs of a
  forecast. A word in the plan that the past never had is named.
- Weekdays that open every year, such as Sundays before Christmas, no longer
  shorten the history. If a shop began to open on such days more than 12 weeks
  ago, their forecasts can still be too high.

### Files and tables

- `TablePredictor(preset="best")` reads up to 10,000 rows without a graphics
  card (1,000 before) and adds the pretrained TabICL v2. With a time limit,
  each pretrained model reads as many rows as fit.
- `time_limit` of `TablePredictor` and `SurvivalPredictor` now covers all of
  training. Boosted trees stop in time and take larger steps if there is time
  for only a few, and models that would run late are left out with a reason in
  `report()`.
- LightGBM, CatBoost and XGBoost choose their number of trees on held-out rows
  and are scored with the number that suits the other folds. They replace
  scikit-learn's boosted trees where installed.
- Columns with more than 250 different names, such as job titles, are also
  compared by their spelling.
- With more than 10 classes, LightGBM tries random splits and CatBoost comes
  last, so many-class tables get further in the same time.
- [Results on 24 public tables](docs/tables-benchmark.md) beside AutoGluon, and
  `benchmarks/tables_vs_autogluon.py` to repeat them.
- [Tell an empty shelf from a day without demand](docs/out-of-stock.md) with
  `clean_data(stock="on_hand")`. A sold-out day no longer teaches the models
  that nobody wanted the item. Automatic mode finds the stock column by itself.
- Text files with semicolons, tabs or bars between the fields, and files that
  Excel saved in another encoding, are read without any setting.
- Dates such as `2026-01-31 11:57 UTC` are read everywhere.
- `clean_data` no longer removes equal rows from a list of single sales, where
  two customers can buy the same thing on the same day.
- `TablePredictor` and `check_model` read a column to predict that is written as
  `$1,250`. Before, only the inputs could be.
- Tables, time-to-event and `check_model` read `25/04/2025` and `1.234,50`
  correctly. The whole column decides whether the day or the month comes first
  and which sign marks decimals, and new rows are read in the same way.
- The public API has types for editors and type checkers, and [the install
  guide](docs/install.md) starts from a computer without Python.
- Tables read points between thousands (`1.250 €` beside `850 €`), in the
  columns and in the rows to predict.
- A table with two rows for one date now says which series and date, and how to
  keep one row.
- [`clean_data`](docs/cleaning.md) reads midnights in a local time zone as
  calendar days, also across a clock change.
- Tables read with pandas' `dtype_backend="pyarrow"` work in the forecast
  functions, `auto` and `can_predict`.
- Tables with a time column are tested on later rows also when the dates are
  text such as `01/05/2024`.
- Inputs such as `118.3 m2`, `80kg`, `CHF 1'250` and `₹1,250` are read as
  numbers, `10.000` as ten thousand if its column has a decimal comma, and
  words such as `unknown` among numbers as blank.
- A report says that a model beats a guess only if the gain is more than chance.
- Training on later rows works when the latest answers are all equal.
- Predicted columns come with the chance of each answer, such as `chance of
  Yes`, and with doubts such as blank inputs, new values, two currencies or
  repeated rows. Blank rows and totals are left out. No amount is negative if
  no known one is. Answers such as `45 min` are read.
- New rows may write numbers in another style than the known table, such as
  `37,6` beside `37.6`, or 15% beside 0.15.

### Checks of forecasts and models

- The rules that every forecast must keep are now tested on random tables: later
  data never changes a forecast, ranges never cross, cleaning leaves your table
  alone, and a saved model repeats its forecast.
- The shipped linear models `balanced` and `weekly` warn when the data is
  faster than daily, where they do badly.
- `leaderboard(brief=True)` shows which models are tied with the best one and
  how far off the total is.
- A check of a finished scikit-learn model reads text files with semicolons or
  tabs, like the rest of Falak.
- `check_forecasts` adds up daily actuals for weekly or monthly forecasts and
  actuals that are split further than the forecasts, with `combine`.
- Falak warns when publication times leave fewer than one in ten past dates to
  learn from, and says why.
- [Leak warnings](docs/input-leaks.md) now cover your own functions of the date,
  and also appear in `run` and `backtest`.
- `Predictor` scores whole-number steps with `mase` and `rmsse`.
- A week or month without a sale counts as zero. Days, weeks and months that the
  real values cover only in part are left out. A forecast for a week or month
  is never compared with a single day.
- `combine="last"` and `combine="first"` go by the date, not by the order of the
  rows. Names such as `Week ending` decide which days belong to a week.
- Total rows, files that were exported twice, codes such as -999 and several
  real values for one date no longer spoil the result: they are left out with a
  note, or the message says how to settle them.
- Dates such as 07/05/2026 are read the way that fits the other table. Months
  such as 202507, a year and a month in two columns, and `1.575` beside
  `31.01.2025` are read.
- With prices, the check says in money whether forecasts are too high or low.
  A forecast of the price is compared with prices, not with sales.
- Forecasters who worked on different days are ranked on the targets that they
  share. Forecasts by store against totals are refused, and forecasts labelled
  Total are compared with the sum.

### Assistant

- On Windows, `falak-ml serve` no longer leaves programs or folders behind.
- `falak-ml serve` returns the answer of a finished run on a Mac.
- The assistant reads both tables from sheets of one workbook
  (`actuals_sheet`).
- All tables in all subfolders are listed, whatever else lies there. Excel's
  lock files are not.
- Messages name sheets, columns, files and options that are near, and what to
  do next. Web addresses with spaces open, and web pages are refused.
- Files over 50 MB in tables from an assistant, hidden files, pipes and ports
  that nobody can use are refused.
- `falak-ml serve` leaves no temporary files behind when its window is closed.

### Standard forecaster and searches

- `check_inputs` no longer reports honest old values of smooth series, such as
  meter readings, as leaks.
- The leak check finds a weekly or monthly total that is dated before its week
  or month was over.
- The leak check finds a copy of the target that has some blank days, and
  accepts plans that were sometimes not kept.
- `check_inputs` lists inputs with too few rows to look for averages as `not
  checked`, the trust report names them, and the guide gives the rows needed.
- `leakage.scan` finds the next outcome when it is in other units.
- The validation guide shows how to reserve a final test period, and the
  refusal names the dates.
- `Predictor.fit` accepts candidates from `lag_regression` again on computers
  with several processors.
- `PredictorStore` says how to open a file with Python objects, and saving into
  a missing folder names the folder.
- `save` warns before it writes Python objects because a model is above the
  size limit.
- Tree models opened from a file predict about as fast as before saving: 0.06 s
  instead of 0.74 s for 2,000 series.
- The saving guide shows the faster way to open a predictor in a daily job.
- The last value model and averages of equal values are exact to the last
  digit, so direction scores are right.
- A metric function that returns another shape gets a message with the shape it
  returned.
- Running-total metrics count errors on days without weight.
- The guide shows how to treat small moves as unchanged in your own metric.
- NPTS and aggregate baselines keep the average of equal prices exact.
- `refresh_predictor` keeps short and ended series.
- `refresh_predictor` and `refit_predictor` keep the preferred model.
- `transfer`, `evaluate_panel` and `adapt_predictor` work with `mase` and
  `rmsse` for new series.
- Every predictor saved after a series joined or left can be opened.
- `refit_full` and `refit_predictor` train on series that have reached
  `min_history`.
- `update` names the series and date that stop it and says what to do. The
  guide covers late, new and corrected data.
- The guides say which models train again at each forecast and how to go on
  training with new rows.
- `on_error="skip"` skips a candidate that fails with any error.
- An error about wrong model output says what the model returned.
- `on_error="skip"` also skips candidates that return missing or infinite
  values, a wrong number of rows, or have a failing transform.
- A model without a weight that fails in calibration or its final fit no longer
  stops the run.
- If every candidate fails, the error lists all of them with their reasons.
- Model errors name the model and the validation window.
- A plain scikit-learn regressor can be passed as a candidate.
- The guide says that a forecasting function must not keep what it learned.
- `predictor_leaderboard` works on fresh data after `fit_single`.
- The guides say that the ensemble's validation score is too good and show two
  honest ways to score it.
- `predictor_leaderboard` shows the seconds each model takes to forecast new
  data.
- Chronos-3 presets name the package version they need.
- `tune_polars` and `auto_polars` accept `on_error="skip"`.
- `tune` points to `tune_predictor` when series start on different dates.
- The tuning guide gives the time that one fit per trial saves, and its risk.
- The tuning guide shows how a search can try differences of the target.

### Pretrained models

- `toto_quantiles` accepts series that start on different dates.
- `tune_portfolio` keeps the published model of a pretrained preset unless the
  blend is clearly better, like `Predictor.fit`.
- Fixed: presets picked larger pretrained models on a computer with a GPU but
  ran them on the processor.
- PatchTST-FM no longer says "incompatible weights" when the memory of a device
  runs out. The original error reaches you.
- Quantiles of the original TiRex can no longer cross.
- `hub_model("NX-AI/TiRex-2")` loads TiRex 2 by its model ID, and a request
  beyond its longest horizon names the limit.
- TimesFM 3, TiRex, T0 and PatchTST-FM forecast series with different first
  dates in one call. Each series gives the same forecast as on its own.
- TimesFM 3, TiRex, T0 and PatchTST-FM read values and inputs in any unit. Very
  large, very small or nearly constant values no longer lose digits or become
  zero.
- T0, TiRex 2 and TimesFM 3 read inputs that are known only for the past, such
  as measured traffic. A model that can't read an input now says which one it
  ignores.
- Toto models named by ID forecast series of different lengths in one call.
- Known features and cross-learning work when tuning any Chronos-3 or Chronos-2
  model named by its ID, not only `amazon/chronos-3`.
- Chronos forecasts go beyond the steps that a checkpoint predicts at once, by
  reading its own medians as further history.
- A Chronos quantile request outside the trained range lists the range of the
  checkpoint.
- `model_capabilities` reports that models with external weights work in
  `Predictor` and can be saved.
- Every Chronos fit stores its training loss per step in `falak_fit.json`.
- The Chronos guides show how to save, reload, serve and tune a model.
- Chronos and Toto read any unit and fill gaps like the other pretrained
  models.
- Chronos-2 and Chronos-3 read inputs that are known only for the past.
- Toto 1 no longer says "could not evaluate" when the memory of a device runs
  out. The original error reaches you.
- The Chronos guide shows on which data `cross_learning` helped and where it
  hurt, and that a forecast then depends on the other series of its batch.

### Neural networks

- A training run that is killed while it saves leaves no temporary files
  behind, and recovery files get normal permissions.
- A missing or read-only checkpoint folder stops a fit before the first update
  and not after an epoch.
- A diverging neural fit names the epoch and the learning rate, and says
  whether the rate, the inputs or the loss is at fault.
- Training callbacks may return NumPy booleans.
- A refused training checkpoint names every setting and every change of the
  data, with both values.
- `patience` and `min_delta` can change when a neural fit resumes, with the
  result of a fit that had them from the start.
- `resume="auto"` starts a neural fit or continues it, so the same script can
  run again after an interruption.
- `TrainingOptions(scheduler_interval="step")` steps a PyTorch scheduler after
  every update.
- `time_limit` stops neural training after a number of seconds and keeps the
  best complete epoch.
- Training callbacks can read the weights with `event.weights()` and the rate
  of every update with `event.learning_rates`.
- Neural fits with a custom optimizer, scheduler or loss can save a checkpoint
  and resume.
- The neural guide says which parts of training use 16 bits.
- Resuming neural training with dropout on several devices gives the same model
  as one uninterrupted fit.
- `model_capabilities` names the fine-tuning function of all nine pretrained
  families.
- `finetuned_model` and `finetuned_quantiles` open the output of
  `finetune_chronos` too. A trainer that gets a model of another family names
  the right function.
- Every fine-tuning function accepts series with gaps and different first
  dates, and trains only on observed values.
- Fine-tuning scores held-out windows about ten times per fit instead of after
  every step.
- The fine-tuning functions for Toto, T0, TiRex, TimesFM and PatchTST-FM take
  `time_limit` in seconds.
- `scope` of the same functions takes name patterns of the layers to freeze or
  to train.
- `finetuned_chronos_model` no longer reads past-only inputs that its fit did
  not learn from, and names them in a warning.
- Neural point forecasts of a series whose context never moved now stay at its
  level, unless a known input takes a new value.
- Neural models scale known, past and static columns with statistics stored
  from training, so units and offsets no longer change forecasts.
- Neural forecasts longer than one block use the context average of past-only
  columns instead of zeros.
- Neural models forecast with the average of their weights over the latest
  updates instead of the weights of the very last one. Errors fall most on
  hourly data. Saved models and training checkpoints of earlier versions
  forecast the same as before.
- Fine-tuning T0, TiRex and TimesFM counts errors in units of each window's
  spread, so the series with the largest values no longer decides the fit.
- `Predictor(max_gap=...)` works with neural models.
- Messages about gaps say that `prepare_gaps` starts all series at the latest
  first date.
- A target published after the forecast starts ends neural training before its
  date for every panel, not only for series that start together.
- One short series no longer stops a neural fit. It is left out of training,
  named in a warning, and still forecast once it has `context` rows.
- When series end on different dates, the refusal of `validation_windows` names
  them and says where to cut.
- A forgotten plan, a row published too late and a static column that changes
  are reported with the column, the series and the date.
- `predict` lists the series that are shorter than a network's `context` and
  says what to do.
- Long weekly, monthly and business-day panels are read much faster: 427,000
  weekly rows take 0.1 s instead of 7 s to check.
- A conditional TSMixer is more accurate when the horizon ends inside a block,
  because it reads the plan or the dates of the whole block.
- `predict(..., bridge=True)` also returns the dates between the end of each
  series and the shared forecast start.
- The neural guides say that `fit` uses plans published after a window's first
  date, and how to leave them out.
- The guide to training weights shows how to give every series the same
  influence.
- The neural guide says how much memory one very long series takes and how to
  cut it.
- With `Predictor(min_history=...)`, a network forecasts short series as soon
  as they fill its context.
- `finetune_t0` starts at `learning_rate=1e-5` instead of `1e-4`, which raised
  the error on hourly data by 17% to 41%.
- The fine-tuning guide shows how much a fit of TiRex 2, T0 and Toto 2 changed
  the error on four samples, and what low-rank updates need.
- The pretrained presets read each series alone if there are inputs. Shared
  readings raised the error of made-up stores with promotions.

### Components, transforms and Polars

- Fixed `after_predict` in direct and stacked Polars models with `differences`:
  an edited lead no longer moves the later leads.
- `fitted_values` takes `horizon` and `levels` in pandas too, for [one lead or
  a range from the training
  errors](docs/preprocessing.md#inspect-fitted-predictions).
- A [target transformer](docs/target-steps.md) without a correct inverse is
  refused on every route, also when all series share it. Before, a shared one
  returned forecasts in the wrong unit.
- Arithmetic on `Components` reads the frequency from the dates when only one
  side has release times.
- Use `-`, `abs`, `**`, `round` and `==` on `Components`.
- Printing `Components` shows its dates, names and what it carries.
- Slice `Components` with brackets: `c[3:9]`, `c["2025-01-01":"2025-03-31"]`,
  `c[["north", "south"]]`. A date without a time means midnight.
- `Components.align` takes any number of series.
- `Components.rename` and `Components.drop` keep release times and fixed
  attributes.
- Errors from `Components` name the series, the date and the fix.
- A [table of Darts `TimeSeries` operations](docs/migration.md) and their names
  in Falak.
- `target_transforms` of `fit_polars` takes a plain lag such as `7` for a
  difference.
- Errors from target transforms name the series, the value and the rows needed.
- Errors about label columns of a Polars panel name the column, series and date.
  Columns of true and false count as labels.
- A saved Polars model gives exactly the same forecasts after it is opened, also
  with rolling features and `scale=True`.
- A Polars feature with a reserved or repeated name is named in the error, with
  the reason.
- `recalibrate` and `transfer` name the series and date that stop them.
- If a plan was published too late to train on, the error says how long before
  each date it must be published.
- If a series starts too late for a Polars forecast, the error names it, the
  feature it lacks and the date.

### Computers and packages

- The guides build into a searchable website with
  `python tools/docs_site.py`.
- `recipe/` builds a conda package.
- Falak ML is tested on Windows and macOS, and supports Python 3.13 and 3.14.
  Files can be saved on USB sticks and network folders, CSV files with tabs or
  UTF-16 open, and a LightGBM or XGBoost that cannot start is skipped with the
  fix instead of stopping the run.
- Polars 2 and Optuna 5 are supported.
- Importing or using Falak ML with NumPy 2.5 no longer gives a warning about
  times without a unit.
- State-space models such as ARIMA and VARMAX continue a search that stopped
  too early instead of failing. Which computer hit the limit depended on
  rounding.
- Fixed: on Apple computers, results too large for a number raise an error
  again instead of giving infinite forecasts.
- Recommendations with equal scores are the same on every computer.
- The oldest supported versions are now SciPy 1.13.1, joblib 1.5 and pandas
  2.2.1. Forecasts work with NumPy 1 again.

### Lag tables, Polars and Ray

- A plan for known features that has missing, repeated, extra, shifted, late or
  unreadable rows now stops with [the series and dates to
  repair](docs/future.md#read-the-message-for-a-wrong-plan), in pandas and
  Polars.
- `fit_ray_ridge`, `fit_ray_lightgbm`, `fit_ray_xgboost`,
  `preprocess_ray_ridge`, `predict_ray_ridge` and `predict_ray_regression`
  accept a Ray Dataset, also when its blocks split a series.
- The LightGBM and XGBoost fits on Ray go on after a training process is lost,
  up to three times, with the same result.
- Errors about a rejected group or partition column name the column.
- `lag_features` accepts series that start or end on different dates.
  `grouped_lag_features` and `partitioned_lag_features` accept different
  starts.
- `lag_features`, `grouped_lag_features` and `partitioned_lag_features` accept
  whole-number dates with an integer `freq`.
- `lag_features(groups=[forecast.LagGroup(...)])` returns own, regional,
  whole-panel and matching lags in one table.
- `min_samples` can exceed the window width for pooled lags without `time_agg`,
  in pandas and Polars.
- `fit_grouped_regression` and `grouped_backtest` accept series that start on
  different dates. A backtest window skips a series that had not started.
- Forecasts of `fit_grouped_regression` read only the dates its longest window
  reaches, so long histories no longer slow them down.
- `groupby` accepts a true/false column in pandas and Polars lag groups.
- Direct and recursive Polars fits copy each training table once instead of
  twice.
- Polars lag and window features take about a third less time, and close to
  half less on panels with many series.
- Recursive Polars forecasts no longer rebuild the retained panel at every
  step. On 20,000 series, 14 steps take about 1/50 of the processor time.
- The Polars path accepts Decimal columns.
- Recursive Polars forecasts continue expanding, exponential, quantile and
  partial windows from the previous step.
- Polars fits release each training table before the estimator starts.
- Arrow files load with Polars 1.21 again.

### Other fixes

- `load(path, sha256=...)` stops if a saved file is not the one you expect.
  `forecast.file_sha256` prints the value.
- A saved `Predictor` with `max_gap` opens again if one series was blank on
  every validation date.
- `falak-ml` without a command shows where to start, `falak-ml --version` and
  `falak_ml.__version__` name the installed version.
- `Predictor.fit_quantiles` works with gaps (`max_gap`), new series
  (`min_history`), series that stopped (`keep_ended`) and whole-number steps
  (`freq=1`).
- `scale_inputs` also works in `run`, `backtest`, `regression_backtest`,
  `fit_regression`, `fit_delayed`, staggered and quantile models.
- A quantile model with a `training_budget` can be loaded from a file saved
  with `data_only=True`.
- When a [prediction callback](docs/preprocessing.md#adjust-a-prediction)
  returns something unusable, the message now says what came back, such as
  `None`, missing rows or a lost column.
- Figures that arrive after the forecast starts are named, with the functions
  that can wait for them.
- `known_by_horizon` errors name the lead, column, empty cell or recursive model
  at fault, and say why a lead has no training rows.
- A [Predictor](docs/predictor.md) keeps the coefficients of a model with [date
  features](docs/encoders.md) or target transforms after `update`, as it does
  for other models. Call `refit_full` to train again. Forecasts after `update`
  can differ from before, and so can the first ones when series start on
  different dates.
- The message about [missing columns](docs/forecasting.md) shows the columns the
  table has and how to name them.
- Correct what the [encoder](docs/encoders.md) and [target
  step](docs/target-steps.md) guides say about saving. Models with your own
  functions can be saved and need `trusted=True` when opened.
- [`Predictor.update`](docs/predictor.md) names the first date it needs and the
  one it got, and points to `predict_panel` for a complete table.
- Messages about [columns that are not numbers](docs/regression.md) show the
  first wrong cell or count the blank ones. The guide fills blanks and encodes
  labels on each split.
- [Planned inputs](docs/input.md) may hold True and False. They count as 1 and
  0, also in static inputs, past inputs and training weights.
- Fixed `DelayedPredictor.update` with a CSV file.
- Errors about release times name the series and date, and errors about `known`
  quote the name that can't be used. A date in another format is quoted with a
  pointer to `clean_data`.
- A [plan for known features](docs/future.md) may be longer than the forecast.
  Rows after the last forecast date of a series are ignored.
- `resume=True` in `fit_ray_xgboost` accepts the same rows in another order.
  Finish a running checkpoint made from unsorted frames before upgrading.
- Shared fits name the series and date when a history does not end before
  `as_of`, and say how to join a series that is split over frames.
- `fit_ray_lightgbm` and `fit_ray_xgboost` say how many CPUs they need when the
  cluster has too few free.
- Panels with integer columns that hold many zeros are read faster.
- Reopened forest and boosting models predict about three times faster.

### Dask and Spark

- Falak exchanges tables with Spark workers through Arrow.
- Spark tables with a `TIMESTAMP` column work in every session time zone. Falak
  reads the date and hour that the session shows. Keep hourly data in UTC.
- Shared fits on Dask, Ray and Spark name the earliest and latest end when
  series end on different dates.
- The Spark XGBoost guide shows how to score past windows.
- The guide says that `update` moves a restored fit forward in place.
- The LightGBM and XGBoost fits on Spark go on after a training process is
  lost.
- Shared fits on Dask go on after a worker stops during training.
- A saved Dask search no longer keeps the scores of a step in which a worker
  was lost or replaced. It repeats that step.
- Saving a Dask snapshot goes on when a worker stops while it writes.
- Opening a model file as a Dask snapshot says which function opens it.
- Tables with text dates are read faster. 365,000 dates take 0.1 s instead of
  1.0 s.
- XGBoost fits on Dask name the setting that is out of range.

## 0.6.0

- New name: Falak Validate is now Falak ML. Install `falak-ml`, import
  `falak_ml` and run the `falak-ml` command. Models saved with 0.5.0 still
  load. Save tuning studies, ONNX files and files that hold Python objects
  again.
- New license: the [Sustainable Use License](LICENSE). Falak ML stays free
  for personal use and inside a company, and the code stays public. Selling it
  now needs an agreement with Falak, Inc.
- `Predictor` handles hundreds of series much faster. Models of single series
  forecast similar series in one call, forests train on every processor and
  learn from at most 100,000 rows, and `fit(keep="blend")` trains only the
  models in the blend. `regression`, `lag_regression` and `model` accept a
  [`training_budget`](docs/training-budget.md) of their own.
- `Predictor` ranges now fit [series of different size](docs/predictor.md#calibrate-quantiles-and-asymmetric-intervals).
  All series share their errors in units of each series, and recent errors count
  most, so two calibration windows are enough for any level. Pass
  `by=("horizon",)` for the raw errors that were the default before.
- [Clean a messy file](docs/cleaning.md) with `clean_data`. It reads numbers and
  dates stored as text, repairs repeated rows, codes such as -999, misplaced
  decimal points and changes of unit, adds up orders into days or weeks, and
  lists every change. Doubtful values are reported and left alone.
- [Predict a column of an ordinary table](docs/tables.md), such as which
  customers will leave or what a house will sell for, with `TablePredictor`.
  It reads the columns, compares models on unseen rows and mixes the best.
  The `table-models` extra adds pretrained table models.
- Ask [whether to trust a forecast](docs/trust-report.md) with `trust_report`. It
  checks for leaks, luck, ranges that miss too often and forecasts that change
  with the random seed, then scores data the model has never seen.
- `chronos_model` and `chronos_quantiles` accept `fast=True`, which takes about a
  fifth of the time for Chronos-3 on recent processors.
- `auto_ets_samples` and `ets_samples` no longer stop with an error when a
  simulated path of a volatile positive series falls to zero.
- `compare_no_change` accepts series that miss some dates or ended early.
- `model("hist_boosting")` uses every row above 10,000 rows. It used to hold out
  a random tenth of the dates to decide when to stop, which ended training early.
- Training a `Predictor` warns when [an input already contains the answer](docs/input-leaks.md),
  such as a column filled in after the fact or an average that includes later
  days. Call `check_inputs` to run the same check by itself.
- `Predictor` learns from inputs that [run at different levels](docs/input-levels.md)
  in each series, such as the temperature of a cold city and a warm one.
  It adds a copy of each input measured from that series' usual level.
- Train a `Predictor` on series with missing days or slightly different end
  dates by setting [`max_gap`](docs/calendar-gaps.md#fill-gaps-while-comparing-models).
  Filled days are never scored.
- [Save any model](docs/persistence.md#save-any-model). `save` now accepts
  your own estimators, pipelines and functions. Those files hold Python
  objects and load with `trusted=True`. Pass `data_only=True` to `save` to
  refuse them.
- Compare [your own forecasting function](docs/predictor-local.md#compare-your-own-forecasting-function)
  with other models in a `Predictor`.
- Fit a `Predictor` when some series have only a few rows by setting
  [`min_history`](docs/short-items.md#compare-models-when-some-series-are-short).
  Every series still gets a forecast.
- Use whole numbers such as cycles or orders in place of dates with
  [`Predictor(freq=1)`](docs/step-index.md).
- An `LGBMRegressor` you configure yourself is
  [stored as numbers](docs/persistence.md#save-your-own-lightgbm-model),
  including models trained on absolute, Huber, Fair, quantile or percentage
  error.
- Tune Polars models on store, product or promotion labels by passing
  [`categorical`](docs/polars-tuning.md#tune-with-store-product-or-promotion-labels)
  to `tune_polars` or `auto_polars`.
- Use the tiny, mini, small, base and large sizes of
  [Chronos-3](docs/chronos.md#pick-a-checkpoint). Its forecasts of trending
  daily or coarser series now match the provider's data frame method.
- Compare and save published pretrained models by their ID with
  [`hub_model`](docs/checkpoints.md#use-a-published-model). Each forecast
  date takes one call for all series, including series of unequal length.
- Print [`predictor.choice`](docs/predictor.md#read-why-a-mix-was-chosen-or-set-your-own)
  to read why a model or blend was deployed. `LivePredictor.updates` gives the
  reason for each change. Set the mix yourself with `fit(..., weights={...})`.
- Let a pretrained model lead with
  [`preset="pretrained_fast"`, `"pretrained"`, `"pretrained_ensemble"` or `"best"`](docs/predictor-quality.md#start-with-a-pretrained-model),
  from a small model for a laptop to the largest one with every trained model
  as a challenger.
- [Keep a trusted model](docs/predictor-quality.md#start-with-a-pretrained-model)
  unless past forecasts clearly favor another, with `prefer="name"`.
  Pretrained presets do this. A rival has to win with 90% confidence over at
  least three dates that did not shape it. `LivePredictor` follows the same rule.
- Leave filled gaps empty for [Chronos](docs/calendar-gaps.md#fill-gaps-while-comparing-models),
  which reads missing values itself.
- `auto_quantiles` and `Predictor.fit_quantiles` choose their own number of
  validation windows. `windows` is now optional.
- Train any of 34 [NeuralForecast architectures](docs/neuralforecast-models.md),
  such as iTransformer, TimesNet and xLSTM, with `neuralforecast_model` and
  `neuralforecast_quantiles`.
- Read [Excel, JSON, TSV and gzip-compressed files](docs/input.md#pick-a-file-format).
- [Read data and save models in cloud storage](docs/input.md#read-and-save-in-cloud-storage)
  with URLs such as `s3://bucket/model.zip`.
- Fix loading of `auto_quantiles` archives with NumPy 2.5.
- Fix `replay_predictor` and `predictor_leaderboard` for statistical and
  neural models. They now use the data released before each window. Earlier
  versions scored their first window only or raised an error.
- When a history is rejected, the error names the series and date, suggests
  a matching `freq`, and points to the function that accepts the data.
- Fit the same LightGBM model every time on a Dask cluster. The order in which
  Dask listed its workers used to change some trees.
- Support XGBoost 3.5. Saved vector-leaf boosters read its new leaf layout, Dask
  and Ray training accept its new defaults, and `save` works with the
  `xgboost-cpu` package.
- Forecast shares that add up to one with
  [`joint_neural(likelihood="dirichlet")`](docs/joint-neural.md#forecast-shares-that-add-up-to-one)
  and daily peaks with the `gumbel` [neural likelihood](docs/neural-likelihoods.md).
- Rank and blend `Predictor` candidates by
  [your own cost function](docs/predictor-objectives.md#rank-models-by-your-own-cost)
  or by `mase`, `rmsse`, `mape`, `rmsle` or running-total error (`wcd`).
- Forecast on market sessions with
  [`trading_calendar`](docs/trading-calendar.md). It reads an exchange's
  holidays, a pandas offset or your own list of days or intraday bars.
- See whether any model beats repeating the last value with
  [`compare_no_change`](docs/no-change.md). A `Predictor` without a preset
  now includes that `naive` forecast.
- Backtests over many series run many times faster. Pandas no longer copies
  every release time whenever a model selects a column. Fifty series with
  300 days each now take 0.3 seconds for five windows instead of 9.5.
- Check how well a model orders stocks on each date with
  [`rank_correlation`](docs/rank-correlation.md), also called the
  information coefficient.
- Join economic reports and company results as they were known on each
  forecast date with [`join_published`](docs/published-data.md). Later
  revisions stay out of earlier forecasts.
- Train and test on delisted stocks, closed stores and other
  [series that stopped](docs/ended-series.md) with
  `Predictor(keep_ended=True)`. Each one counts only while it had data and
  gets no forecast.
- Label a whole table of trades by profit target, stop or time limit with
  [`label_events`](docs/trade-labels.md), and learn which signals to take.
  A bar that opens past a stop now fills at its open. `apply_triple_barrier`
  does the same when bars include `open`.
- [`compare_losses`](docs/loss_tests.md) reports fewer false differences on
  short backtests. It now uses Student t values unless you set `max_lag`.
- Trade each model's forecasts on your own prices, spread and fees with
  [`score_after_costs`](docs/after-costs.md).
- Record every model and trading rule you try in a
  [`TrialLog`](docs/trial-log.md). Its count feeds the Deflated Sharpe
  ratio and estimates how much history you need.

## Before 0.6.0

Falak ML was called Falak Validate through 0.5.0. Those versions are no
longer available. Their notes stay here under the new name.

## 0.5.0

### Train and compare forecasts from PyPI

This release adds the `falak_ml.forecast` package. Follow the
[sales example](README.md#forecast-a-week-of-sales) or the
[guides by task](docs/README.md).

- Fit, rank and blend models with one saved
  [Predictor](docs/predictor.md). Score the value and direction of each
  forecast, then reload the predictor and update it with new observations.
- Choose from 92 names in the [model catalog](docs/forecast-catalog.md),
  including statistical, regression, count and neural models. Checkpoint
  families such as [Chronos](docs/chronos.md) and
  [TimesFM](docs/timesfm.md) need their own extras and downloaded weights.
- Set [publication times](docs/forecast-exogenous.md) for targets and
  features. Backtests train on the values available at each forecast date.
- Estimate [intervals and quantiles](docs/predictor-quantiles.md), draw
  [joint paths](docs/paths.md) and reconcile
  [group totals](docs/hierarchy.md).
- Build grouped lags and pooled regressions on
  [Polars](docs/polars-run.md). Compare and blend models with
  [categorical inputs](docs/polars-categories.md#compare-models-and-deploy-a-blend),
  learning the labels again at each refit.
- Distribute training with [Dask](docs/forecast-pooled.md),
  [Ray](docs/ray-pooled.md) or [Spark](docs/spark-pooled.md).
- Run `falak-ml forecast` or `falak-ml forecast-panel` from
  the [command line](docs/quickstart.md#compare-daily-forecasts).

[Forecasts for 773 M4 series](docs/m4-quantiles.md) compare ways to
combine models. The test sets were reused during development.

### Check your own estimator

- Pass purged walk-forward splits to scikit-learn with `as_sklearn`. Try
  the [leakage notebook](examples/leakage.ipynb).
- Compare estimators with a seasonal baseline using
  `leaderboard.evaluate`. Calculate MASE and RMSSE from training history.

### Upgrading from 0.4.1

The Python functions, arguments and commands from 0.4.1 still work.
Forecasting needs the `forecast` extra. The base install still
requires only NumPy and SciPy.

Models saved with `train --save-model` in 0.4.1 load in 0.5.0. A run
record names the package versions that produced it, so use those versions
to `verify` an older record.

If you installed an earlier version from `main`, the `darts` and
`mlforecast` extras, model names, converters and command-line flags have
moved to the repository's benchmarks. See the
[migration guide](docs/migration.md).

## 0.4.1

### Install from PyPI and inspect the leakage demo

- Install with `python -m pip install falak-ml`. Add the `train`
  extra to fit and run models from CSV files.
- Show which planted leaks the demo caught. Record held-out diagnostics,
  fold calibration and selection checks in `walk_forward_report.json`.
  The model card groups missing results at the end.
- Document the heavy-tail variance floor and the proportional and
  derivative terms in the online coverage update.

### Migrating from 0.4.0

- Remove `periods_per_year` from calls to `compute_dsr`. Inference uses
  per-observation returns. For annualized display, pass the frequency to
  `sharpe_from_returns`.
- Remove `n_folds` from calls to `research_trials`. Each model and feature
  set counts once, regardless of how many folds evaluate it.

## 0.4.0

### Check what a model could have known at prediction time

- Screen labeled development data for leaked targets, unavailable lags,
  suspiciously predictive features and duplicates with `falak-ml scan`.
- Tune on inner time windows and compare held-out losses with a paired
  block bootstrap. Preserve observations that share a timestamp.
- Generate an offline HTML report with `train --report`. Estimate feature
  importance by refitting without each input. Monitor changes in targets,
  losses and bias after outcomes arrive.
- Train and refit XGBoost, LightGBM and PyTorch models using the CPU examples.

On two UCI time series, ridge regression improved on the latest available
reading for appliance energy use. The simpler forecast performed better
on Beijing air pollution. Both benchmarks assume a one-interval reporting lag.

### Verify the release

Explore time splits in `docs/walk-forward.html`. See `docs/series.md` for the
samples, evaluation protocol and limitations. The release includes
a wheel, a source distribution, checksums and signed build provenance.

## 0.3.0

### Compare models with simple forecasts

- Each test prediction now carries a baseline computed from that fold's
  eligible training rows. Binary models use the positive fraction.
  Regressors use the median. The CLI reports both losses and the
  difference. In Python, read `Evaluation.reference_score`.
- The [historical benchmark](docs/historical.md)
  checks all 359 held-out forecasts against an independent NumPy fit
  and compares them with both the median and the latest available count.

### Protect training and replay

- Detect reused training rows even with one-shot iterators. Reject
  invalid indices, masked inputs and integer values that lose precision
  during conversion. Tighten publication-time and grouped feature checks.
- Reject bound methods of fitted estimators used inside preprocessing
  and preserve predictions from estimators that reuse output buffers.
  Review custom functions for external state before training.
- Keep separate fingerprints for model and baseline predictions. Format 2
  records check fold and pooled scores. Format 1 remains readable and
  comparable. Replay old records in their original environment.
- Training prints a SHA-256 digest when saving a model. Pass the trusted
  digest to `predict` or `monitor` with `--model-sha256` to detect changed
  bytes before loading. Only load joblib files from trusted sources.

### Monitoring

Rebuild older reference snapshots to retain rare values in features with
up to 101 distinct values. More varied features still use an approximate
distribution. Monitoring now rejects ambiguous times, invalid names and
masked values instead of treating them as observations.

## 0.2.0

### Training and evaluation

- Check sources, versions, units, optional bounds and publication times
  with a [feature schema](docs/schema.md). Carry provenance through
  [custom features](docs/features.md).
- Reject exact copies of a varying target and simple binary encodings.
  Detect extreme changes in input scale on plain CSV predictions.
- Record and [replay evaluations](docs/experiments.md) with `train --record`,
  `verify` and `compare`. Bind held-out scores to their data and estimator.
- Save reference distributions during refit and use [monitor](docs/monitoring.md)
  to check later inputs, predictions and resolved outcomes.

### Migration

Refit existing saved models in the locked environment to populate the
baseline. Preserve the old model and environment for rollback. Review CSV
headers for reserved provenance suffixes. Investigate unit warnings before
opting into extrapolation. See [training](docs/training.md) for details.
Treat local model files and evaluation records as sensitive artifacts.

### Verification

The [historical check](docs/historical.md) reproduces 359 held-out ridge
predictions across 13 folds. Locked release checks include runtime budgets,
branch coverage and builds on Python 3.11 and 3.12. See the
[operating guide](docs/operations.md) for reproduction and review steps.
