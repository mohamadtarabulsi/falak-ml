# Keeping evaluation data separate

In the pseudocode, `←` assigns a value, `=` tests equality and indentation
groups statements. Time intervals include both endpoints.

## Which training rows can stay?

A training label can reveal information from a test window even when its
decision occurred earlier. Check the entire period from decision to outcome
before applying an embargo to later decisions.

**Inputs.** A nonempty collection of test intervals, a training interval
[start, end], a symmetric purge width p and a forward embargo width e. All
intervals must be ordered within themselves. Use nonnegative widths and one
common clock for all times and durations.

**Output.** A decision to purge, embargo or keep the training row. Purging
takes precedence when both rules apply.

### Prepare the test windows once per fold

```text
Merge(tests)
    if tests is empty
        raise InvalidTestSet
    windows ← empty list
    for interval in tests ordered by increasing start
        if windows is empty or interval.start > windows.last.end
            append a copy of interval to windows
        else
            windows.last.end ← max(windows.last.end, interval.end)
    return windows
```

After merging, both starts and ends increase strictly. This preserves gaps
between windows, where a training row may still be eligible. Each lookup
below uses binary search and returns no window if the condition never holds.

```text
Classify(windows, start, end, p, e)
    candidate ← last window with window.start ≤ end + p
    if candidate exists and start − candidate.end ≤ p
        return PURGE
    prior ← last window with window.end < start
    if prior exists and start − prior.end ≤ e
        return EMBARGO
    return KEEP
```

The candidate has the latest end among windows that start early enough to
overlap the padded training interval. If it ends too early, all earlier
windows do too. Sorting m test rows costs O(m log m). Each training row
needs at most two O(log m) searches.

For a test window [10, 12], p = 1 and e = 3, both widths start at the
original boundary. Adding the widths would exclude an extra row.

| Training interval | Result | Reason |
| --- | --- | --- |
| [7, 9] | Purge | Its outcome touches the left purge boundary. |
| [13, 13] | Purge | Both rules apply at the right purge boundary. |
| [15, 15] | Embargo | Its decision falls on the last embargoed tick. |
| [16, 16] | Keep | Its decision follows both exclusion periods. |

See the [interval sweep](../src/falak_ml/cv/intervals.py) and
[fold tests](../tests/cv/test_purged_kfold.py).

## Who can evaluate a reserved window?

Two processes may try to score overlapping dates at the same time. The
claim store must serialize the overlap check and the insertion. Every run
using the same dataset must share the same persistent store.

**Inputs.** Resolved dates [first, last] for the reserved window, a local
SQLite store and a callback that reads and scores those dates.

**Output.** The callback result after a successful claim. An overlapping
claim raises an error before any evaluation takes place.

```text
Claim(store, first, last)
    begin immediate write transaction on store
        ensure the claims table exists
        conflict ← any saved interval with saved.last ≥ first
                   and saved.first ≤ last
        if no conflict
            insert [first, last] into claims
    commit transaction
    return true if no conflict else false

EvaluateOnce(store, first, last, evaluate)
    granted ← Claim(store, first, last)
    if granted is not the Boolean value true
        raise LockboxAlreadyOpened
    return evaluate(first, last)
```

If the transaction fails, propagate the database error and skip evaluation.
Once the claim commits, a scoring failure still consumes the window. The
callback could have read the data before failing.

If the first run claims days 3 through 6, a second run requesting days 6
through 8 is denied because day 6 is shared. Days 7 through 8 are eligible
if no other claim overlaps them.

See the [evaluation gate](../src/falak_ml/lockbox/__init__.py),
[SQLite implementation](../src/falak_ml/lockbox/local.py),
[concurrency tests](../tests/lockbox/test_local_claims.py) and
[reservation tests](../tests/lockbox/test_reservation.py).

## What could the model know at each decision?

### Read observations

**Inputs.** A nonempty CSV, ordered feature names and an optional target.

**Output.** Aligned UTC timestamps, a numeric feature matrix and, when
labeled, a target vector and inclusive label ends.

```text
Read(file, features, target)
    require unique headers and distinct columns for each role
    for row in file order
        require the header's field count and finite selected numbers
        convert required timestamps with explicit offsets to UTC
        require available_at < decision_time and nondecreasing decisions
        if a schema is supplied
            check each source, version, unit, range and publication time
            require latest publication ≤ available_at
        if target is specified
            require label_end ≥ decision_time
            append the outcome and label end
        append the decision, availability and features in requested order
    return the aligned observations
```

The scanner can inspect labeled rows with a copied target. Training rejects
exact copies of a varying target and simple binary recodings.

See the [CSV reader](../src/falak_ml/dataset.py) and
[input tests](../tests/test_dataset.py).

### Add a trailing feature before loading the matrix

**Inputs.** Raw observations, optional earlier history, a series key
(one series by default), a positive width w and a function of w values.
Keep the target and label end out of both the values and the key.

**Output.** A new CSV of source rows with complete windows. With history,
every source series needs at least w − 1 earlier observations.

```text
Roll(history, source, w, transform)
    for row in history followed by source
        window ← this series' queue, initially empty
        require available_at < decision_time
        if window is nonempty
            require decision_time > window.last.decision_time
        append row and retain only the last w rows
        if row belongs to history
            continue
        if window has fewer than w rows
            if history was supplied
                raise InsufficientHistory
            continue
        feature ← transform(window values from oldest to newest)
        require a finite feature
        latest ← maximum available_at in window
        write a copy of row with feature and availability set to latest
    require at least one output row before publishing the file
```

See the [window builder](../src/falak_ml/features.py) and
[history tests](../tests/test_features.py).

### Evaluate an expanding training window

**Inputs.** Labeled observations, a cloneable estimator, positive initial
and test widths and a nonnegative gap. Each binary fit needs both classes.

**Output.** Held-out predictions and mean loss across rows. Binary loss
is squared error of the probability of class 1. Regression uses absolute
error. A partial final window contributes only its observed rows.

```text
Evaluate(data, model, initial, width, gap)
    start ← first decision + initial + gap
    while start ≤ last decision
        train ← rows with decision < start − gap and label_end < start
        test ← rows with start ≤ decision < start + width
        if both sets are nonempty
            fitted ← fit a fresh clone including preprocessing on train
            append Predict(fitted, test) paired with observed targets
        start ← start + width
    require at least one prediction
    return predictions and mean loss
```

### Refit for later decisions

**Inputs.** The model, labeled history with all outcomes resolved and
new observations with the same ordered features.

**Output.** One prediction per new row. The latest outcome may belong to
an earlier decision.

```text
RefitAndPredict(model, history, new)
    if supplied, verify evaluation matches observations, estimator and task
    fitted ← fit a fresh clone on all labeled history
    cutoff ← maximum label_end in history
    require identical feature order and first new decision > cutoff
    require the training schema, including any explicit bounds
    for plain inputs, flag magnitudes over five times the training maximum
    return Predict(fitted, new)

Predict(fitted, rows)
    if all steps are known to predict each row independently
        batches ← one batch of all rows
    else
        batches ← group rows by UTC decision in chronological order
    for batch in batches
        append class 1 probabilities or regression estimates for its features
    return predictions in row order
```

Custom transforms can use statistics from their prediction batch. Grouping
by decision keeps later inputs out of those statistics. Each fold needs a
fresh clone. Training rejects frozen estimators and methods bound to
scikit-learn estimators because cloning can preserve their learned state.
The parameter checks cannot detect arbitrary state captured by custom code.

See the [splitter](../src/falak_ml/cv/walkforward.py),
[training and prediction code](../src/falak_ml/training.py) and
[model tests](../tests/test_training.py), including the
[leakage and precision tests](../tests/test_training_guards.py).

## Which labels can a historical forecast use?

A new promotion can first appear halfway through a backtest. Learn the
category labels again at each refit so that earlier folds never see it.

**Inputs.** Rows with publication times, the refit origins in increasing
order and the models to compare.

**Output.** Predictions from every model on the same dates.

```text
Compare(rows, origins, models)
    for origin in origins
        train ← rows with time < origin and available_at < origin
        labels ← sorted distinct categories in train
        encoded ← one column per label in labels and one for unseen
        for model in models
            fit a fresh clone on train using encoded
            append its predictions at origin
```

Suppose each outcome arrives a day later and `clearance` first appears on
day 6. Its outcome arrives on day 7, so origin 7 still treats the label as
unseen. Origin 8 gives it a column. Blend weights follow the same rule and
use only errors published before each origin.

See the [implementation](../src/falak_ml/forecast/_polars_categories.py)
and [tests](../tests/test_forecast_polars_categories_blend.py).

## How much do series share their blend weights?

[`run.blend()`](polars-blend.md#how-the-weights-change) learns weights per
series and lead. After four outcomes those mostly fit noise, while weights for
the whole panel miss real differences. Past forecasts settle it.

```text
for each origin:
    shared ← weights chosen on every outcome released before the origin
    for each series and lead with n ≥ 3 released outcomes:
        own ← weights chosen on those n outcomes
        for pull in (all shared, 8, 0):
            weights[pull] ← (n · own + pull · shared) / (n + pull)
    use the pull whose earlier blends had the lowest loss so far
```

The same pull serves the whole panel, so it rests on many outcomes. A tie
keeps more sharing. See the
[implementation](../src/falak_ml/forecast/_polars_blend_share.py) and
[tests](../tests/test_forecast_polars_blend_share.py).

## Which errors set the intervals of a blend?

Ten errors of one series and lead put a 90% bound at the largest of them,
which is mostly luck. [`run.blend(level=0.9)`](polars-blend.md#read-the-intervals)
also looks at the other series.

```text
usual[s] ← mean absolute error of series s over all leads
for each series s and lead with n ≥ 3 released errors:
    own ← errors of s at this lead, each with weight 1
    others ← errors of every other series r at this lead · usual[s] / usual[r],
             with one weight each, together at most 20
    bound ← smallest error that covers level · (total weight + 1)
```

With one or two errors, or without other series, only the own errors count.
Series with many errors of their own hardly notice the others. In simulated
noise, 90% bounds from 3, 4 and 8 windows held 87.5%, 88.8% and 90.5% of later
values. See the
[implementation](../src/falak_ml/forecast/_polars_peer_bands.py) and
[tests](../tests/test_forecast_polars_peer_bands.py).

## Which outcomes count after a gap is filled?

[`Predictor(max_gap=...)`](calendar-gaps.md#fill-gaps-while-comparing-models)
completes the history before it fits a model.

```text
for each series and date from its first target to the shared end:
    if the target is missing:
        last ← latest observed target of the same series
        reject if last is more than max_gap periods old
        seasonal ← same phase of the season that ends with last
        donor ← seasonal if observed and closer than last value up to here
        donor ← last otherwise
        target ← donor's target
        release ← latest of both releases and the end of this period
        filled ← true
score a forecast only where filled is false
```

A donor is always a real observation. Later updates start again from the
marked rows, so a run of gaps cannot grow past the limit unnoticed. See the
[implementation](../src/falak_ml/forecast/_short_gaps.py) and
[tests](../tests/test_forecast_short_gaps.py).

## When does another model replace a trusted one?

[`prefer`](predictor-quality.md#start-with-a-pretrained-model) names the
candidate to keep. A rival has to win by more than the noise between dates, on
dates that did not shape it.

```text
for each validation date:
    rival ← best blend, or best model, on all the other dates
    gain ← loss of preferred − loss of rival on this date
needed ← 90% point of Student's t with (dates − 1) degrees of freedom
if there are at least 3 dates and mean(gain) > needed · sd(gain) / sqrt(dates):
    deploy the best blend, or best model, on all dates
else:
    deploy preferred
```

See the [implementation](../src/falak_ml/forecast/_preferred.py) and
[tests](../tests/test_forecast_preferred.py).

## How does an input that runs at different levels keep its meaning?

A shared model gets a second copy of each [dated input](input-levels.md),
measured from the usual level of its own series.

```text
for each series, using training rows alone:
    level, spread ← mean and standard deviation of the input
    if the input never moved: spread ← median spread of the other series
low, high ← 1.5 × the training extremes of (input − level) ÷ spread
copy ← clip((input − level) ÷ spread, low, high)
```

See the [implementation](../src/falak_ml/forecast/_input_scales.py) and
[tests](../tests/test_forecast_input_scales.py).

## When is a value a typing mistake?

[`clean_data`](cleaning.md) compares each value with the values before it, in
powers of ten, so that a slip of the decimal point stands out in a series of
any size.

```text
for each value, in each series:
    level ← median of the recent logarithms
    distance ← log10(value) − level
    off ← distance is near a whole power of ten, at least 100 times,
          or far beyond any distance seen before
if the series moved tenfold by itself before: keep the value
otherwise, if this value and the next three are off by the same power:
    the unit changed, so rescale the older values
otherwise, if off: blank the value
```

See the [implementation](../src/falak_ml/forecast/_fault_rules.py) and
[tests](../tests/test_forecast_cleaning.py).

## How much was wanted when the shelf was empty?

[`clean_data(stock=...)`](out-of-stock.md) treats sales on a day that sold out
as the least that was wanted.

```text
usual, spread ← average and relative error of recent full days, same weekday
for a day that sold out after some sales:
    demand ← average of a gamma distribution with this mean and spread,
             over all values of at least the sale
for a day without any stock: demand ← unknown
```

See the [implementation](../src/falak_ml/forecast/_stock_rules.py) and
[tests](../tests/test_out_of_stock.py).

## How much to order?

[`order_plan`](order-plan.md) picks the quantity that covers a share of possible
futures, which is the classic newsvendor rule on simulated demand.

```text
for each path of demand ← forecast + one whole vector of past errors:
    left ← stock and deliveries − demand, until this order arrives
    need ← units missing between this delivery and the next one
level ← cost of a missing unit ÷ (cost of missing + cost of left over)
quantity ← quantile of need at level, in whole packs
if all orders together cost too much:
    lower every level by price × unit cost, and search the price that fits
```

See the [implementation](../src/falak_ml/forecast/_order_math.py) and
[tests](../tests/test_order_plan.py).

## How does a new product start?

[`forecast_new_items`](new-products.md) learns from earlier launches, lined up
by the time since each launch.

```text
season ← weekday and month factors, fitted together with product and age
curves ← sales of each launch ÷ season
for each block of later launches: forecast it from the curves known before it
model ← the one with the smallest error of the total
own ← (weight + recent own sales) ÷ (weight + forecast of the same periods)
forecast ← own × model × season, with weight from past launches
range ← courses of past launches of similar size ÷ their own forecast
```

See the [implementation](../src/falak_ml/forecast/_launch_test.py) and
[tests](../tests/test_new_items.py).

## Does an input already contain the answer?

[`check_inputs`](input-leaks.md) compares each input with targets around its
own date, using only targets that came out after the input was known.

```text
usual ← error of the best guess from the last value, trend or season
for each offset up to one horizon, in each series:
    left ← error of regressing the target on the input and previous target
    flag the input if left < 0.2 × usual
    moved ← targets unlike the one before and the one a season earlier
    flag the input if it equals over 80% of moved and is blank on the others
otherwise, in each series:
    past ← season, trend and nearby targets released before the input was known
    left ← error of regressing the input on past and the other nearby targets
    flag the input if left < 0.03 × error of regressing it on past alone,
        also with the three newest released targets in past
```

See the [implementation](../src/falak_ml/forecast/_input_leaks.py) and
[tests](../tests/test_forecast_input_leaks.py).

## Does a forecast know more than it should?

[`check_forecasts`](check-forecasts.md) looks for forecasts that were written
after the date they carry. A forecast for three weeks ahead can't know what
happens next week.

```text
for each distance back from the target, up to six periods:
    use the forecasts made before that earlier period was over
    scale every value by the usual level and spread of its item
    news ← what a straight line through the last known value and the simple
           guess for the target and for the earlier period can't explain
    left ← share of the forecast's news that the earlier actual leaves open
    usual ← share that the target's own actual leaves open
    flag the forecasts if left < 0.2 and left < usual / 2
```

See the [implementation](../src/falak_ml/forecast/_past_doubts.py) and
[tests](../tests/test_forecast_past_forecasts.py).

## How are table models mixed without fooling themselves?

[`TablePredictor`](../src/falak_ml/tables/_blend.py) follows
[ensemble selection](https://icml.cc/Conferences/2004/proceedings/abstracts/345.htm) by Caruana and
others. The weights reported to users come from every held-out row. The score of
the mix comes from rows that did not choose its weights.

```text
choose(rows): add the model that lowers the loss most, 25 times
    keep the additions up to the lowest loss, weight = share of additions
for each fold: score choose(rows of the other folds) on this fold
use the mix only if that score beats every single model
```

## How do table models end in time?

With a time limit, each model of [`TablePredictor`](tables.md) may use half of
the time that is left. Boosted trees choose their number on held-out rows. A
fold is scored with the number that suits the other folds, as its own number
would make it look too good.

```text
for each fold: add trees until the loss on its held-out rows stops falling
score each fold with the mean number of trees of the other folds
predict new rows with the mean number of all folds
if there is time for only n trees, n < 400: step ← min(0.3, usual × 400 ÷ n)
```

Pretrained models get better with every example they read, so they read as many
as the time allows and are scored on fewer rows.

```text
time trials with 20, 100, 300 and 1,000 examples
cost(n) ← reading time of the trial × (n ÷ examples in the trial)^1.35
          + time to predict the rows to score
rows to score ← 3,000 from the last folds
while reading each fold and then the whole table takes too long
        and the later folds hold 1,000 rows: drop the earliest fold
if it fits now: read whole folds for the scores and the table for new rows
otherwise: read the most examples n with cost(n) within the time
```

See the [implementation](../src/falak_ml/tables/_examples.py) and
[tests](../tests/test_tables_training.py).

## How does a row still running count?

[`SurvivalPredictor`](../src/falak_ml/survival/_periods.py) lets any classifier
learn when something happens. Time is cut where equally many events fall. A row
gives one line per period in which it was watched, so a customer who is still
there counts as "not yet" for as long as is known and for nothing after that.

```text
cut time into at most 30 periods with about equally many events
for each row and each period in which it was watched:
    answer ← whether the event happened in this period
    weight ← share of the period that was watched, or 1 if it happened
keep every line with the event and a weighted sample of the others
train the classifier on (inputs, period) → answer
chance that it hasn't happened by t ← product of (1 − chance) up to t
```

The errors of the resulting chances are averaged with larger weights for rows
still watched, to make up for those that weren't
([Graf and others](https://pubmed.ncbi.nlm.nih.gov/10474158/)).
See the [tests](../tests/test_survival_numbers.py).

## How do table models use a photo or a long text?

A photo becomes hundreds of numbers and a text thousands of word counts, more
than most table models use well. [Falak](../src/falak_ml/tables/_media_heads.py)
turns each into a few predictions of the answer, called
[stacking](https://doi.org/10.1016/S0893-6080%2805%2980023-1).

```text
for each test block, with the other rows as training rows:
    for training row i: input[i] ← ridge fit without i's fifth of the rows
    for test rows: input ← ridge fit on all training rows
    keep copies of a file in the same block and in the same fifth
drop the column if quick models do no better with these inputs
```

See the [tests](../tests/test_media_heads.py).

## How do sampled shares keep summing to one?

A Dirichlet forecast moves the latest shares and learns one precision for
each lead. Dividing gamma draws by their total keeps every path on the
simplex, and each block starts from the shares sampled in the last one.

```text
for each block:
    expected ← softmax(log(last shares) + network change)
    alpha ← expected × precision
    draw one gamma value per series with shape alpha
    shares ← draws ÷ sum of draws
    last shares ← shares on the final date
```

See the [implementation](../src/falak_ml/forecast/_joint_neural_simplex.py)
and [tests](../tests/test_forecast_joint_simplex.py).

## When does a model beat an unchanged value?

[`compare_no_change`](../src/falak_ml/forecast/no_change.py) averages
losses per forecast date, then estimates their long-run variance with
[cosine transforms](https://doi.org/10.1080/07350015.2018.1506926) (Lazarus,
Lewis, Stock and Watson, 2018).

```text
gap ← mean over series and leads of model loss − no-change loss, per date
waves ← dates ÷ 4, or 0.41 × dates^(2/3) when forecast windows overlap
error ← √(mean squared cosine coefficient of gap over waves ÷ dates)
p ← two-sided Student t probability of mean gap ÷ error with waves degrees
winner ← mean gap < 0 and Holm-adjusted p < 1 − confidence
```

With 8 to 60 dates and heavy-tailed noise, it raised a false alarm in 4%
to 7% of [simulated tests](../tests/test_forecast_no_change.py).

## When does a report say that a model can't be trusted?

[`trust_report`](trust-report.md) fails a check only on clear evidence.

```text
shuffled ← retrain with each series' targets in random order
    fail if median gain over a constant guess > 5% and mean gain > 99% margin
ranges ← for each date, a range from earlier errors only
    fail if 80% − share held > 5% and above its 95% margin over dates
seeds ← standard deviation of forecasts over 3 seeds ÷ usual error; fail if > 50%
untouched ← fail if log error > mean + t × spread × √(1 + 1 ÷ past windows)
```

See the [implementation](../src/falak_ml/forecast/_trust_checks.py) and
[tests](../tests/test_trust_report.py).

## Why did a forecast change?

[`explain_change`](why-it-changed.md) divides the difference between two
forecasts among newer data, corrected data, edited inputs and changed models.

```text
for each order of the reasons that apply
    mixture ← everything from the old forecast
    for reason in order
        take the ingredient of this reason from the new forecast
        part[reason] += forecast of the mixture − forecast before the swap
part ← part ÷ number of orders
```

The parts add up to the change because every order starts at the old forecast
and ends at the new one. See the
[implementation](../src/falak_ml/forecast/_change_worlds.py) and
[tests](../tests/test_forecast_why_changed.py).

## How do several recommendation methods share one list?

[Learned chances](../src/falak_ml/recommend/_chances.py) order the items that
several methods suggest to a customer.

```text
hold the latest tenth of the events back
train every method on the events before it
for customers who came back
    items ← the best 50 of each method, without those already bought
    inputs ← score and place in every method, how popular and new the item
             is, how active the customer is, columns of the item table
    for each action
        chance ← average of a linear model and small trees, trained on
                 whether the customer did it in the part held back
train every method again on all events
score of an item ← sum over actions: chance × worth of the action
```

Counts and ages are inputs relative to the number of events, because they grow
with the history and the chances don't.

See the [steps](../src/falak_ml/recommend/_steps.py) and
[tests](../tests/test_recommend_pipeline.py).
## When are groups in data real?

[`GroupFinder`](groups.md) looks for gaps on rows that did not shape the
groups. Every method and number of groups takes the same test.

```text
for 3 random halvings, both ways round:
    fit on one half, place the other half in its groups
    for each pair of groups, on the other half:
        middle ← rows between the groups, where the first half was emptiest
        sides ← rows in the inner half of each group
        surety ← binomial z-score that middle is emptier than both sides
    keep the least sure pair
stability ← mean adjusted Rand index between the groups of two halves
real ← mean surety × √2 ≥ 1.2 and stability ≥ 0.5
answer ← finest real division that respects any with twice its surety,
         or "no clear groups"
```

With categories, the middle must also be emptier than after shuffling them. No
false alarm was raised in 475 [made-up data sets](groups.md#how-often-is-it-right)
without groups. See the [implementation](../src/falak_ml/groups/_compare.py)
and [tests](../tests/test_groups_choice.py).

## Deflated Sharpe variance floor

For a per-observation Sharpe ratio S, skewness g and Pearson kurtosis K,
Bailey and López de Prado's
[Deflated Sharpe Ratio](https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf)
uses the variance factor `1 − g S + (K − 1) S² / 4`. The Gaussian case
(g = 0, K = 3) gives `1 + S² / 2`.

When K exceeds 3, [`_variance_factor`](../src/falak_ml/stats/dsr_pbo.py)
uses the larger of the published factor and the Gaussian value. This floor
is a conservative departure from the paper. In a heavy-tailed sample, an
unstable skewness estimate can cancel the kurtosis adjustment, shrink the
standard error and overstate confidence in a Sharpe ratio above the null
benchmark. The floor limits that effect. The function also falls back to
the Gaussian value for any nonpositive variance factor.

## How wide is a range?

[Shared errors](../src/falak_ml/forecast/_scaled_errors.py) set the
ranges of a `Predictor`. One series rarely has enough past errors of its own,
and raw errors of series that differ in size don't mix.

```text
for each series and step ahead
    size ← average past error, recent ones first, pulled toward the size
           usual for all series
    ratio of a past error ← error / size without the dates it overlaps
low, high ← ranks of all ratios, counting a window as three errors at most
range ← forecast + size × (low, high)
```

Leaving a window out of its own size keeps a large error from looking normal.
When the ratios are few or extreme, a normal distribution limits the ranks.

## Which inputs does an automatic forecast keep?

[Automatic runs](../src/falak_ml/forecast/_auto_trials.py) of
[`auto`](auto.md) drop inputs that leak or don't help.

```text
known ← columns filled in for every future date
past ← other columns that change over time
remove every input that gives the answer away
history ← rows before the dates that measure the final error
for each set in none, known, past, known and past
    error(set) ← lowest error of the pooled models on past dates of history
keep the set with the lowest error, the earlier one in a tie
```

The dates that set the ranges are not used here, so choosing inputs can't make
the reported ranges look better than they are.
## What did an event change?

[`event_effect`](test-by-region.md) chooses its method, and the width of its
range, on events that never happened.

```text
pretend events ← same length, at places without the event and at earlier dates
for each method
    ratios ← effect found in each pretend event / misfit before it
    error ← usual size of those effects
method ← the one with the smallest error
range ← effect ± misfit before the real event × rank of the ratios
```

[`plan_region_test`](test-by-region.md) rehearses a test on past windows in the
same way. Half of the windows choose the regions and the other half measure the
error, then the halves swap roles.

## What did ad spend bring?

[`spend_effect`](marketing-spend.md) draws thousands of explanations of the
sales that fit about equally well. The spread between them gives the ranges.

```text
shapes ← every pair of delay and leveling off, 484 per channel
repeat in 64 chains
    for each channel
        left ← sales − trend and seasons − other channels
        shape ← drawn by how well its best size fits what is left
        size ← drawn from a normal curve cut off at zero
    noise and its echo ← drawn from the errors
```

Trend and seasons are integrated out exactly, and the products of all shapes are
computed once, so a draw costs little.

## Online coverage feedback

[Adaptive conformal inference](https://arxiv.org/abs/2106.00170) by Gibbs
and Candès adjusts the miscoverage level after observing coverage. The
[online controller](../src/falak_ml/conformal/online_aci.py) uses
coverage error with a positive sign when coverage exceeds the target.
Its proportional and derivative terms draw on Angelopoulos, Candès and
Tibshirani, [Conformal PID Control for Time Series Prediction](https://proceedings.neurips.cc/paper_files/paper/2023/hash/47f2fad8c1111d07f83c91be7870f8db-Abstract-Conference.html) (NeurIPS 2023).

```text
error ← observed coverage − target coverage
integral ← integral + gamma × error
change ← 0 on the first update, otherwise error − previous error
alpha ← integral + k_p × error + k_d × change
previous error ← error
range ← infinite if alpha ≤ 0, otherwise the usual one at level alpha
```

The proportional term responds to the current error. The derivative term
responds to its change since the last update. Setting both gains to zero
leaves only the integral update. With a finite window, the controller
recomputes the integral from nominal miscoverage plus gamma times the sum
of recent errors.

Alpha has no bounds unless you set them. The proof that misses stay at their
target over time needs an infinite range now and then, which a lower bound
rules out.

## Ranges that correct themselves

[Live ranges](../src/falak_ml/forecast/_live_ranges.py) start from the same
sizes as [above](#how-wide-is-a-range), then follow what happened. The step
for hits and misses is adaptive conformal inference applied to the width.

```text
at each new forecast, for each series
    size ← average of its live errors, recent ones first, pulled toward its
           size in training
    log width ← log width + step × level for each outcome outside its range
                log width − step × (1 − level) for each one inside
    range ← forecast + size × width × (low, high ranks of all past ratios)
```

## Switch to a new model

A [model trial](../src/falak_ml/forecast/_always_valid.py) can be read every
day without raising the chance of a false answer, because it follows a bet
instead of a p-value.

```text
gain on a date ← (1 − smallest gain) × live error − new error
for each date, in the order in which outcomes were complete
    t ← average gain / its error, allowing for overlapping forecasts
    z ← normal value that is as rare as t
    wealth ← average of exp(d × √n × z − n × d² / 2) over likely gains d > 0
    switch once wealth reaches 1 / (1 − confidence)
keep the live model once the same bet on the opposite side wins
```

Ville's inequality limits the chance that such a bet ever reaches 20 to 5% if
there is no gain. Overlapping windows and short histories make this
approximate. The [guide](model-trial.md) lists the measured rates.
