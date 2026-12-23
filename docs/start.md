# Put in your data and get a finished model

Give Falak ML a table. It works out what the table can answer, and does the
rest by itself.

```sh
falak-ml churn.csv
```

```text
churn.csv: 900 rows and 5 columns.

What do you want to know?
  1  What belongs in the 60 blank cells of left?
  2  When will it happen? left says if it did and tenure the time
  3  Which rows are alike?
  4  Which rows are unusual?
  5  Did a discount, campaign or treatment change something?
  6  Can the other columns predict plan or tenure or calls?
  7  Is a model that I already have right about these rows?
  8  Something else. Describe it and get the command or guide

Type a number, or press Enter for 1:
```

The likeliest question comes first, so pressing Enter is enough. You don't need
to rename columns, choose models or read another guide.

This needs version 0.7.1 or later. [Install or update it](install.md) with
`python -m pip install --upgrade "falak-ml[forecast,excel]"`.

## Pick the column to predict

A table can't say what you want to know. One about homes can predict the rent or
how long a home stays listed. So a prediction shows the three best guesses
first. Type a number, the name of any other column, or press Enter:

```text
Which column should it predict?
  1  rent
  2  distance
  3  days_listed
Other columns: rooms, garden
Type a number or a name, or press Enter for rent:
```

In 70 public tables whose owners named the answer, the first guess was right in
40 and one of the three in 50.

## What happens after you press Enter

For a forecast or a prediction, it does all of this without asking:

1. It reads the columns, repairs what it can and lists what it changed.
2. It looks for columns that give the answer away.
3. It trains several kinds of models and mixes them if that helps.
4. It tests them on rows or dates they never saw, beside a simple guess.
5. It writes a report in plain words.
6. It saves the model with every table in a new folder.
7. It writes down every decision with its reason.

If the models are no better than the simple guess, the report says so.

## See why it chose what it chose

Before it starts, it names the columns it picked and why. Afterwards the folder
holds `decisions.csv`, with one row for each decision:

| decision | choice | by | reason | instead |
| --- | --- | --- | --- | --- |
| Column to predict | churned | Falak ML | its name is a usual one, it has two values | plan |
| Column customer_id | left out | Falak ML | counts the rows | |
| Models used | linear 100% | Falak ML | the lowest error of the models on rows they weren't trained on | ensemble, catboost |

If you typed an answer yourself, the row says so, and `instead` holds the other
suggestions. So a colleague can check a result without asking you.

## What it recognizes

| Your table | First question |
| --- | --- |
| Sales, visits or prices by date | [What comes next?](auto.md) |
| Customers or loans, some without an answer | [What belongs in the blank cells?](tables.md) |
| Customers with the time so far and whether they left | [When will it happen?](survival.md) |
| Customers with and without a discount | [Did it change the sales?](effects.md) |
| Sales beside the spend on each channel | [What did each channel add?](marketing-spend.md) |
| Who bought what and when | [What should each customer see next?](recommend.md) |
| Past forecasts beside the outcome | [Were they any good?](check-forecasts.md) |
| The forecasts of two models | [Is the new one better?](model-trial.md) |
| Trades, daily results or the value of an account | [Is it skill or luck?](check-strategy.md) |
| Prices of prediction markets or scores, and what happened | [Are the chances honest?](check-chances.md) |
| Prices of a share, coin or fund | [How much could be lost on a bad day?](price-risk.md) |
| Prices of options | [What do they expect?](option-chains.md) |
| Bids and asks of an order book | [Do they tell the next move?](order-books.md) |
| Any other table | [Can the other columns predict this one?](tables.md) |
| Numbers without a likely answer | [Which rows are alike?](groups.md) |
| A model that Falak ML saved | [What does it predict for new rows?](saved-models.md) |

It goes by the names of the columns and by their values. If it can't tell which
column matters to you, it asks. A guess can be wrong, so it prints the command
before it starts. Pick another number, or answer with the name of another column.

We tried it on the column names of 181 tables that people often have, with an
expert's choices beside them. The first question was the right one on 52 of the
58 tables that no rule was written for. The
[list and the test](https://github.com/mohamadtarabulsi/falak-ml/blob/main/benchmarks/auto_choices.py)
are public.

The column to predict is harder, because every column can be a fair question. On
70 other public tables whose owners name the column they meant, it was the first
guess on 40 and among the three guesses on 50.

## Everything else it can do

A table with dates also offers these:

- [Is a forecast worth it?](can-it-be-predicted.md) It answers in seconds.
- [How much should I order?](order-plan.md) It needs a second table with the
  stock.
- [Which shops or products are alike?](groups.md)
- [Which days are far from usual?](unusual.md)
- [Is the data clean?](cleaning.md) It repairs what it can and lists every
  change.
- [Did something that started in some shops work?](effects.md)
- [Where should I try something new first?](test-by-region.md) It plans a fair
  test.
- [Can I decide every setting?](advanced.md)

The last entry of every list is *Something else*. Type what you want to do, in
your own words, and it names the command or the guide. This works without a
file, too:

```sh
falak-ml find days when a product was sold out
```

## Without questions

Name the question to skip the typing, for example in a script:

```sh
falak-ml churn.csv --answer 1 --output results
```

Without a terminal and without `--answer`, it trains nothing. It prints the
command for each question instead. Every command has more options, such as
`falak-ml table --help`, and [advanced mode](advanced.md) leaves each choice of
a forecast to you.
