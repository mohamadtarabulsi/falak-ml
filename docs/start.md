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
  3  Can the other columns predict left?
  4  Which rows are alike?
  5  Did a discount, campaign or treatment change something?

Type a number, or press Enter for 1:
```

The likeliest question comes first, so pressing Enter is enough. You don't need
to rename columns, choose models or read another guide.

This needs version 0.7.1. Until it is on PyPI,
[install the newest code from GitHub](install.md#install-from-github).

## What happens after you press Enter

For a forecast or a prediction, it does all of this without asking:

1. It reads the columns, repairs what it can and lists what it changed.
2. It looks for columns that give the answer away.
3. It trains several kinds of models and mixes them if that helps.
4. It tests them on rows or dates they never saw, beside a simple guess.
5. It writes a report in plain words.
6. It saves the model with every table in a new folder.

If the models are no better than the simple guess, the report says so.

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
| Any other table | [Can the other columns predict this one?](tables.md) |

It goes by the names of the columns and by their values. A guess can be wrong,
so it prints the command before it starts. Pick another number, or answer with
the name of another column.

## Without questions

Name the question to skip the typing, for example in a script:

```sh
falak-ml churn.csv --answer 1 --output results
```

Without a terminal and without `--answer`, it trains nothing. It prints the
command for each question instead. Every command has more options, such as
`falak-ml table --help`, and [advanced mode](advanced.md) leaves each choice of
a forecast to you.
