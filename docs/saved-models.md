# Open a saved model and use it again

Every command that trains a model saves it as `model.falak` or under a similar
name. Give that file to Falak ML to see what you can do with it.

```sh
falak-ml churn-table/model.falak
```

```text
churn-table/model.falak: This is a model that predicts one column of a table.

What do you want to know?
  1  What does it predict for new rows?
  2  Is it still right? Needs later rows with the answers
  3  What did it find? Shows its report
  4  Something else. Describe it and get the command or guide
```

## Predict new rows

```sh
falak-ml use churn-table/model.falak --new customers.csv --trusted
```

This writes `predictions.csv` into a new folder.

| Saved by | What you get for new rows |
| --- | --- |
| `falak-ml table` | The prediction with chances, or with a low and a high value |
| `falak-ml time-to-event` | The chance that it happens by some times |
| `falak-ml recommend` | What each of these customers should see next |
| `falak-ml groups` | The group that each row belongs to |
| `falak-ml effect --who` | The rows ordered by how much a treatment helps |
| `falak-ml auto` | A forecast that starts from the newest rows |

A forecast has to start from the latest sales, so its models learn again with
the `settings.json` beside the model. The other files are used as they are.

## Check whether it is still right

Customers change, and a model from last year may no longer fit. Once you know
what really happened, check it:

```sh
falak-ml check-model churn-table/model.falak later.csv --trusted
```

The report says how good the model is on these rows and what has moved since.
[Check a model](check-a-model.md) explains each line.

## Why it asks whether you trust the file

Opening a model can run code that its author put inside. That holds for most
model files, also for those of other libraries. Only open files from people you
trust. Forecasts from `falak-ml auto` are plain data, so they open without the
question.
