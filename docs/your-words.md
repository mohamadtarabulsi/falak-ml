# Say what you want to know

Write your question behind the file name. You don't have to know which column
holds the answer.

```sh
falak-ml customers.csv "who will leave?"
```

```text
customers.csv: 900 rows and 5 columns.

You want to know: who will leave?
That is the column left (your words fit it, 96% sure).
Trained as well, in case: plan, tenure.

Training on left
left: right in 87% of rows, a simple guess (no) in 71%.
  Filled in 60 blank cells: left/predictions.csv
...
```

It trains models for the column that your words fit best, and for the next two
in case you meant another one. Row numbers and long texts are left out, as no
model here can learn them. The folder, the time limit and the report are
those of [a run that tries every column](every-column.md#what-the-folder-holds).

This needs version 0.10.0 or later.

## Install the reader

A small language model reads your question. It needs a few more libraries:

```sh
python -m pip install --upgrade "falak-ml[forecast,words]"
```

If you [installed Falak ML with uv](install.md), use
`uv tool install --python 3.14 "falak-ml[forecast,excel,words]"`.

The first question downloads the model, which is 200 MB. After that it needs no
internet and no graphics card, and reads a question in less than a second. Your
question and your file stay on your computer.

Without the reader, only words that your question shares with a column name
count. The command says so if it couldn't be downloaded.

## How often it is right

We asked 256 questions about 128 public tables that the model had never seen.
Each table had about 16 columns. Another language model wrote the questions, for
example "is this result likely to be a fluke" for a column called `P-value`.

| | Questions | The first column was right | One of the three was |
| --- | ---: | ---: | ---: |
| All questions | 256 | 77% | 88% |
| The model was more than 90% sure | 179 | 90% | 96% |
| It was less sure | 77 | 45% | 68% |

So look at the line that names the column. If the model is less than 90% sure,
it says "I'm not sure which column that is". In a terminal it then shows the
three best guesses, and you pick one or type another name. `--ask` always asks.
So in 248 of the 256 questions (97%), a terminal either trains the right column
or asks you for it.

On 654 other questions, shared words alone found the right column first in 34%,
and the model in 90%. The language model that wrote those also wrote the ones it
learned from, so they were easier than the 256 above.

## Name the column to be certain

A name needs no reading. Falak ML then trains this column alone:

```sh
falak-ml customers.csv "left"
```

## Ask about the future

If the table has a date and a number per row, you get a forecast. Say how far
ahead it should look:

```sh
falak-ml daily.csv "how much will we sell in the next 2 weeks?"
```

Tomorrow, next month and in 3 days work as well. Without such words, Falak ML
[picks a length that fits the table](auto.md).

## Ask for something other than a column

Some questions have no column as their answer. These words lead to the command
that answers them, if the table fits:

| You write | You get |
| --- | --- |
| "group my customers", "who is alike?" | [Groups](groups.md) |
| "find strange orders" | [Unusual rows](unusual.md) |
| "clean this file" | [A clean copy](cleaning.md) |
| "what should each customer see next?" | [Recommendations](recommend.md) |
| "did the discount work?" | [What a change brought](effects.md) |
| "how much should I order?" | [An order plan](order-plan.md) |

Any other question is about a column. [Every question
that Falak ML answers](start.md#everything-else-it-can-do) can also be picked
from a list with `falak-ml customers.csv --ask`.

## Let a larger model read the question

If you run open models with [Ollama](https://ollama.com),
[LM Studio](https://lmstudio.ai) or a similar program, one of those can read the
question instead. For Ollama:

```sh
ollama pull qwen3.5:9b
export FALAK_ML_READER=http://localhost:11434/v1
export FALAK_ML_READER_MODEL=qwen3.5:9b
falak-ml customers.csv "who will leave?"
```

It sees the columns twice, in two orders. If it picks the same one both times,
that counts as sure.

We asked Qwen3.5-9B the same 256 questions as above. The column that it named
first was right in 82%, and the right one was among its three in 95%. It was
sure in 197 of them. There, its first column was right in 95%, and one of the
three in 98%.

The model reads the column names, three values of each column and your question.
They stay on your computer if the address is one of its own.

## Use it without internet

Copy the two files `reader.onnx` and `tokenizer.json` from
[the model's page](https://huggingface.co/mohamadtarabulsi/falak-ml-reader) into
a folder, and name the folder:

```sh
export FALAK_ML_READER=/models/reader
```

In PowerShell, write `$env:FALAK_ML_READER = "C:\models\reader"`.

## Limits

- The model learned from English questions. Others may work, but we didn't test
  them.
- A question about something that no column holds still gets the closest columns.
  The command says "no column seems to hold it".
- It reads the file name, the column names and three values of each column. A
  name such as `x17` tells it nothing.
