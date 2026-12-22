# Let Claude or ChatGPT run Falak

Ask in your own words: "How much will each store sell next week? Use
sales.csv." The assistant runs Falak ML on your computer and explains the
result. You need no Python and no commands after the setup.

Falak ML itself sends nothing anywhere. The assistant does see the answers:
column names, the first rows, the report and part of the forecast. They go to
the company behind the assistant, like anything else that you type there. Allow
only folders with tables that you may share with it.

## Claude Desktop

1. Download the file that ends in `.mcpb` from the
   [latest release](https://github.com/mohamadtarabulsi/falak-ml/releases/latest).
2. In Claude, open **Settings**, then **Desktop app**, and press **Manage**
   next to **Extensions**. Drag the file onto that page and press **Install**.
3. Choose the folders with your tables and turn the extension on.

The installation also gets Python and all packages. It downloads about 300 MB
and needs 1 GB of free space.

## Claude Code

[Install uv](install.md), then Falak ML with support for assistants:

```sh
uv tool install --python 3.14 "falak-ml[assistant]"
```

Type these two lines in Claude Code and start it again:

```text
/plugin marketplace add mohamadtarabulsi/falak-ml
/plugin install falak-ml@falak
```

Claude can now use the tables in the folder where you started it. The plugin
also teaches it to check a table first and to say what it assumed.

## ChatGPT and other programs

ChatGPT in a browser or on a phone connects only to online servers, so it can't
use Falak on your computer. The ChatGPT desktop app and Codex can. Install Falak
ML with uv as above and ask where it is:

```sh
uv tool dir --bin
```

In the ChatGPT app, open **Settings**, **MCP servers**, **Add server** and
**STDIO**. Enter that folder followed by `/falak-ml` as the command, and
`serve`, `--folder` and the folder with your tables as arguments. For Codex:

```sh
codex mcp add falak-ml -- ~/.local/bin/falak-ml serve --folder ~/Documents/sales
```

Other programs that use the
[Model Context Protocol](https://modelcontextprotocol.io) need the same command
and arguments. Always give the full path. Repeat `--folder` for more folders.

## What you can ask

| You ask | The assistant uses |
| --- | --- |
| "Which tables do I have here?" | `list_files` |
| "What is in sales.xlsx, and is anything wrong with it?" | `look_at_file` |
| "Can next month's sales be forecast at all?" | `can_predict` |
| "Forecast the next three months for each store." | `forecast_file` |
| "New rows came in. Same forecast again, for 4 weeks." | `forecast_with_settings` |
| "Which customers will leave? The new ones are in the sheet Open." | `predict_column` |
| "How good was the plan in plan.xlsx?" | `check_forecast` |
| "Did the coupon work? Which customers are alike? What should I order?" | `list_questions` and `answer_question` |
| "How would I do this in Python?" | `find_guide` |
| "Explain that report. Show me the rows for the airport." | `open_result` |

A long forecast can take minutes. The assistant then uses `wait_for_run`, and
`stop_run` if you change your mind.

## Read the answer

Every run saves a new folder beside your table, such as `sales-forecast`. It
holds the full report, the forecast as a CSV file for Excel, every repaired
value and the settings. A good answer tells you:

- **What was assumed.** Which column holds the dates, what was forecast, which
  rows were repaired, on which weekdays you are closed. If something is wrong,
  say so and ask again.
- **The error on past dates, beside a simple guess.** "Missed by 8%, which is
  27% less than repeating last week." If Falak did not beat the simple guess,
  use the simple guess. The same goes for the average of the past.
- **A range.** About 8 of 10 real values should land in it, date by date.
- **The chance of each answer,** if you asked for yes or no instead of a
  number. `predictions.csv` then has a column such as `chance of Yes`. Sort by
  it to find the customers at risk. Many of them are still predicted to stay.
- **What to check.** The report on a predicted column can list doubts under
  "Please check". An input can be blank in every row to predict, for example, or
  amounts can be in two currencies.

[Read the report](auto.md#read-the-report) explains each line. If a number of
the assistant isn't in the folder, trust the folder.

## What it can't do

- It reads and writes only inside the allowed folders. Hidden files and links
  that lead out of them are refused, also if a table names photos in them.
- It never deletes or replaces a file, and never opens a saved model.
- It loads nothing from the internet. Start it with `--allow-web` if it may read
  tables from https addresses.
- Tables over 200 MB are refused. Use daily totals instead of single orders.
- Text in a table can try to give the assistant orders. Falak marks everything
  that comes from your file as data, but no mark stops every trick. Be careful
  with tables from strangers. Names in them that start with `=` also run as
  formulas when you open a result in Excel.

## Try the tools from Python

The same tools work from your own program. Install Falak ML in its Python with
`python -m pip install "falak-ml[assistant]"`, and make
[the practice table](auto.md#get-a-table).

```python
import asyncio

import mcp

server = mcp.StdioServerParameters(command="falak-ml", args=["serve"])


async def main():
    async with mcp.Client(server) as client:
        question = {"file": "sales.csv", "horizon": "1 week", "quality": "fast"}
        answer = await client.call_tool("forecast_file", question)
        found = answer.structured_content
        while found["status"] == "running":  # After 45 seconds.
            answer = await client.call_tool("wait_for_run", {"run": found["run"]})
            found = answer.structured_content
        print(found["from_file"]["report"])


asyncio.run(main())
```

```text
Sales, 2026-06-30 to 2026-07-06, 2 series
=========================================
On 13 past dates the same models missed by 7.626 on average, or 5% of the usual
size. That is 59% less than repeating last week.

What was done
- Dates: Date (holds dates)
- Forecast column: Sales (is the only column of numbers)
- One forecast for each: Store (separates rows of the same date)
- Inputs known ahead: Promotion (filled in for every future date)
- Models used: ridge (linear) 60%, extra_trees (decision trees) 40%
- Fixed 2 x code that stands for a missing value
```

`falak-ml serve --http 8765` keeps the server running for several programs of
this computer. It prints an address and a token that each program must send.
Other computers can't reach it.

## If it does not work

- **The extension does not start.** Check that every chosen folder still
  exists. The reason is in the log, in `~/Library/Logs/Claude` on a Mac and in
  `%APPDATA%\Claude\logs` on Windows.
- **"spawn ... ENOENT".** The program did not find the command. Use its full
  path.
- **You want the newest version.** Run `uv tool upgrade falak-ml`, or install
  the newest `.mcpb` file.
