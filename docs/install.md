# Install Falak ML

New to Python? Pick your system below and copy each line into the terminal.
You don't need to install Python first. The first step installs
[uv](https://docs.astral.sh/uv/), a free tool that downloads the right Python
and keeps Falak ML apart from everything else on your computer.

[Windows](#windows) · [macOS](#macos) · [Linux](#linux) · [I already use Python](#i-already-use-python)

To try Falak ML without installing anything, open the
[forecasting notebook in Colab](https://colab.research.google.com/github/mohamadtarabulsi/falak-ml/blob/main/examples/forecast.ipynb).

## Windows

1. Press the Windows key, type `PowerShell` and press Enter.
2. Paste this line with a right-click and press Enter:

   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

3. Close the window and open PowerShell again, so that it finds uv.
4. Install Falak ML with Excel support:

   ```powershell
   uv tool install --python 3.14 "falak-ml[forecast,excel]"
   ```

5. Go to your Downloads folder and get a file to practice on:

   ```powershell
   cd Downloads
   curl.exe -o daily.csv https://raw.githubusercontent.com/mohamadtarabulsi/falak-ml/main/examples/daily.csv
   ```

Now [make your first forecast](#make-your-first-forecast).

## macOS

1. Press Command and Space, type `Terminal` and press Return.
2. Paste this line and press Return:

   ```sh
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

3. Close the window and open Terminal again, so that it finds uv.
4. Install Falak ML with Excel support:

   ```sh
   uv tool install --python 3.14 "falak-ml[forecast,excel]"
   ```

5. Go to your Downloads folder and get a file to practice on. If macOS asks
   whether Terminal may open the folder, allow it.

   ```sh
   cd ~/Downloads
   curl -o daily.csv https://raw.githubusercontent.com/mohamadtarabulsi/falak-ml/main/examples/daily.csv
   ```

Now [make your first forecast](#make-your-first-forecast).

## Linux

1. Open a terminal. On Ubuntu and Debian, first install curl with
   `sudo apt install curl`.
2. Install uv, then close the terminal and open it again:

   ```sh
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

3. Install Falak ML with Excel support:

   ```sh
   uv tool install --python 3.14 "falak-ml[forecast,excel]"
   ```

4. Get a file to practice on:

   ```sh
   cd ~/Downloads
   curl -o daily.csv https://raw.githubusercontent.com/mohamadtarabulsi/falak-ml/main/examples/daily.csv
   ```

## Make your first forecast

`daily.csv` holds 91 days of made-up sales of two stores. This line forecasts
the next week, and is the same on every system:

```sh
falak-ml auto daily.csv --horizon "1 week"
```

After about ten seconds it prints how far off the forecast usually is, and why
it chose each setting. The forecast itself is in the new folder
`daily-forecast`, in `forecast.csv`, which opens in Excel. The next run needs a
new folder name, such as `--output second-forecast`.

For your own data, save a table with a date column and a number column as
`.xlsx` or `.csv` in the same folder and use its name instead of `daily.csv`.
Put a name with spaces in double quotes, as in `"my sales.xlsx"`.
[Forecast a spreadsheet](auto.md) explains the result.

## If something goes wrong

### The terminal doesn't know uv or falak-ml

The message is `not recognized` on Windows and `command not found` on macOS
and Linux. A terminal only finds programs that were there when it opened, so
close it and open a new one. If that doesn't help, run
`uv tool update-shell` and open a new terminal once more.

### No such file or directory

`No such file or directory: 'sales.xlsx'` means that the terminal is looking in
another folder. Type `cd` and a space, drag the folder that holds the file onto
the terminal window and press Enter. Then run the command again. `dir` on
Windows and `ls` on macOS and Linux list the files it can see. Check the ending
too: Windows hides it, so `sales.xlsx` can really be `sales.xlsx.csv`.

### Building or compiling a package

If the install stops for minutes at `Building`, `Preparing metadata` or
`Failed to build`, your Python is too new for one of the packages.
[Some extras](#python-315) have no ready-made downloads for Python 3.15 yet.
Keep `--python 3.14` in the command. With pip, make the environment with
[Python 3.14](https://www.python.org/downloads/) instead.

## Use it in your own Python code

Save this as `first_forecast.py` next to `daily.csv`:

```python
from falak_ml import forecast

sales = forecast.Predictor(horizon=7, freq="D").fit("daily.csv", windows=(3, 2))
print(sales.leaderboard()[["model", "mae", "n_misses"]])
print(sales.predict())
```

Then run it. uv brings Falak ML along:

```sh
uv run --python 3.14 --with "falak-ml[forecast]" first_forecast.py
```

## Update or remove it

```sh
uv tool upgrade falak-ml
uv tool uninstall falak-ml
```

## I already use Python

Use Python 3.11 to 3.15. Make an environment for the project and install from
[PyPI](https://pypi.org/project/falak-ml/):

```sh
python -m venv .venv
```

Activate it with `.venv\Scripts\activate` on Windows or
`source .venv/bin/activate` on macOS and Linux, where the first command may be
`python3`. Then choose the install that matches your work:

| What you want to run | Command |
| --- | --- |
| Leakage checks, walk-forward splits and model cards | `python -m pip install falak-ml` |
| [Train a classifier from CSV](training.md) | `python -m pip install "falak-ml[train]"` |
| [Predictor](predictor.md) and the [forecasting models](forecast-catalog.md) | `python -m pip install "falak-ml[forecast]"` |

- Use double quotes. The Windows Command Prompt passes single quotes on to
  pip, which then reports an `Invalid requirement`.
- `externally-managed-environment` means that no environment is active, so pip
  refuses to change the Python that belongs to Linux or Homebrew.
- If the terminal doesn't know `falak-ml`, `python -m falak_ml` does the same.

## Install from GitHub

Clone the repository to use changes made since the last release or run
the guides from one directory. Use a fresh environment with Git installed.

```sh
git clone --depth 1 https://github.com/mohamadtarabulsi/falak-ml.git
cd falak-ml
python -m pip install ".[forecast]"
```

## Files that the guides read

Some guides read files such as `examples/daily.csv` or run a script from
`examples` or `benchmarks`. Those files are not part of the package. Get them
with the `git clone` command above, or [download everything as a
ZIP](https://github.com/mohamadtarabulsi/falak-ml/archive/refs/heads/main.zip).
Then run the guide in the unpacked folder, which the guides call the
repository root. Your own files need none of this.

## Choose extras

Add an extra to the package name, as in
`python -m pip install "falak-ml[columnar]"`. Combine extras with commas, for
example `"falak-ml[columnar,diagnostics]"`. Each extra below pulls in the
forecasting dependencies.

| Workflow | Extras to choose from |
| --- | --- |
| [CSV, pandas and custom models](forecast-panel.md) | `forecast` |
| [Parquet, Arrow and Polars](input.md#parquet-arrow-and-polars) or [xarray](components.md) | `columnar` or `xarray` |
| [Questions in your own words](your-words.md) | `words` |
| [Claude or ChatGPT on your computer](assistant.md) | `assistant` |
| [Excel files](input.md) or [files in cloud storage](input.md#read-and-save-in-cloud-storage) | `excel` or `cloud` |
| [Holidays](events.md), [exchange calendars](trading-calendar.md) or [diagnostic plots](diagnostics.md) | `holidays`, `calendars` or `diagnostics` |
| [Prophet and TBATS](classical.md) or [StatsForecast models](statsforecast-models.md) | `prophet`, `tbats` or `statsforecast` |
| [Neural forecasting](neural.md) | `forecast` and a separate PyTorch install for your hardware |
| [NeuralForecast architectures](neuralforecast-models.md) | `neuralforecast` |
| [Chronos](chronos.md), [TimesFM](timesfm.md) or [TimesFM 3](timesfm3.md) | `chronos`, `timesfm` or `timesfm3` |
| [PatchTSTFM](patchtstfm.md), [T0](t0.md) or [TiRex](tirex.md) | `patchtstfm`, `t0`, `tirex` or `tirex2` |
| [Toto](toto1.md) or [Toto 2](toto.md) | `toto1` or `toto` (Toto 2 requires Python 3.12+) |
| [Independent series](independent.md) or [pooled training with Dask](forecast-pooled.md) | `distributed` or `pooled` |
| [Polars, Dask and Optuna](polars-search.md) | `platform` |
| [Ray](ray-pooled.md) or [Spark](spark-pooled.md) | `ray` or `spark` (Spark also needs Java) |
| [Tables without dates](tables.md) | `tables`, or `table-models` for pretrained models |
| [Photos](photos-and-documents.md) or [documents and long texts](photos-and-documents.md) as inputs | `images`, `documents` or `sentences` |
| [Option chains](option-chains.md) | `options` |
| [Recommendations](recommend.md) | `recommend`, or `recommend-order` for models that read the order of purchases |
| [Export a network](onnx.md) or [track experiments](mlflow.md) | `onnx` or `mlflow` |

**On a Mac**, LightGBM also needs OpenMP, which macOS doesn't include. Install
it with [Homebrew](https://brew.sh): `brew install libomp`. Without it, Falak ML
says so and continues with its other models. The extras `tables`, `pooled` and
`platform` bring LightGBM.

### Python 3.15

`forecast`, `excel` and most other extras run on Python 3.15. These wait for
packages without ready-made downloads for it, so use Python 3.14 for them:

- `tables`, `assistant`, `table-models`, `images`, `documents` and `sentences`
- `neuralforecast`, `prophet`, `statsforecast`, `tbats` and `toto`
- `onnx`, `ray`, `recommend` and `spark`

Predictions from tables run on 3.15 without CatBoost:
`python -m pip install "falak-ml[forecast]" lightgbm`.

### pandas 2 or pandas 3

Falak ML runs on pandas 2, from 2.2.1, and on pandas 3. The extras
`statsforecast`, `toto` and `spark` install pandas 2, because their packages
don't support pandas 3 yet.

A model saved with pandas 2 opens with pandas 3. The other way round works for
files with [numbers and settings](persistence.md#save-any-model) and most others.
If one doesn't open, the error names the versions that saved it.

Some workflows need a separate model package, checkpoint or external
runtime. The linked guides list the requirements and show how to run each
example. See [the project metadata](../pyproject.toml) for version ranges.
