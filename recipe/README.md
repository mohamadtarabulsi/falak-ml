# Conda package

`recipe.yaml` builds Falak ML as a conda package from this checkout. The
package has the same dependencies as `falak-ml[forecast]`. One file serves
Linux, macOS and Windows. It has only been tested on Linux.

## Build and test

Download [rattler-build](https://github.com/prefix-dev/rattler-build/releases)
(one file). Run it from the top folder of the repository:

```sh
rattler-build build --recipe recipe/recipe.yaml --channel conda-forge \
  --output-dir ../falak-conda
```

The build also tests the package. It imports the main modules and runs
`pip check` on the oldest and the newest Python. Then it forecasts a week of
`examples/daily.csv`, and `check_forecast.py` checks the result.

Install the finished package in a new environment and try it:

```sh
micromamba create -n falak -c "$(realpath ../falak-conda)" -c conda-forge falak-ml
micromamba run -n falak falak-ml auto examples/daily.csv --horizon "1 week" \
  --output ../falak-conda/week
```

Conda has no extras such as `falak-ml[tables]`. Add the packages by name:

| Extra | Add |
| --- | --- |
| `tables` | `lightgbm catboost` |
| `excel` | `openpyxl` |
| `columnar` | `polars pyarrow` |
| `diagnostics` | `statsmodels matplotlib-base` |

`run_constraints` in the recipe makes conda choose versions that work.

## Update the version

1. Set `version` in `recipe.yaml` to the version in `pyproject.toml`. The
   test fails if they differ.
2. Copy changes of the `forecast` extra to `run`, and changes of the other
   extras in the table to `run_constraints`.
3. Set `number` to 0. Add 1 for each new build of the same version.
4. Build again.

A public channel should build from the release on PyPI. Replace `source` with
the address and checksum of the `.tar.gz` file from
[PyPI](https://pypi.org/project/falak-ml/#files):

```yaml
source:
  url: https://files.pythonhosted.org/packages/source/f/falak-ml/falak_ml-${{ version }}.tar.gz
  sha256: <checksum>
```

This needs a release after 0.6.0, since the test uses `falak-ml auto`.

## Where it can be published

The [license](../LICENSE) lets others pass the software on only free of charge
and for non-commercial purposes. This limits the choice.

- **Own channel on [prefix.dev](https://prefix.dev/pricing).** The simplest
  way. Public channels are free, with 3 GB of space. Its
  [terms](https://prefix.dev/terms) let you set your own license. Sign in,
  create a channel, then run
  `rattler-build auth login prefix.dev --oauth` and
  `rattler-build upload prefix --channel <channel> <file>.conda`.
- **conda-forge.** Possible by its written rules, but its reviewers decide.
  A recipe needs a license that
  ["allows redistribution"](https://conda-forge.org/docs/maintainer/guidelines).
  The rules do not ask for an open source license. Packages with similar
  limits are there, such as `histoseg` (PolyForm Noncommercial), `sdv`
  (Business Source License) and `arize-phoenix` (Elastic License). In
  December 2026 none used the Sustainable Use License, so name the license in
  the pull request. Remove `python_min` from `context` if
  conda-forge's own minimum is 3.11 or later.
- **Own channel on anaconda.org.** Not advised. Its
  [terms](https://anaconda.com/legal/terms/anaconda-org) (5.1) give every user
  a license to "use, share, and modify" public uploads. That is wider than
  the license of Falak ML.
