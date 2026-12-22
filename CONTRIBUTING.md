# Contributing

The code follows the [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html).
Use type annotations and Google-style docstrings on public APIs. Keep examples
and tests synthetic. Include a regression test for each bug fix.

Use comments to explain assumptions, boundary cases and decisions that are
hard to infer from the code. Keep longer walkthroughs in the
[algorithm notes](docs/algorithms.md). Give each algorithm its inputs,
outputs and stopping conditions. Use indentation for scope and `←` for
assignment. Link to the implementation and the tests that cover it.

Run the checks from a checkout with Python 3.11 or 3.12. The locked
`neural` group installs the CPU build of PyTorch on Linux x86-64.
On other systems, install a [compatible build](https://pytorch.org/get-started/locally/)
in the environment to exercise neural models.

```sh
uv sync --locked --all-extras --group neural --python 3.11
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
black --check src/falak_ml tests examples benchmarks tools
pylint --rcfile=pylintrc --recursive=y src/falak_ml tests examples benchmarks tools
coverage run --branch --source=falak_ml -m pytest -Werror
coverage report --fail-under=90
```

If you change a public API, add a guide or rename a page,
run `python tools/forecast_reference.py` and include the updated indexes.
Document each registered name in the [model catalog](docs/forecast-catalog.md).
Run `python tools/forecast_reference.py --check` to check the indexes.

Give each new guide an entry in `nav` in [zensical.toml](zensical.toml), the
menu of the documentation website. A test fails until it has one. To build the
website and check its links, run
`uv run --locked --only-group docs python tools/docs_site.py`.

Falak ML uses the [Sustainable Use License](LICENSE). By sending a change,
you confirm that you wrote it or may share it, and you allow Falak, Inc. to use,
change and license it under any terms, including paid ones.

Run the [locked release checks](docs/operations.md) before proposing a release.
