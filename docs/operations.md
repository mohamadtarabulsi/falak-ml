# Release and operating checks

## Reproduce a release

Start from a clean checkout of the release tag. Use Python 3.11 for the
full checks. Repeat the build and tests with Python 3.12 in a separate
environment. The lock file pins the audit environment. Installing the
library alone lets the package resolver choose compatible dependencies.

```sh
python -m pip install uv==0.13.9
uv sync --locked --all-extras --group neural --python 3.11
. .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
black --check src/falak_ml tests examples benchmarks tools
pylint --rcfile=pylintrc --recursive=y src/falak_ml tests examples benchmarks tools
coverage run --branch --source=falak_ml -m pytest -Werror
coverage report --fail-under=90
uv audit --locked
python tools/mutations.py
python tools/build_release.py
python benchmarks/performance.py
curl -fsSL --retry 3 --max-time 60 -o /tmp/bikes.zip \
  'https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip'
python benchmarks/historical.py /tmp/bikes.zip
```

Reject a candidate if a check fails or skips required evidence. Inspect
the [runtime measurements](performance.md) on comparable hardware.
Run the tests from the unpacked source archive against the wheel in a
clean environment before distribution. Record the commit, artifact
hashes, Python version, lock file, check logs and reviewer decision.
For downloaded artifacts, verify the checksums in the download directory
with `sha256sum -c SHA256SUMS`. Keep a trusted copy of the approved
release and its configuration for rollback.

## Approve a use case

The [historical test](historical.md) checks one forecasting workflow under
a stated publication delay. Each new use case needs separate evidence.

1. Freeze a versioned input snapshot. Reconstruct publication and revision
   times from source records. Define a [schema](schema.md) with units and
   valid ranges. Independently check derived features at historical cutoffs.
   An incorrect timestamp or a transformed label can evade automated checks.
2. Predefine the target, split schedule, loss, minimum sample size,
   benchmark, drift thresholds and action for each breach. Reserve an
   untouched holdout. Have a reviewer independent of development reproduce
   the splits and predictions from the frozen inputs.
3. Keep the [run record](experiments.md), dependency lock, code revision,
   data version, fitted artifact hash, monitoring baseline and approval
   together under access control. Only deserialize trusted model files.
   An experiment record cannot authenticate a model file.
4. Compare outputs in parallel with the incumbent process before switching.
   Confirm that delayed outcomes, malformed batches, empty data, latency
   and seasonal shifts trigger the expected operational response.

## Respond to a failure

Use [monitoring](monitoring.md) on later batches. Exit 0 means the
configured checks passed. Investigate exit 1 for drift or loss alerts.
For exit 2, quarantine invalid input and investigate the diagnostic.
Exit 3 means insufficient evidence. Collect more eligible observations
before drawing a conclusion. Recheck loss as labels mature. Preserve
the original reports and avoid automatically retraining on an alert.

On a regression, halt affected predictions and restore the previous
approved code, model, schema and dependencies as one unit. Replay the
affected batches with their original cutoffs. Reconcile the results and
obtain review before resuming. See [migration notes](../CHANGELOG.md).

## Prepare a GitHub release

Change the version in one commit, before the tag:

- `version` in `pyproject.toml`, then run `uv lock`. The checks install with
  `--locked` and stop if `uv.lock` has another version.
- `version` in `recipe/recipe.yaml`, for the
  [conda package](../recipe/README.md#update-the-version).
- The heading `Unreleased` in `CHANGELOG.md`, which becomes the version.
- The version in the commands of the [leakage](leakage.md) and
  [MLForecast and Darts](external-forecasts.md) guides and in the download
  command below.

`tests/test_documentation.py` names the guides that still have another version.

Once the tag and its checks have been verified, create a draft release
for the tag. In a separate commit on the default branch, update
`.github/release.txt` with the tag and its full commit hash, separated
by a space. The Release packages workflow verifies that the tag resolves
to that commit in the history of the default branch. It builds the
packages from the tag and tests the installed wheel using the tests
shipped in the source archive.

Only the attachment job can write to the repository. It checks the
digests and uploads files to the draft without replacing existing assets.
Review the checks, download the draft files and verify them before
publishing. A manual workflow run from the default branch can retry
the build for the recorded tag.

## Verify provenance and repeat the build

Use a recent GitHub CLI. Download into an empty directory and verify the
workflow identity on every file before trusting the checksum list.

```sh
repo=mohamadtarabulsi/falak-ml
gh release download v0.10.0 --repo "$repo"
for file in $(awk '{print $2}' SHA256SUMS) SHA256SUMS; do
  gh attestation verify "$file" --repo "$repo" --bundle provenance.jsonl \
    --signer-workflow "$repo/.github/workflows/release.yml" || exit 1
done
sha256sum -c SHA256SUMS
```

The provenance identifies the workflow run on the default branch. Check
its `.github/release.txt` against the tag. The build script archives the
committed revision twice, orders entries, normalizes permissions and sets
timestamps from the commit. It refuses to write to a nonempty `dist/`.
Compare both digests with a fresh rebuild using the same Python and build
environment. The signature establishes origin. Quantitative suitability
requires separate review.

Each pull request compares the current code with the latest release on
the same runner. Inspect the workflow summary and timings artifact. Treat slowdowns
above 20% as prompts to repeat measurements on an idle host. The mutation
check exercises a small set of selected mistakes. It does not estimate
coverage of all possible mutations.

## Publish the verified files to PyPI

Maintain a
[trusted publisher](https://docs.pypi.org/trusted-publishers/adding-a-publisher/)
for `falak-ml` with GitHub owner `mohamadtarabulsi`, repository
`falak-ml`, workflow `pypi.yml` and environment `pypi`.
Restrict that environment to the default branch. Run **Publish to PyPI**
from `main` with the published release tag. It verifies the signed
packages and uploads the same bytes. No long-lived upload token is needed.
In a fresh virtual environment, run
`python -m pip install --no-cache-dir falak-ml` and
`python -m pip check`. Verify the installed version with
`python -m pip show falak-ml` and run the README Quickstart.
