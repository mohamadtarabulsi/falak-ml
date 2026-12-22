# SPDX-License-Identifier: SUL-1.0
"""Probability of backtest overfitting by symmetric cross-validation."""

from collections import abc
import decimal
import itertools

from falak_ml.stats import metrics

_D = decimal.Decimal
_MATRIX = abc.Sequence[abc.Sequence[_D]]


def _blocks(
    count: int,
    requested: int,
    groups: abc.Sequence[abc.Hashable] | None,
) -> list[list[int]]:
    """Builds an even number of contiguous blocks or whole-group blocks."""
    size = max(2, min(requested, count))
    if groups is None:
        size -= size % 2
        width, remainder = divmod(count, size)
        lengths = [width + int(i < remainder) for i in range(size)]
        rows = iter(range(count))
        return [list(itertools.islice(rows, length)) for length in lengths]
    if len(groups) != count:
        raise ValueError("Each observation needs a group label")
    members: dict[abc.Hashable, list[int]] = {}
    for index, label in enumerate(groups):
        members.setdefault(label, []).append(index)
    if len(members) < 2:
        raise ValueError("At least two groups are required")
    size = min(size, len(members))
    blocks: list[list[int]] = [[] for _ in range(size - size % 2)]
    # Assign whole groups in first-seen order to balance observation counts.
    for indices in members.values():
        min(blocks, key=len).extend(indices)
    return blocks


def _scores(
    trials: _MATRIX,
    indices: list[int],
    periods: int,
) -> list[_D]:
    return [
        metrics.sharpe_from_returns(
            [trial[i] for i in indices], periods_per_year=periods
        )
        for trial in trials
    ]


def _overfit_share(training: list[_D], testing: list[_D]) -> _D:
    # Average over tied winners to make the answer invariant to trial order.
    top = max(training)
    winners = [score for fit, score in zip(training, testing) if fit == top]
    losses = 0
    for winner in winners:
        worse = sum(score < winner for score in testing)
        tied = testing.count(winner)
        # Midrank (worse + (tied + 1) / 2) / (N + 1) <= 1 / 2.
        losses += int(2 * worse + tied <= len(testing))
    return _D(losses) / len(winners)


def compute_pbo_cscv(
    trial_returns: _MATRIX,
    *,
    n_blocks: int = 8,
    periods_per_year: int = 252,
    group_ids: abc.Sequence[abc.Hashable] | None = None,
) -> _D:
    """Estimates overfitting across complementary half-block partitions.

    Each partition contributes the share of tied training winners whose
    test midrank is at or below the median. Both directions of a split
    count because swapping training and test data can change the winner.

    Args:
        trial_returns: One row per trial, with aligned observations.
        n_blocks: Requested block count, bounded by two and the available
            observations or groups, then rounded down to an even number.
        periods_per_year: Annualization factor for all Sharpe estimates.
        group_ids: Optional labels forcing related observations into one block.

    Returns:
        Mean overfitting share across partitions. A single trial has no
        selection penalty and returns zero.

    Raises:
        ValueError: For malformed data or partitions too small for Sharpe.
    """
    if not trial_returns or not trial_returns[0]:
        raise ValueError("Expected at least one trial with observations")
    count = len(trial_returns[0])
    if any(len(trial) != count for trial in trial_returns):
        raise ValueError("Trials must have the same length")
    if len(trial_returns) == 1:
        return _D(0)
    if count < 4:
        raise ValueError("At least four observations are required")
    blocks = _blocks(count, n_blocks, group_ids)
    total, splits = _D(0), 0
    for selected in itertools.combinations(
        range(len(blocks)), len(blocks) // 2
    ):
        train: list[int] = []
        test: list[int] = []
        for index, block in enumerate(blocks):
            (train if index in selected else test).extend(block)
        if min(len(train), len(test)) < 2:
            raise ValueError("Each half needs at least two observations")
        total += _overfit_share(
            _scores(trial_returns, train, periods_per_year),
            _scores(trial_returns, test, periods_per_year),
        )
        splits += 1
    return total / splits


def compute_episode_pbo(
    trial_returns: _MATRIX,
    *,
    n_blocks: int,
    min_trials: int,
) -> _D | None:
    """Estimates overfitting for aligned episode returns.

    Args:
        trial_returns: One row per trial, one column per episode.
        n_blocks: Requested number of blocks.
        min_trials: Required trial count.

    Returns:
        Overfitting frequency, or None without at least two trials, four
        episodes, and enough data to meet min_trials and n_blocks.

    Raises:
        ValueError: If the supplied trial matrix is ragged.
    """
    if len(trial_returns) < max(2, min_trials) or len(trial_returns[0]) < max(
        4, n_blocks
    ):
        return None
    return compute_pbo_cscv(trial_returns, n_blocks=n_blocks)


def compute_family_episode_pbo(
    trial_returns: _MATRIX,
    family_outcome_columns: abc.Mapping[str, abc.Sequence[int]],
    *,
    n_blocks: int,
    min_trials: int,
) -> dict[str, _D | None]:
    """Computes separate episode estimates on groups of columns.

    Args:
        trial_returns: One row per trial, one column per episode.
        family_outcome_columns: Column indices for each family.
        n_blocks: Requested number of blocks.
        min_trials: Required trial count.

    Returns:
        Family names mapped to estimates or None for insufficient data.

    Raises:
        IndexError: If a column is out of range.
    """
    return {
        family: compute_episode_pbo(
            [[row[i] for i in columns] for row in trial_returns],
            n_blocks=n_blocks,
            min_trials=min_trials,
        )
        for family, columns in family_outcome_columns.items()
    }
