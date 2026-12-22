# SPDX-License-Identifier: SUL-1.0
"""Worker-side inspection and reuse of distributed ridge designs."""

import dataclasses
from typing import Any, Self

import pandas as pd

from falak_ml.forecast import _global_design as design
from falak_ml.forecast import _pooled
from falak_ml.forecast import _pooled_ridge as pooled
from falak_ml.forecast import _ridge_reduce as ridge
from falak_ml.forecast import fitted

# Access the same per-lead masks as the local preprocessing workflow.
# pylint: disable=protected-access


def prepare(
    frame: pd.DataFrame, spec: pooled.Recipe
) -> tuple[fitted.PreparedRegression, pooled.Partial]:
    """Prepares a worker block once and computes its bounded summary."""
    block = spec.prepare(frame)
    return block, pooled.contract(block, "available_at" in frame)


def inspect(
    block: fitted.PreparedRegression | None, columns: tuple[str, ...]
) -> pd.DataFrame:
    """Materializes the exact eligible examples, including zero-weight rows."""
    if block is None:
        return pd.DataFrame(columns=columns)
    leads = (1,) if block._model.strategy == "recursive" else block._leads
    stacked = block._model.strategy == "stacked"
    frames = []
    for lead in leads:
        for index, group in enumerate(block._groups):
            examples = ridge.examples(group.training, lead, stacked)
            if examples is None:
                continue
            rows, weights, keep = examples
            batch = _pooled.Batch(
                rows[:, :-1],
                rows[:, -1],
                [(lead, index, keep, slice(0, len(rows)))],
                weights,
            )
            keys = design.records(batch, block._groups, block._ids)
            if block._transformation is not None:
                keys["actual"] = block._transformation.actual(keys)
            keys["target"] = batch.targets
            if weights is not None:
                keys["sample_weight"] = weights
            features = pd.DataFrame(batch.design, columns=block.feature_names)
            frames.append(pd.concat((keys, features), axis=1))
    if not frames:
        return pd.DataFrame(columns=columns)
    return pd.concat(frames, ignore_index=True)


def checked(result: pooled.Partial | str | None, engine: str) -> pooled.Partial:
    """Reports global validation failures before publishing the cache."""
    if result is None:
        raise ValueError(f"Expected at least one {engine} history")
    if isinstance(result, str):
        raise ValueError(result)
    ids = [key for item in result.states for key in item.ids]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate series IDs across partitions")
    ridge.validate(result.summaries)
    return result


@dataclasses.dataclass(eq=False, repr=False)
class PreparedRidge:
    """Worker-resident designs and compact factors for repeated local fits."""

    _spec: pooled.Recipe
    _summary: pooled.Partial
    _blocks: Any

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Returns ordered estimator inputs, including any stacked lead."""
        return design.feature_names(self._spec.model, self._spec.schema)

    @property
    def training_rows(self) -> tuple[int, ...]:
        """Returns the eligible row count per estimator."""
        counts = tuple(item.count for item in self._summary.summaries)
        if self._spec.model.strategy == "stacked":
            return (sum(counts),)
        return counts

    @property
    def _columns(self) -> tuple[str, ...]:
        keys = ("unique_id", "ds", "origin", "horizon", "actual", "target")
        if self._spec.sample_weight is not None:
            keys += ("sample_weight",)
        return keys + self.feature_names

    def fit(self, *, alpha: float | None = None) -> pooled.Local:
        """Fits independent local state from factors without a worker job.

        Args:
            alpha: Optional positive ridge penalty replacing the original.

        Returns:
            A portable fitted model with its own prediction and update state.
        """
        self._require_open()
        spec = self._spec
        if alpha is not None:
            model = dataclasses.replace(
                spec.model, estimator=pooled.penalty(alpha)
            )
            spec = dataclasses.replace(spec, model=model)
        return pooled.finish(self._summary, spec, "distributed")

    def _require_open(self) -> None:
        if self._blocks is None:
            raise ValueError("Prepared ridge cache is closed")

    def close(self) -> None:
        """Releases this object's references to worker-side feature blocks."""
        self._blocks = None

    def __enter__(self) -> Self:
        self._require_open()
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
