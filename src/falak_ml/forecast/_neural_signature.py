# SPDX-License-Identifier: SUL-1.0
"""Records what a training run depends on and names what changed later."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from typing import TYPE_CHECKING

import pandas as pd
from torch import nn

from falak_ml.forecast import _neural_custom
from falak_ml.forecast import _neural_windows as windows

if TYPE_CHECKING:
    from falak_ml.forecast.neural import _Neural

# Settings added after the first release. A default value stays out of the
# signature, so that files from before the setting existed still match.
_DEFAULTS = dict(
    loss=None,
    optimizer="adam",
    weight_decay=0.0,
    gradient_clip=1.0,
    max_batches_per_epoch=None,
    accumulate_grad_batches=1,
    max_samples_per_ts=None,
    stride=1,
    roll_size=None,
    output_chunk_shift=0,
    dropout=0.0,
    lr_schedule=None,
    lr_period=5,
    lr_factor=0.5,
    min_lr=0.0,
    num_attention_heads=None,
    hidden_continuous_size=None,
    full_attention=None,
    lstm_layers=None,
    pooling_kernel_sizes=None,
    n_freq_downsample=None,
    max_pool=None,
    num_stacks=None,
    num_blocks=None,
    trend_polynomial_degree=None,
    num_harmonics=None,
    layer_widths=None,
    num_layers=None,
    kernel_size=None,
    dilation_base=None,
    weight_norm=None,
    num_encoder_layers=None,
    num_decoder_layers=None,
    dim_feedforward=None,
    patch_length=None,
    patch_stride=None,
    const_init=None,
    decoder_output_dim=None,
    temporal_decoder_hidden=None,
    ff_size=None,
    normalize_before=None,
    recurrent_dropout=0.0,
    hidden_fc_sizes=None,
    activation=None,
    norm_type=None,
    feed_forward=None,
    add_relative_index=False,
    categorical_embedding_sizes=None,
    static_embeddings=None,
    use_reversible_instance_norm=False,
)

# Columns that Falak adds to the training rows.
_HELPERS = {"origin", "n_train", "available_at", "known_at", "released_at"}


def _settings(recipe: _Neural) -> dict:
    """Lists the settings that a resumed run must share, without defaults."""
    settings = _neural_custom.metadata(dataclasses.replace(recipe, devices=1))
    del settings["epochs"], settings["device"]
    for key, value in _DEFAULTS.items():
        if settings[key] == value:
            del settings[key]
    # Preserve signatures of models created before likelihood selection.
    if recipe.likelihood is None or (
        recipe.architecture in windows.DISTRIBUTIONAL
        and recipe.likelihood == "gaussian"
    ):
        del settings["likelihood"], settings["quantile_levels"]
    return settings


def _add_weights(digest, network: nn.Module) -> None:
    for name, value in network.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy())


# Settings that decide when to stop but not what is learned.
_STOPPING = {"patience", "min_delta"}


def _stopping(settings: dict) -> set[str]:
    """Names the settings that a resumed run may change."""
    if settings.get("lr_schedule") == "plateau":
        return _STOPPING - {"min_delta"}
    return _STOPPING


def _difference(name: str, before: dict, now: dict, label: str = "") -> str:
    """Shows both values of a setting, unless they are too long to read."""
    old, new = before.get(name, "default"), now.get(name, "default")
    if max(len(str(old)), len(str(new))) > 60:
        return label or name
    return f"{label or name} ({old} before, {new} now)"


def _component_changes(before: dict, now: dict) -> list[str]:
    """Compares a user's optimizer, scheduler and loss with the stored ones."""
    found = []
    for part in sorted(before.keys() | now.keys()):
        old, new = before.get(part, {}), now.get(part, {})
        if old.get("name") != new.get("name"):
            found.append(_difference("name", old, new, part))
            continue
        found += [
            _difference(key, old, new, f"{part} {key}")
            for key in sorted(old.keys() | new.keys())
            if old.get(key) != new.get(key)
        ]
    return found


def _column_changes(before: dict, now: dict) -> list[str]:
    """Names new and missing columns, or says that their use has changed."""
    old, new = set(before["columns"]), set(now["columns"])
    parts = []
    for word, names in (("with", new - old), ("without", old - new)):
        listed = ", ".join(sorted(names - _HELPERS))
        if listed:
            parts.append(f"now {word} {listed}")
    if parts:
        return ["the columns in use (" + ", ".join(parts) + ")"]
    if before["roles"] == now["roles"]:
        return []
    return [
        "the frequency, the role of a column, the training windows, the "
        "validation data or the parameters to train"
    ]


def _extent(run: dict) -> str:
    """Describes the training data by its size and last date."""
    rows, end = run["rows"], run["end"]
    return f"{rows} rows to {end}"


def _data_changes(before: dict, now: dict) -> list[str]:
    """Compares the training data and what each column is used for."""
    found = _column_changes(before, now)
    same_columns = before["columns"] == now["columns"]
    old, new = _extent(before), _extent(now)
    if old != new:
        found.append(f"the data ({old} before, {new} now)")
    elif before["data"] != now["data"] and (same_columns or not found):
        found.append(
            "values, weights or release dates in the training or "
            "validation data"
        )
    return found


@dataclasses.dataclass(frozen=True)
class Identity:
    """What a training run depends on besides its length and its device.

    Attributes:
        signature: One digest of everything, as earlier versions stored it.
        record: The separate parts, in values that JSON can hold.
    """

    signature: str
    record: dict

    @property
    def code(self) -> str:
        """Returns one digest of all that a resumed run has to repeat."""
        settings = self.record["settings"].items()
        kept = {key: value for key, value in settings if key not in _STOPPING}
        text = json.dumps(self.record | {"settings": kept}, sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()

    def changes(self, metadata: dict) -> list[str]:
        """Names every part that differs from a stored training state.

        The stopping rule may change, since a resumed run applies the new one
        to all earlier scores.
        """
        before, now = metadata.get("run"), self.record
        if before is None:
            if metadata["signature"] == self.signature and not now["custom"]:
                return []
            return ["the data or a setting (this older file can't say which)"]
        old, new = before["settings"], now["settings"]
        found = [
            _difference(name, old, new)
            for name in sorted((old.keys() | new.keys()) - _stopping(new))
            if old.get(name) != new.get(name)
        ]
        found += _component_changes(
            before.get("custom", {}), now.get("custom", {})
        )
        found += _data_changes(before, now)
        if before["parent"] != now["parent"]:
            found.append("the model to fine-tune")
        return found


def identify(
    recipe: _Neural,
    frame: pd.DataFrame,
    roles: str,
    initial: nn.Module | None = None,
    custom: dict[str, dict] | None = None,
) -> Identity:
    """Binds optimizer state to the same schema, releases, values and recipe.

    Args:
        recipe: Settings of the network and its training.
        frame: Checked training rows.
        roles: Text with the frequency, feature roles and window selection.
        initial: Network that training starts from, if it isn't a new one.
        custom: Names and settings of the user's optimizer, scheduler and loss.
    """
    settings = _settings(recipe)
    columns = list(frame)
    rows = pd.util.hash_pandas_object(frame, index=False).to_numpy()
    schema = json.dumps([settings, roles, columns], sort_keys=True)
    digest = hashlib.sha256(schema.encode())
    digest.update(rows)
    parent = None
    if initial is not None:
        digest.update(b"fine_tune")
        _add_weights(digest, initial)
        weights = hashlib.sha256()
        _add_weights(weights, initial)
        parent = weights.hexdigest()
    record = {
        "settings": settings,
        "roles": roles,
        "columns": columns,
        "rows": len(frame),
        "end": str(frame["ds"].max()).removesuffix(" 00:00:00"),
        "data": hashlib.sha256(rows).hexdigest(),
        "parent": parent,
        "custom": custom or {},
    }
    # Tuples become lists, as in a record that comes back from a file.
    return Identity(digest.hexdigest(), json.loads(json.dumps(record)))
