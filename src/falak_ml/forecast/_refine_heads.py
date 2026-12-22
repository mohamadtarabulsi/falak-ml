# SPDX-License-Identifier: SUL-1.0
"""Differentiable losses and parameter selection for forecasting models."""

from collections import abc
import dataclasses
import functools
import importlib
import importlib.util
import inspect
import pathlib
from typing import Any

from falak_ml.forecast import _neural_freeze
from falak_ml.forecast.patchtstfm import _load as _load_patch
from falak_ml.forecast.patchtstfm import _Transformer
from falak_ml.forecast.t0 import _load as _load_t0
from falak_ml.forecast.timesfm import _load as _load_timesfm
from falak_ml.forecast.timesfm3 import _load as _load_timesfm3
from falak_ml.forecast.tirex import _load_second
from falak_ml.forecast.toto import _load as _load_toto2
from falak_ml.forecast.toto1 import _load as _load_toto


@dataclasses.dataclass(frozen=True)
class Head:
    """Holds the complete state to save and the parameters to optimize."""

    torch: Any
    weights: dict[str, Any]
    loss: abc.Callable[..., Any]
    minimum: int = 2
    export: abc.Callable[[pathlib.Path], None] | None = None
    module: Any | None = None
    # Converts the name of a weight to the one in the saved file.
    saved_name: abc.Callable[[str], str] = str

    @property
    def parameters(self) -> list[Any]:
        """Includes only tensors that participate in gradient updates."""
        return [v for v in self.weights.values() if v.requires_grad]


def restrict(head: Head, scope: dict[str, list[str]]) -> None:
    """Freezes the parameters that freeze or unfreeze patterns leave out."""
    weights = {
        head.saved_name(k): v
        for k, v in head.weights.items()
        if v.requires_grad
    }
    trainable = _neural_freeze.resolve(tuple(weights), scope)
    for name in weights.keys() - set(trainable):
        weights[name].requires_grad_(False)


def _pinball(prediction: Any, y: Any, levels: Any) -> Any:
    """Averages pinball loss across series, steps and quantile levels."""
    error = y.unsqueeze(-1) - prediction
    return ((levels - (error < 0).to(error.dtype)) * error).mean()


def relative_pinball(x: Any, prediction: Any, y: Any, levels: Any) -> Any:
    """Scores errors in units of the spread of each context.

    In data units, the series with the largest values would decide how to
    change weights that all series share.
    """
    size = x.abs().mean(dim=-1, keepdim=True)
    scale = x.std(dim=-1, correction=0, keepdim=True)
    # Rounding leaves a tiny spread in a constant context.
    scale = scale.where(scale > 1e-6 * size, size)
    scale = scale.masked_fill(scale == 0, 1)
    return _pinball(prediction / scale.unsqueeze(-1), y / scale, levels)


class _PatchHead(_Transformer):
    """Reuses the R1 encoder with a loss in normalized coordinates."""

    def loss(self, x: Any, y: Any) -> Any:
        """Fits monotone quantiles after standardization and inverse sinh."""
        horizon = y.shape[1]
        patch = self.config["d_patch"]
        count = self.config["num_quantile"]
        slots = max(horizon, patch * max(2, self.config["pretrain_mask_cont"]))
        past = self.config["context_length"] - slots
        if past < 1:
            raise ValueError("The horizon leaves no context for PatchTST-FM.")
        x = x[:, -past:]
        center = x.mean(dim=1, keepdim=True)
        scale = x.std(dim=1, correction=0, keepdim=True)
        scale = scale.masked_fill(scale <= 1e-5, 1)
        raw = self._encode(self.torch.asinh((x - center) / scale), slots)
        raw = raw.unflatten(2, (count + 1, patch)).transpose(2, 3)
        raw = raw.flatten(1, 2)[:, -slots:][:, :horizon]
        increments = self.torch.nn.functional.softplus(raw[..., 1:]) / count
        normalized = raw[..., :1] + increments.cumsum(dim=-1)
        return _pinball(
            normalized,
            self.torch.asinh((y - center) / scale),
            raw.new_tensor(self.config["quantile_levels"]),
        )


def _toto_loss(model: Any, x: Any, y: Any) -> Any:
    """Scores the conditional density, teacher forcing completed patches."""
    torch = model.torch
    patch = model.config["patch_size"]
    terms = []
    if x.ndim == 2:
        x, y = x[:, None], y[:, None]
    for offset in range(0, y.shape[-1], patch):
        past = torch.cat((x, y[..., :offset]), dim=-1)
        mixture = model.predict(past, x.shape[-1])
        labels = y[..., offset : offset + patch, None]
        selected = (slice(None), slice(None), slice(labels.shape[-2]))
        distribution = torch.distributions.StudentT(
            mixture.degrees[selected],
            mixture.locations[selected],
            mixture.scales[selected],
        )
        log_weights = mixture.weights[selected].clamp_min(1e-30).log()
        scores = distribution.log_prob(labels) + log_weights
        terms.append(torch.logsumexp(scores, dim=-1))
    return -torch.cat(terms, dim=-1).mean()


def _toto2_output(
    torch: Any, model: Any, x: Any, horizon: int, known: Any = None
) -> tuple[Any, Any, Any]:
    """Matches Toto's first decoding block without disabling gradients."""
    if horizon > 768:
        raise ValueError("Toto 2 training requires a horizon of at most 768.")
    patch = model.config.patch_size
    batch, length = x.shape[0], x.shape[-1]
    left, right = -length % patch, -horizon % patch
    x = x.reshape(batch, -1, length)
    count = x.shape[1]
    pad = torch.nn.functional.pad
    target = pad(x, (left, horizon + right))
    mask = pad(torch.ones_like(x, dtype=torch.bool), (left, horizon + right))
    if known is not None:
        features = known.reshape(batch, -1, length + horizon)
        observed = torch.ones_like(features, dtype=torch.bool)
        target = torch.cat((target, pad(features, (left, right))), dim=1)
        mask = torch.cat((mask, pad(observed, (left, right))), dim=1)
    # The model distinguishes prediction slots from missing patches. Keep
    # the former in attention, with no target values visible to the scaler.
    output = model(
        target=target,
        target_mask=mask,
        cpm_mask=mask,
        series_ids=torch.zeros(
            target.shape[:-1], dtype=torch.long, device=x.device
        ),
        num_return_steps=1 + (horizon + right) // patch,
    )
    # Each output predicts the following patch. Match those predictions to
    # the target channels' future normalization before dropping the padding.
    raw = output.quantiles[:, :, :count, :-1].flatten(-2)[..., :horizon]
    loc = output.loc[:, :count, patch : patch + horizon]
    scale = output.scale[:, :count, patch : patch + horizon]
    return raw, loc, scale


def _toto2_loss(
    torch: Any, model: Any, x: Any, y: Any, known: Any = None
) -> Any:
    """Scores all nine knots in the network's normalized target space."""
    raw, loc, scale = _toto2_output(torch, model, x, y.shape[-1], known)
    labels = ((y.reshape_as(loc) - loc) / scale).asinh()
    levels = raw.new_tensor(model.output_head.knots)
    return _pinball(raw.movedim(0, -1), labels, levels)


def _drop_undefined(output: Any) -> None:
    """Turns NaN gradients of an output layer into zero.

    TimesFM 3 takes the square root of a variance over the first steps of a
    context. One step or equal values have no variance, and there the slope
    of the root is infinite. The provider multiplies it by zero.
    """
    if output.requires_grad:
        output.register_hook(lambda slope: slope.masked_fill(slope.isnan(), 0))


def _timesfm3_loss(provider: Any, x: Any, y: Any) -> Any:
    """Scores raw output channels using the provider's patched decoder."""
    model = provider.model
    x = x[:, -provider.global_context :]
    patch = model.output_patch_len
    length = ((y.shape[1] + patch - 1) // patch) * patch
    # The provider wraps decode in no_grad. Use the same decoder with
    # gradients so stitching and trend restoration match predict_batch.
    decode = inspect.unwrap(type(model).decode)
    prediction = decode(
        model, target=x.unsqueeze(1), horizon=length, mask=x.isnan()
    )[:, 0, : y.shape[1]]
    if (
        not prediction.requires_grad
        and importlib.import_module("torch").is_grad_enabled()
    ):
        raise ValueError("This TimesFM 3 decoder does not support gradients.")
    return relative_pinball(x, prediction, y, y.new_tensor(model.quantiles))


def _timesfm_loss(model: Any, x: Any, y: Any) -> Any:
    """Forecasts the whole horizon, excluding the auxiliary first channel."""
    config = model.config
    if y.shape[1] > config.horizon_length:
        raise ValueError("Horizon exceeds the TimesFM prediction length.")
    x = x[:, -config.context_length :]
    patch = config.patch_length
    context = ((x.shape[1] + patch - 1) // patch) * patch
    output = model(
        past_values=list(x.unbind()),
        forecast_context_len=context,
        truncate_negative=False,
    )
    return relative_pinball(
        x,
        output.full_predictions[:, : y.shape[1], 1:],
        y,
        y.new_tensor(config.quantiles),
    )


def _t0_loss(model: Any, x: Any, y: Any) -> Any:
    """Marks all labels as withheld and scores complete and partial patches."""
    series = importlib.import_module("t0.data").TimeSeries
    patch = model.patch_size
    width = (x.shape[1] // patch) * patch
    horizon = ((y.shape[1] + patch - 1) // patch) * patch
    window = series.from_array(x[:, -width:], horizon=horizon)
    scaled, factors = model.scaler.scale_input(window)
    predictions = model.scaler.rescale_predictions(
        model(scaled), factors, patch
    )
    first = width // patch - 1
    values = predictions[:, first : first + horizon // patch].flatten(1, 2)
    values = values[:, : y.shape[1]]
    return relative_pinball(x, values, y, model.head.quantile_levels)


def _tirex_loss(
    provider: Any, model: Any, x: Any, y: Any, known: Any = None
) -> Any:
    """Uses the direct forecast path with gradient-preserving output."""
    if y.shape[-1] > model.future_len:
        raise ValueError("Horizon exceeds the TiRex 2 prediction length.")
    inputs = [
        provider.TimeseriesType(
            target=row.reshape(-1, x.shape[-1]),
            past_covariates=None,
            future_covariates=(
                known[i].reshape(-1, x.shape[-1] + y.shape[-1])
                if known is not None
                else None
            ),
        )
        for i, row in enumerate(x)
    ]
    predict = getattr(model, "_predict")
    # The provider compiles inference blocks. Dynamo can read .grad on
    # intermediate tensors while tracing the trainable backbone.
    torch = importlib.import_module("torch")
    with torch.compiler.set_stance("force_eager"):
        outputs = predict(
            inputs,
            prediction_length=y.shape[-1],
            tta_diff=False,
            preserve_grad=True,
        )
    predictions = torch.cat(outputs).transpose(1, 2).reshape(*y.shape, -1)
    return relative_pinball(x, predictions, y, model.quantiles)


def dependencies(family: str, *, remote: bool) -> None:
    """Checks the trainer's optional packages before loading any weights."""
    packages = ["torch", "safetensors"]
    if family in ("t0", "timesfm", "timesfm3", "tirex", "tirex2"):
        packages.append("transformers" if family == "timesfm" else family)
    if family == "toto":
        packages.append("toto2")
    if remote:
        packages.append("huggingface_hub")
    if any(importlib.util.find_spec(name) is None for name in packages):
        raise ImportError(f"Install falak-ml[{family}] for fine-tuning.")


def load(
    family: str, source: pathlib.Path, device: str, *, full: bool = False
) -> Head:
    """Selects the projection layers or the whole network for training."""
    if family in ("patchtstfm", "toto1"):
        if family == "patchtstfm":
            original = _load_patch(source, None, device)
            model = _PatchHead(
                original.torch, original.config, original.weights
            )
            loss = model.loss
            prefix = "backbone.out_layer."
        else:
            model = _load_toto(source, None, device)
            loss = functools.partial(_toto_loss, model)
            prefix = "model.output_distribution."
        for key, value in model.weights.items():
            if (full or key.startswith(prefix)) and value.is_floating_point():
                # Never optimize in place against a memory-mapped checkpoint.
                model.weights[key] = value.detach().clone().requires_grad_()
        return Head(model.torch, model.weights, loss)

    if family == "toto":
        torch, model = _load_toto2(source, None, device)
        model.requires_grad_(full)
        model.output_head.requires_grad_(True)
        loss = functools.partial(_toto2_loss, torch, model)
        return Head(
            torch,
            model.state_dict(keep_vars=True),
            loss,
            model.config.patch_size,
            module=model,
        )
    if family == "timesfm3":
        torch = importlib.import_module("torch")
        provider = _load_timesfm3(source, None, device, 1)
        model = provider.model
        model.requires_grad_(full)
        model.output_head.requires_grad_(True)
        model.output_head.register_forward_hook(
            lambda *call: _drop_undefined(call[-1])
        )
        loss = functools.partial(_timesfm3_loss, provider)
        return Head(torch, model.state_dict(keep_vars=True), loss, module=model)
    if family == "timesfm":
        torch, model = _load_timesfm(source, None, device)
        model.requires_grad_(full)
        model.output_projection_point.requires_grad_(True)
        if model.config.use_continuous_quantile_head:
            model.output_projection_quantiles.requires_grad_(True)
        loss = functools.partial(_timesfm_loss, model)
        # Transformers converts the checkpoint tensor names on export.
        renamed = {".mlp.fc1.": ".mlp.ff0.", ".mlp.fc2.": ".mlp.ff1."}

        def saved_name(name: str) -> str:
            for ours, theirs in renamed.items():
                name = name.replace(ours, theirs)
            return name

        return Head(
            torch,
            model.state_dict(keep_vars=True),
            loss,
            export=model.save_pretrained,
            module=model,
            saved_name=saved_name,
        )
    if family == "tirex2":
        torch, provider, model, _ = _load_second(source, None, device)
        model.requires_grad_(full)
        model.output_patch_embedding.requires_grad_(True)
        loss = functools.partial(_tirex_loss, provider, model)
        return Head(torch, model.state_dict(keep_vars=True), loss, module=model)
    model = _load_t0(source, None, device)
    torch = importlib.import_module("torch")
    model.requires_grad_(full)
    model.decoder.requires_grad_(True)
    loss = functools.partial(_t0_loss, model)
    minimum = model.patch_size
    return Head(
        torch, model.state_dict(keep_vars=True), loss, minimum, module=model
    )
