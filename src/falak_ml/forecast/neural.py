# SPDX-License-Identifier: SUL-1.0
"""Fits compact neural panel forecasters and stores their weights locally."""

from __future__ import annotations

from collections import abc
import dataclasses
from typing import Any

import pandas as pd

from falak_ml.forecast import _devices, _neural_windows as windows
from falak_ml.forecast import _joint_neural_data as datasets
from falak_ml.forecast._neural_windows import backend as _backend
from falak_ml.forecast import _neural_sampling as sampling
from falak_ml.forecast import _neural_architecture as settings
from falak_ml.forecast import _neural_custom as custom, _neural_panel as pooled
from falak_ml.forecast import _neural_multirate, _neural_tide_options
from falak_ml.forecast._neural_fitted import FittedNeural, VERSION
from falak_ml.forecast import _types, _validation, neural_training, objects
from falak_ml.forecast._neural_recipe import Trainable

NEURAL_MODELS = windows.NEURAL_MODELS


@dataclasses.dataclass(frozen=True)
class _Neural(Trainable, _types.ForecasterBase):
    """A training recipe. Calling it fits a new network for the given origin."""

    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        grid, network = self.prepare_network(history, future, freq=freq)
        return _backend().predict(self, network, grid)

    def prepare_network(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> tuple[Any, Any]:
        """Prepares the input panel and evaluation network for one origin."""
        grid = datasets.block_grid(self, history, future, freq)
        return grid, _backend().train(self, grid, history, freq)[0]


def neural(
    architecture: str = "gru",
    *,
    context: int = 14,
    block_size: int = 1,
    output_chunk_shift: int = 0,
    roll_size: int | None = None,
    dropout: float = 0.0,
    hidden_size: int = 32,
    epochs: int = 20,
    batch_size: int = 64,
    learning_rate: float = 0.003,
    seed: int = 0,
    calendar: bool = True,
    device: str | None = None,
    devices: int | str = 1,
    mixed_precision: bool = False,
    validation_windows: int = 0,
    patience: int | None = None,
    min_delta: float = 0.0,
    likelihood: str | None = None,
    quantile_levels: abc.Sequence[float] | None = None,
    loss: str | None = None,
    optimizer: str = "adam",
    weight_decay: float = 0.0,
    gradient_clip: float = 1.0,
    max_batches_per_epoch: int | None = None,
    accumulate_grad_batches: int = 1,
    max_samples_per_ts: int | None = None,
    stride: int = 1,
    lr_schedule: str | None = None,
    lr_period: int = 5,
    lr_factor: float = 0.5,
    min_lr: float = 0.0,
    num_attention_heads: int | None = None,
    hidden_continuous_size: int | None = None,
    full_attention: bool | None = None,
    lstm_layers: int | None = None,
    pooling_kernel_sizes: settings.Schedule | None = None,
    n_freq_downsample: settings.Schedule | None = None,
    max_pool: bool | None = None,
    generic_architecture: bool | None = None,
    num_stacks: int | None = None,
    num_blocks: int | None = None,
    trend_polynomial_degree: int | None = None,
    num_harmonics: int | None = None,
    layer_widths: int | abc.Sequence[int] | None = None,
    num_layers: int | None = None,
    kernel_size: int | None = None,
    dilation_base: int | None = None,
    weight_norm: bool | None = None,
    num_encoder_layers: int | None = None,
    num_decoder_layers: int | None = None,
    dim_feedforward: int | None = None,
    patch_length: int | None = None,
    patch_stride: int | None = None,
    const_init: bool | None = None,
    decoder_output_dim: int | None = None,
    temporal_decoder_hidden: int | None = None,
    ff_size: int | None = None,
    normalize_before: bool | None = None,
    conditional: bool = False,
    recurrent_dropout: float = 0.0,
    hidden_fc_sizes: abc.Sequence[int] | None = None,
    activation: str | None = None,
    norm_type: str | None = None,
    feed_forward: str | None = None,
    add_relative_index: bool = False,
    categorical_embedding_sizes: abc.Mapping[str, int] | None = None,
    use_reversible_instance_norm: bool | abc.Mapping[str, Any] = False,
    static_embeddings: abc.Mapping[str, int] | str | None = None,
    custom_encoder: abc.Callable[[int], Any] | None = None,
    custom_decoder: abc.Callable[[int], Any] | None = None,
    tide: abc.Mapping[str, int | bool] | None = None,
    linear_skip: bool | None = None,
) -> _Neural:
    """Builds a shared neural forecaster for backtest, predict or run.

    Args:
        architecture: Model name from NEURAL_MODELS.
        context: Number of past observations per training window.
        custom_encoder: Factory taking width for the Transformer history block.
        custom_decoder: Factory taking width for the Transformer query block.
        block_size: Number of leads per prediction block.
        dropout: Hidden dropout rate for nonlinear point models.
        output_chunk_shift: Periods to skip before a single direct block.
        roll_size: Leads retained per recursive step. Defaults to block_size.
        hidden_size: Hidden width of the encoder and forecast head.
        epochs: Maximum training epochs.
        batch_size: Maximum training windows per minibatch.
        learning_rate: Optimizer step size.
        seed: Seed for network initialization and window shuffling.
        calendar: Include cyclical calendar features and a weekend indicator.
        device: cpu (default for one device), cuda, mps or auto.
        devices: "all" or a number of NVIDIA GPUs to train on together.
        mixed_precision: Train in 16 bits, which is faster for wide networks.
        validation_windows: Final blocks reserved for selection by MAE.
        patience: Stop after this many epochs without sufficient improvement.
        min_delta: Absolute validation MAE drop required to reset patience.
        likelihood: Conditional law. See docs/neural-likelihoods.md.
        loss: Point loss, smooth_l1 (default), mae or mse.
        optimizer: adam or adamw.
        weight_decay: Nonnegative penalty coefficient.
        gradient_clip: Positive global gradient norm limit.
        max_batches_per_epoch: Optional cap after shuffling training windows.
        accumulate_grad_batches: Minibatches per update within each epoch.
        max_samples_per_ts: Keep at most this many recent windows per series.
        stride: Spacing of training windows, starting with the newest.
        lr_schedule: step, cosine, plateau or None for a constant rate.
        lr_period: Epochs per drop or length of cosine decay.
        lr_factor: Multiplier per step or validation plateau.
        min_lr: Learning rate floor.
        quantile_levels: Include 0.5 and at least one other probability.
        num_attention_heads: TFT, Transformer or PatchTST head count.
        hidden_continuous_size: TFT embedding width per continuous variable.
        categorical_embedding_sizes: TFT width per static categorical field.
        use_reversible_instance_norm: Scale the target per context with RevIN.
        static_embeddings: "auto" or vector width per static category.
        full_attention: Let TFT attend to all known steps in each block.
        lstm_layers: TFT depth of both recurrent stacks.
        pooling_kernel_sizes: N-HiTS pool widths in residual block order.
        n_freq_downsample: N-HiTS interpolation factors ending in one.
        max_pool: N-HiTS maximum pooling (default) or average if False.
        generic_architecture: False selects interpretable N-BEATS.
        num_stacks: Number of generic N-BEATS stacks.
        num_blocks: Residual blocks per N-BEATS stack or TSMixer depth.
        trend_polynomial_degree: Degree of the interpretable trend.
        num_harmonics: Fourier frequencies in the seasonal stack.
        layer_widths: Shared width or one per N-BEATS stack or N-HiTS block.
        num_layers: Recurrent or TCN depth, or N-BEATS and N-HiTS block depth.
        kernel_size: Width of each TCN convolution or DLinear moving average.
        dilation_base: TCN spacing multiplies by this value at each layer.
        weight_norm: Learn each TCN filter's magnitude separately.
        tide: Separate TiDE covariate projections. See docs/neural-tide.md.
        num_encoder_layers: Transformer, PatchTST or TiDE encoder depth.
        num_decoder_layers: Transformer or TiDE decoder depth.
        dim_feedforward: Transformer or PatchTST feedforward width.
        patch_length: Number of history steps per PatchTST token.
        patch_stride: Spacing of PatchTST tokens (at most patch_length).
        const_init: Start NLinear or DLinear target projections at the mean.
        decoder_output_dim: TiDE latent dimension per forecast step.
        temporal_decoder_hidden: TiDE hidden width for the per-step decoder.
        ff_size: TSMixer hidden width for the feature mixing network.
        conditional: Mix known and static features inside TSMixer.
        normalize_before: Normalize before each TSMixer residual branch.
        recurrent_dropout: Training mask rate between stacked recurrent cells.
        hidden_fc_sizes: Decoder widths for direct GRU, LSTM and RNN models.
        activation: Direct recurrent (SiLU) or attention model (GELU) units.
        norm_type: LayerNorm, LayerNormNoBias or RMSNorm for attention models.
        feed_forward: TFT post-attention update. Defaults to a gated network.
        add_relative_index: Give TFT relative historical and future positions.
        linear_skip: Add a linear map of the past to GRU, LSTM and RNN blocks.
    """
    architecture = settings.beats_kind(architecture, generic_architecture)
    windows.check_recipe(architecture, calendar, seed, learning_rate)
    context = _validation.positive(context, "context")
    devices, device = _devices.choose(devices, device)
    rates = _neural_multirate.schedules(
        architecture, context, pooling_kernel_sizes, n_freq_downsample, max_pool
    )
    law, levels = windows.likelihood(architecture, likelihood, quantile_levels)
    max_samples_per_ts, output_chunk_shift = windows.bounds(
        max_samples_per_ts, output_chunk_shift
    )
    return _Neural(
        architecture,
        context,
        _validation.positive(block_size, "block_size"),
        _validation.positive(hidden_size, "hidden_size"),
        _validation.positive(epochs, "epochs"),
        _validation.positive(batch_size, "batch_size"),
        float(learning_rate),
        int(seed),
        calendar,
        *windows.settings(
            device, validation_windows, patience, min_delta, lr_schedule
        ),
        law,
        levels,
        *windows.optimization(
            law,
            loss,
            optimizer,
            weight_decay,
            gradient_clip,
            max_batches_per_epoch,
        ),
        *neural_training.schedule(
            learning_rate,
            validation_windows,
            lr_schedule,
            lr_period,
            lr_factor,
            min_lr,
        ),
        *settings.fusion_settings(
            architecture,
            hidden_size,
            num_attention_heads,
            hidden_continuous_size,
            full_attention,
            lstm_layers,
        ),
        *rates,
        *settings.block_counts(
            architecture,
            context,
            num_stacks,
            num_blocks,
            trend_polynomial_degree,
            num_harmonics,
            layer_widths,
            rates,
        ),
        settings.depth(architecture, num_layers),
        *settings.temporal(
            architecture, context, kernel_size, dilation_base, num_layers
        ),
        max_samples_per_ts,
        _validation.positive(stride, "stride"),
        windows.rollout(roll_size, block_size, output_chunk_shift),
        settings.dropout(dropout, architecture, law),
        output_chunk_shift,
        *settings.transformer(
            architecture,
            context,
            num_encoder_layers,
            num_decoder_layers,
            dim_feedforward,
            patch_length,
            patch_stride,
        ),
        settings.linear_init(architecture, const_init),
        *settings.dense(
            architecture,
            decoder_output_dim,
            temporal_decoder_hidden,
            ff_size,
            normalize_before,
        ),
        *settings.recurrent(
            architecture,
            num_layers,
            settings.mask_rate(recurrent_dropout, "recurrent_dropout"),
            hidden_fc_sizes,
            activation,
            dropout,
        ),
        _validation.positive(
            accumulate_grad_batches, "accumulate_grad_batches"
        ),
        settings.tcn_weight_norm(architecture, weight_norm),
        *custom.attention_options(architecture, norm_type, feed_forward),
        settings.switch(
            architecture, "tft", "add_relative_index", add_relative_index
        ),
        settings.embedding_sizes(architecture, categorical_embedding_sizes),
        settings.embedding_options(
            static_embeddings, categorical_embedding_sizes
        ),
        neural_training.instance_norm(
            use_reversible_instance_norm, law, architecture
        ),
        *custom.factories(
            architecture,
            custom_encoder,
            custom_decoder,
            num_encoder_layers,
            num_decoder_layers,
            num_attention_heads,
            norm_type,
        ),
        _neural_tide_options.check(architecture, tide),
        *custom.switches(architecture, conditional, linear_skip),
        devices,
        _validation.flag(mixed_precision, "mixed_precision"),
    )


@objects.reads
def load_neural(
    path: _types.Path,
    *,
    custom_encoder: abc.Callable[[int], Any] | None = None,
    custom_decoder: abc.Callable[[int], Any] | None = None,
    trusted: bool = False,
    sha256: str | None = None,
) -> FittedNeural:
    """Loads a local neural checkpoint written by FittedNeural.save.

    Args:
        path: An NPZ file written by FittedNeural.save.
        custom_encoder: Encoder factory, if training used one.
        custom_decoder: Decoder factory, if training used one.
        trusted: Open a file with Python objects, which can run code.

    Returns:
        A frozen forecaster with the original release boundary.

    Raises:
        ValueError: For malformed archives or invalid weights.
        LookupError: If a supplied factory does not match the archive.
    """
    if objects.stored(path):
        return objects.restored(path, FittedNeural, trusted)
    factory = custom.loader(neural, custom_encoder, custom_decoder)
    saved = pooled.load(path, VERSION, factory, _backend())
    recipe, network, schema, cutoff = saved
    return FittedNeural(
        recipe, schema.freq, schema.known, cutoff, network, _fields=schema
    )


def sampling_model(model: Any) -> tuple[Any, _Neural]:
    """Checks a sampling recipe or frozen network before any training."""
    if isinstance(model, str):
        model = neural(model)
    recipe = model.recipe if isinstance(model, FittedNeural) else model
    if not isinstance(recipe, _Neural) or (
        recipe.likelihood is None and not recipe.dropout
    ):
        raise ValueError("Set likelihood or dropout, or use deepar")
    return model, recipe


def neural_samples(
    model: _Neural | FittedNeural | str = "deepar",
    *,
    num_samples: int = 1000,
    quantiles: abc.Sequence[float] | None = None,
    seed: int = 0,
    calibration_windows: int = 0,
    calibration_stride: int | None = None,
) -> _types.Forecaster:
    """Simulates neural forecasts from a recipe or saved weights.

    Args:
        model: A likelihood or dropout model, recipe or fitted model.
        num_samples: Trajectories to draw per series before aggregation.
        quantiles: Optional probabilities for marginal prediction quantiles.
        seed: Local sampling seed, independent of model initialization.
        calibration_windows: Horizons for rank calibration by lead, or zero.
        calibration_stride: Steps between origins, defaulting to the horizon.

    Returns:
        A callable for probabilistic that simulates each series on its own.
    """
    model, recipe = sampling_model(model)
    sampler = sampling.Sampler.create(
        num_samples, quantiles, seed, calibration_windows, calibration_stride
    )

    def forecast(history, future, *, freq):
        return sampler.run(_backend(), model, recipe, history, future, freq)

    return forecast
