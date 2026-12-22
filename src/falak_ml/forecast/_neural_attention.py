# SPDX-License-Identifier: SUL-1.0
"""Window attention, channel-independent patching and temporal fusion."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn

from falak_ml.forecast import _neural_custom
from falak_ml.forecast import _neural_architecture as settings
from falak_ml.forecast import _neural_feedforward as feed

if TYPE_CHECKING:
    from falak_ml.forecast.neural import _Neural


def _attention(width: int, heads: int | None = None) -> nn.MultiheadAttention:
    heads = heads or next(count for count in (4, 2, 1) if width % count == 0)
    return nn.MultiheadAttention(width, heads, batch_first=True)


def _mask(values: torch.Tensor) -> torch.Tensor:
    steps = values.shape[1]
    return torch.ones(
        (steps, steps), device=values.device, dtype=torch.bool
    ).triu(1)


class _EncodingLayer(nn.Module):
    """Self-attention and a pointwise feed-forward network with residuals."""

    def __init__(self, recipe: _Neural, width: int, length: int | None):
        super().__init__()
        self.position = nn.Embedding(length, width) if length else None
        self.attend = _attention(width, recipe.num_attention_heads)
        hidden = recipe.dim_feedforward or 2 * width
        self.norm = feed.normalization(width, recipe.norm_type)
        self.feed = nn.Sequential(
            feed.normalization(width, recipe.norm_type),
            *feed.layers(width, hidden, width, recipe.activation),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if self.position is not None:
            values = values + self.position.weight
        state = self.norm(values)
        values = (
            values + self.attend(state, state, state, need_weights=False)[0]
        )
        return values + self.feed(values)


class _Encoder(_EncodingLayer):
    """Embeds positions once and preserves the original layer's weight keys."""

    def __init__(self, recipe: _Neural, width: int, length: int):
        super().__init__(recipe, width, length)
        self.extra = nn.ModuleList(
            _EncodingLayer(recipe, width, None)
            for _ in range((recipe.num_encoder_layers or 1) - 1)
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        values = super().forward(values)
        for layer in self.extra:
            values = layer(values)
        return values


class Transformer(nn.Module):
    """Attends to the encoded history from a causal grid of lead queries."""

    def __init__(self, recipe: _Neural, covariates: int):
        super().__init__()
        width = max(4, recipe.hidden_size)
        self.input = nn.Linear(1 + covariates, width)
        self.custom_encoding = recipe.custom_encoder is not None
        self.encode = (
            _neural_custom.build(recipe.custom_encoder, width, "custom_encoder")
            if self.custom_encoding
            else _Encoder(recipe, width, recipe.context)
        )
        self.leads = nn.Embedding(recipe.block_size, width)
        self.next_input = nn.Linear(covariates + 1, width)
        self.custom_decoder = None
        if recipe.custom_decoder is not None:
            self.custom_decoder = _neural_custom.build(
                recipe.custom_decoder, width, "custom_decoder"
            )
        else:
            self.self_attention = _attention(width, recipe.num_attention_heads)
            self.cross_attention = _attention(width, recipe.num_attention_heads)
            self.decode = nn.ModuleList(
                feed.decoder(
                    width,
                    self.self_attention.num_heads,
                    recipe.dim_feedforward or 2 * width,
                    recipe.activation,
                    recipe.norm_type,
                )
                for _ in range((recipe.num_decoder_layers or 1) - 1)
            )
            self.norm = feed.normalization(width, recipe.norm_type)
        hidden = recipe.dim_feedforward or width
        self.head = nn.Sequential(
            *feed.layers(width, hidden, 1, recipe.activation)
        )

    def forward(
        self, history: torch.Tensor, future: torch.Tensor
    ) -> torch.Tensor:
        source = self.input(history)
        memory = self.encode(source)
        if self.custom_encoding:
            _neural_custom.validate(memory, source, "custom_encoder")
        steps = future.shape[1]
        last = memory[:, -1:, :].expand(-1, steps, -1)
        index = torch.arange(
            1, steps + 1, device=future.device, dtype=future.dtype
        )
        baseline = index.expand(len(future), -1).unsqueeze(-1)
        query = self.next_input(torch.cat([baseline, future], dim=-1))
        query = query + self.leads.weight[:steps] + last
        if self.custom_decoder is not None:
            output = self.custom_decoder(query, memory, tgt_mask=_mask(query))
            _neural_custom.validate(output, query, "custom_decoder")
            return self.head(output).squeeze(-1)
        for layer in self.decode:
            query = layer(query, memory, tgt_mask=_mask(query))
        state = self.norm(query)
        query = (
            query
            + self.self_attention(
                state, state, state, attn_mask=_mask(state), need_weights=False
            )[0]
        )
        query = (
            query
            + self.cross_attention(query, memory, memory, need_weights=False)[0]
        )
        return self.head(query).squeeze(-1)


class PatchTransformer(nn.Module):
    """Shares one patch encoder across series and feature channels."""

    def __init__(self, recipe: _Neural, covariates: int):
        super().__init__()
        width = max(4, recipe.hidden_size)
        size = settings.patch_size(recipe.context, recipe.patch_length)
        self.patch = size
        self.stride = recipe.patch_stride or max(1, size // 2)
        self.pad = (size - recipe.context) % self.stride
        count = 1 + (recipe.context + self.pad - size) // self.stride
        self.embed = nn.Linear(size, width)
        self.encode = _Encoder(recipe, width, count)
        self.head = nn.Linear(width * count, recipe.block_size)
        self.features = nn.Linear(2 * covariates, 1) if covariates else None

    def forward(
        self, history: torch.Tensor, future: torch.Tensor
    ) -> torch.Tensor:
        batch, _, channels = history.shape
        inputs = history.transpose(1, 2)
        if self.pad:
            inputs = nn.functional.pad(inputs, (0, self.pad), mode="replicate")
        windows = inputs.unfold(2, self.patch, self.stride)
        encoded = self.encode(self.embed(windows.flatten(0, 1)))
        values = self.head(encoded.flatten(1))
        leads = values.view(batch, channels, -1)[:, :, : future.shape[1]]
        result = leads[:, 0]
        if self.features is not None:
            known = torch.cat([leads[:, 1:].transpose(1, 2), future], -1)
            result = result + self.features(known).squeeze(-1)
        return result


class _Residual(nn.Module):
    """Learns a pointwise residual update on each feature or timestep."""

    def __init__(
        self, width: int, norm_type: str | None, name: str | None = None
    ):
        super().__init__()
        if name is None or name == "gatedresidualnetwork":
            self.update = nn.Sequential(
                nn.Linear(width, width),
                nn.ELU(),
                nn.Linear(width, 2 * width),
                nn.GLU(),
            )
        else:
            self.update = nn.Sequential(
                *feed.layers(width, 2 * width, width, name)
            )
        self.norm = feed.normalization(width, norm_type)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.norm(state + self.update(state))


class _Selection(nn.Module):
    """Learns an input-dependent mixture of embedded variables."""

    def __init__(
        self,
        count: int,
        width: int,
        embedding: int,
        norm_type: str | None,
        categories=(),
        tail=0,
        indexed=False,
    ):
        super().__init__()
        self.indexed = indexed
        if indexed:
            categories = tuple((1, dim) for _, dim in categories)
        count -= sum(size for size, _ in categories)
        self.start = count - tail
        self.sizes = tuple(size for size, _ in categories)
        self.project_categories = nn.ModuleList(
            nn.Linear(dim, embedding) for _, dim in categories
        )
        self.slopes = nn.Parameter(torch.randn(count, embedding))
        self.bias = nn.Parameter(torch.randn(count, embedding))
        self.project = (
            nn.Identity()
            if embedding == width
            else nn.Sequential(nn.ELU(), nn.Linear(embedding, width))
        )
        self.transform = _Residual(width, norm_type)
        self.weights = nn.Sequential(
            nn.Linear(count + sum(dim for _, dim in categories), width),
            _Residual(width, norm_type),
            nn.Linear(width, count + len(categories)),
            nn.Softmax(dim=-1),
        )

    def forward(self, values: torch.Tensor, tables=()) -> torch.Tensor:
        if self.sizes:
            # A one-hot matrix times an embedding table is a lookup. Keep
            # gradients through the input for feature attribution.
            head = values[..., : self.start]
            tail = values[..., self.start + sum(self.sizes) :]
            offset = self.start
            vectors = []
            for size, table in zip(self.sizes, tables):
                vectors.append(
                    table(values[..., offset].long())
                    if self.indexed
                    else values[..., offset : offset + size] @ table.weight
                )
                offset += size
            scores = self.weights(torch.cat([head, *vectors, tail], -1))
            continuous = torch.cat([head, tail], -1)
            hidden = continuous.unsqueeze(-1) * self.slopes + self.bias
            categories = torch.stack(
                [
                    project(vector)
                    for project, vector in zip(self.project_categories, vectors)
                ],
                dim=2,
            )
            embedded = torch.cat(
                [
                    hidden[:, :, : self.start],
                    categories,
                    hidden[:, :, self.start :],
                ],
                dim=2,
            )
        else:
            scores = self.weights(values)
            embedded = values.unsqueeze(-1) * self.slopes + self.bias
        states = self.transform(self.project(embedded))
        return (scores.unsqueeze(-1) * states).sum(dim=2)


class Fusion(nn.Module):
    """Fuses selected variables, local LSTM states and masked attention."""

    def __init__(self, recipe: _Neural, covariates: int, categories=()):
        super().__init__()
        width = max(4, recipe.hidden_size)
        embedding = recipe.hidden_continuous_size or width
        layers = recipe.lstm_layers or 1
        self.full_attention = bool(recipe.full_attention)
        self.relative = recipe.add_relative_index
        self.context = recipe.context
        self.shift = recipe.output_chunk_shift
        self.categories = nn.ModuleList(
            nn.Embedding(size, dimension) for size, dimension in categories
        )
        probability = int(bool(recipe.quantile_levels))
        self.past = _Selection(
            covariates + 1 + int(self.relative),
            width,
            embedding,
            recipe.norm_type,
            categories,
            probability + int(self.relative),
            indexed=bool(recipe.static_embeddings),
        )
        self.future = _Selection(
            covariates + 1,
            width,
            embedding,
            recipe.norm_type,
            categories,
            probability,
            indexed=bool(recipe.static_embeddings),
        )
        self.encoder = nn.LSTM(
            width, width, num_layers=layers, batch_first=True
        )
        self.decoder = nn.LSTM(
            width, width, num_layers=layers, batch_first=True
        )
        self.local_gate = nn.Sequential(nn.Linear(width, 2 * width), nn.GLU())
        self.enrich = _Residual(width, recipe.norm_type)
        self.attend = nn.MultiheadAttention(
            width, recipe.num_attention_heads or 1, batch_first=True
        )
        self.attention_gate = nn.Sequential(
            nn.Linear(width, 2 * width), nn.GLU()
        )
        self.head = nn.Sequential(
            _Residual(width, recipe.norm_type, recipe.feed_forward),
            nn.Linear(width, 1),
        )

    def forward(
        self, history: torch.Tensor, future: torch.Tensor
    ) -> torch.Tensor:
        count = future.shape[1]
        leads = torch.arange(
            1, count + 1, device=future.device, dtype=future.dtype
        )
        if self.relative:
            last = self.context - 1
            scale = max(1, last)
            positions = (
                torch.arange(
                    self.context, device=history.device, dtype=history.dtype
                )
                / scale
            )
            channel = positions.expand(history.shape[0], -1).unsqueeze(-1)
            history = torch.cat([history, channel], -1)
            leads = (leads + last + self.shift) / scale
        inputs = torch.cat(
            [leads.expand(len(future), -1).unsqueeze(-1), future], -1
        )
        past = self.past(history, self.categories)
        known = self.future(inputs, self.categories)
        encoded, state = self.encoder(past)
        decoded, _ = self.decoder(known, state)
        local = self.local_gate(torch.cat([encoded, decoded], 1))
        enriched = self.enrich(local + torch.cat([past, known], 1))
        context = self.attend(
            enriched[:, -count:],
            enriched,
            enriched,
            attn_mask=None if self.full_attention else _mask(enriched)[-count:],
            need_weights=False,
        )[0]
        fused = self.attention_gate(context) + enriched[:, -count:]
        return self.head(fused).squeeze(-1)
