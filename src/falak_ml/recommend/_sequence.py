# SPDX-License-Identifier: SUL-1.0
"""Learns from the order in which customers chose items.

This is the idea of SASRec by Kang and McAuley (2018), a small network that
reads the earlier choices and predicts the next one.
"""

import dataclasses
import math
from typing import Any, ClassVar

import numpy as np

from falak_ml.recommend import _context
from falak_ml.recommend import _extras
from falak_ml.recommend import _linked
from falak_ml.recommend import _scores

# Wrong answers to compare with each right one in larger catalogs.
_RIVALS = 4_000
_BATCH = 128
_WIDTH = 64
_HEADS = 2
_LAYERS = 2


@dataclasses.dataclass(frozen=True, eq=False)
class Histories:
    """Choices of all customers, one customer after the other."""

    customer: np.ndarray
    item: np.ndarray
    place: np.ndarray

    @classmethod
    def read(cls, context: _context.Context) -> "Histories":
        """Puts the choices of each customer in the order of time."""
        log = context.log
        rows = np.flatnonzero(log.value > 0)
        rows = rows[np.argsort(log.customer[rows], kind="stable")]
        customer = log.customer[rows]
        return cls(customer, log.item[rows], _scores.places(customer))

    def lessons(self, length: int) -> tuple[np.ndarray, np.ndarray]:
        """Cuts histories into pieces of one length for training.

        Returns:
            The choices and what was chosen next. Items count from 1, and 0
            stands for nothing.
        """
        spot = self.place % length
        piece = np.cumsum(spot == 0) - 1
        choices = np.zeros((piece[-1] + 1, length), dtype=np.int64)
        answers = np.zeros_like(choices)
        choices[piece, spot] = self.item + 1
        same = self.customer[1:] == self.customer[:-1]
        answers[piece[:-1], spot[:-1]] = (self.item[1:] + 1) * same
        return choices, answers

    def latest(
        self, customers: int, length: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Returns the latest choices per customer and how many there are."""
        counts = np.bincount(self.customer, minlength=customers)
        skipped = np.maximum(counts - length, 0)[self.customer]
        kept = self.place >= skipped
        choices = np.zeros((customers, length), dtype=np.int64)
        spot = (self.place - skipped)[kept]
        choices[self.customer[kept], spot] = self.item[kept] + 1
        return choices, np.minimum(counts, length)


def _network(torch: Any, size: int, length: int) -> Any:
    """Builds the network with one vector per item."""
    nn = torch.nn

    class Network(nn.Module):
        """Turns the choices so far into a vector for the next one."""

        def __init__(self) -> None:
            super().__init__()
            self.items = nn.Embedding(size + 1, _WIDTH, padding_idx=0)
            self.places = nn.Parameter(torch.zeros(length, _WIDTH))
            self.liking = nn.Parameter(torch.zeros(size + 1))
            nn.init.normal_(self.items.weight, std=0.02)
            layer = nn.TransformerEncoderLayer(
                _WIDTH,
                _HEADS,
                2 * _WIDTH,
                dropout=0.2,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.layers = nn.TransformerEncoder(
                layer, _LAYERS, nn.LayerNorm(_WIDTH), enable_nested_tensor=False
            )
            closed = torch.ones(length, length, dtype=torch.bool).triu(1)
            self.register_buffer("closed", closed)

        def forward(self, choices: Any) -> Any:
            """Reads each choice together with the ones before it."""
            start = self.items(choices) * math.sqrt(_WIDTH) + self.places
            return self.layers(start, mask=self.closed, is_causal=True)

        def score(self, states: Any, items: Any) -> Any:
            """Scores the same items for every state."""
            return states @ self.items(items).T + self.liking[items]

    return Network()


def _loss(torch: Any, network: Any, choices: Any, answers: Any) -> Any:
    """Compares the scores of the right answers with those of others."""
    asked = answers > 0
    states, right = network(choices)[asked], answers[asked]
    size = network.items.num_embeddings - 1
    if size <= _RIVALS:
        table = network.score(states, torch.arange(1, size + 1))
        return torch.nn.functional.cross_entropy(table, right - 1)
    rivals = torch.randint(1, size + 1, (_RIVALS,))
    # A sample has to stand for the whole catalog.
    table = network.score(states, rivals) + math.log(size / _RIVALS)
    table = table.masked_fill(right[:, None] == rivals, -math.inf)
    own = (states * network.items(right)).sum(-1) + network.liking[right]
    table = torch.cat([own[:, None], table], dim=1)
    first = torch.zeros(len(right), dtype=torch.long)
    return torch.nn.functional.cross_entropy(table, first)


def _train(
    torch: Any,
    network: Any,
    lessons: tuple[np.ndarray, np.ndarray],
    epochs: int,
) -> None:
    """Goes through all lessons several times in random order."""
    useful = lessons[1].any(axis=1)
    choices, answers = (torch.from_numpy(part[useful]) for part in lessons)
    steps = epochs * math.ceil(len(choices) / _BATCH)
    if not steps:
        return
    tuner = torch.optim.AdamW(network.parameters(), weight_decay=0.01)
    pace = torch.optim.lr_scheduler.OneCycleLR(tuner, 3e-3, total_steps=steps)
    for _ in range(epochs):
        for rows in torch.randperm(len(choices)).split(_BATCH):
            tuner.zero_grad()
            _loss(torch, network, choices[rows], answers[rows]).backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            tuner.step()
            pace.step()


@dataclasses.dataclass(frozen=True, eq=False)
class _Read:
    """Keeps one vector per customer and one per item."""

    customers: np.ndarray
    items: np.ndarray
    known: np.ndarray

    def scores(self, customers: np.ndarray) -> _scores.Product:
        """Returns the scores of the given customers."""
        size = self.items.shape[1]
        return _scores.Product(
            self.customers[customers],
            self.items,
            np.arange(size),
            size,
            self.known[customers],
        )


@dataclasses.dataclass(frozen=True)
class Next:
    """Predicts the next choice from the order of the latest ones.

    Attributes:
        length: Number of latest choices to read.
        epochs: Times to go through all events. Training time grows with it.
    """

    length: int = 50
    epochs: int = 10
    reason: ClassVar[str] = "Often comes next after such choices"
    teller: ClassVar[_linked.Together] = _linked.Together()

    def fit(self, context: _context.Context) -> _Read:
        """Trains the network and reads every customer's latest choices."""
        torch = _extras.load("torch", "recommend-order")
        histories = Histories.read(context)
        rows, size = context.log.shape
        choices, counts = histories.latest(rows, self.length)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(context.seed)
            network = _network(torch, size, self.length)
            if len(histories.item):
                lessons = histories.lessons(self.length)
                _train(torch, network, lessons, self.epochs)
        network.eval()
        with torch.inference_mode():
            states = [
                network(part)[torch.arange(len(part)), last]
                for part, last in zip(
                    torch.from_numpy(choices).split(1_000),
                    torch.from_numpy(np.maximum(counts - 1, 0)).split(1_000),
                )
            ]
            items = network.items.weight[1:].numpy().copy()
            liking = network.liking[1:].numpy().copy()
        vectors = np.concatenate([part.numpy() for part in states])
        ones = np.ones((rows, 1), dtype=np.float32)
        return _Read(
            np.hstack([vectors, ones]),
            np.vstack([items.T, liking]),
            counts > 0,
        )
