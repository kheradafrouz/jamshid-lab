"""Synthetic datasets for smoke tests.

These verify that every architecture can *learn* a next-token task without
requiring the on-disk corpus. All generators are deterministic given a seed.

- ``markov``: 2nd-order Markov chain over the vocabulary with skewed
  transition probabilities. The stationary entropy is far below
  ``log(vocab_size)``, so a trained model must reach loss clearly below the
  uniform baseline; smoke experiments fail if it does not.
- ``zipf``: i.i.d. Zipf-distributed tokens (learnable unigram statistics).
- ``repeat``: documents of repeated random phrases (long-range copy task).
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


def _build_markov_chain(vocab_size: int, rng: np.random.Generator) -> np.ndarray:
    """Random sparse transition table: each state emits from a small support."""
    support = max(2, vocab_size // 8)
    transitions = np.zeros((vocab_size, vocab_size), dtype=np.float64)
    for state in range(vocab_size):
        targets = rng.choice(vocab_size, size=support, replace=False)
        weights = rng.dirichlet(np.ones(support))
        transitions[state, targets] = weights
    return transitions


class SyntheticLMDataset(Dataset):
    """Deterministic synthetic language-modeling dataset."""

    def __init__(
        self,
        n_samples: int,
        seq_len: int,
        vocab_size: int,
        pattern: str = "markov",
        seed: int = 7,
    ):
        if seq_len < 2:
            raise ValueError("seq_len must be >= 2")
        if vocab_size < 4:
            raise ValueError("vocab_size must be >= 4")
        if pattern not in ("markov", "zipf", "repeat"):
            raise ValueError(f"Unknown synthetic pattern: {pattern!r}")
        self.n_samples = int(n_samples)
        self.seq_len = int(seq_len)
        self.vocab_size = int(vocab_size)
        self.pattern = pattern

        rng = np.random.default_rng(seed)
        if pattern == "markov":
            self._transitions = _build_markov_chain(vocab_size, rng)
            self._data = self._generate_markov(rng)
        elif pattern == "zipf":
            ranks = np.arange(1, vocab_size + 1, dtype=np.float64)
            probs = 1.0 / ranks
            probs /= probs.sum()
            self._data = rng.choice(
                vocab_size, size=(self.n_samples, self.seq_len), p=probs
            ).astype(np.int64)
        else:  # repeat
            phrase_len = max(4, self.seq_len // 8)
            phrases = rng.integers(
                0, vocab_size, size=(self.n_samples, phrase_len), dtype=np.int64
            )
            tiles = int(np.ceil(self.seq_len / phrase_len))
            self._data = np.tile(phrases, (1, tiles))[:, : self.seq_len]

        self._data = self._data.astype(np.int64)

    def _generate_markov(self, rng: np.random.Generator) -> np.ndarray:
        data = np.zeros((self.n_samples, self.seq_len), dtype=np.int64)
        states = rng.integers(0, self.vocab_size, size=self.n_samples)
        data[:, 0] = states
        # Vectorized sampling row by row through cumulative probabilities.
        cumulative = np.cumsum(self._transitions, axis=1)
        cumulative /= cumulative[:, -1:]
        for t in range(1, self.seq_len):
            draws = rng.random(self.n_samples)
            prev = data[:, t - 1]
            rows = cumulative[prev]                       # [n, vocab]
            next_states = (rows < draws[:, None]).sum(axis=1)
            data[:, t] = np.clip(next_states, 0, self.vocab_size - 1)
        return data

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, index: int) -> np.ndarray:
        return self._data[index]

    @property
    def uniform_loss_baseline(self) -> float:
        """ln(vocab_size): expected loss of an untrained model."""
        import math

        return math.log(self.vocab_size)


def synthetic_dataloaders(data_config, train_batch_size: int, eval_batch_size: int,
                          num_workers: int = 0):
    """Build train/validation DataLoaders over a synthetic corpus."""
    from torch.utils.data import DataLoader

    train_set = SyntheticLMDataset(
        n_samples=data_config.synthetic_n_samples,
        seq_len=data_config.synthetic_seq_len,
        vocab_size=data_config.synthetic_vocab_size,
        pattern=data_config.synthetic_pattern,
        seed=data_config.synthetic_seed,
    )
    val_set = SyntheticLMDataset(
        n_samples=max(64, data_config.synthetic_n_samples // 8),
        seq_len=data_config.synthetic_seq_len,
        vocab_size=data_config.synthetic_vocab_size,
        pattern=data_config.synthetic_pattern,
        seed=data_config.synthetic_seed + 1,
    )
    generator = torch.Generator()
    generator.manual_seed(data_config.seed)

    train_loader = DataLoader(
        train_set,
        batch_size=train_batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        collate_fn=collate_windows,
        generator=generator,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_windows,
    )
    return {"train": train_loader, "validation": val_loader}


def collate_windows(batch):
    windows = np.stack(batch, axis=0).astype(np.int64, copy=False)
    tokens = torch.from_numpy(windows)
    x = tokens[:, :-1].contiguous()
    y = tokens[:, 1:].contiguous()
    return x, y
