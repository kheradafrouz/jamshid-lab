"""Synthetic datasets for smoke tests.

These verify that every architecture can *learn* a next-token task without
requiring the on-disk corpus. All generators are deterministic given a seed.

- ``markov``: first-order Markov chain over the vocabulary with skewed
  transition probabilities. The stationary entropy is far below
  ``log(vocab_size)``, so a trained model must reach loss clearly below the
  uniform baseline; smoke experiments fail if it does not.
- ``zipf``: i.i.d. Zipf-distributed tokens (learnable unigram statistics).
- ``repeat``: documents of repeated random phrases (long-range copy task).
"""

from __future__ import annotations

import random

import numpy as np
import torch
from torch.utils.data import Dataset



def _seed_worker(worker_id: int) -> None:
    """Seed NumPy and Python consistently inside each DataLoader worker."""
    del worker_id
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)

def _build_markov_chain(
    vocab_size: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Build sparse next-token supports and cumulative probabilities.

    Storage is O(vocab_size * support), rather than O(vocab_size**2) for a
    mostly-zero dense matrix. This matters when synthetic vocabularies grow.
    """
    support = max(2, vocab_size // 8)
    targets = np.empty((vocab_size, support), dtype=np.int32)
    cumulative = np.empty((vocab_size, support), dtype=np.float64)
    for state in range(vocab_size):
        targets[state] = rng.choice(vocab_size, size=support, replace=False)
        weights = rng.dirichlet(np.ones(support))
        cumulative[state] = np.cumsum(weights)
    cumulative[:, -1] = 1.0
    return targets, cumulative


class SyntheticLMDataset(Dataset):
    """Deterministic synthetic language-modeling dataset."""

    def __init__(
        self,
        n_samples: int,
        seq_len: int,
        vocab_size: int,
        pattern: str = "markov",
        seed: int = 7,
        transition_seed: int | None = None,
    ):
        if seq_len < 2:
            raise ValueError("seq_len must be >= 2")
        if vocab_size < 4:
            raise ValueError("vocab_size must be >= 4")
        if pattern not in ("markov", "zipf", "repeat"):
            raise ValueError(f"Unknown synthetic pattern: {pattern!r}")
        self.n_samples = int(n_samples)
        if self.n_samples <= 0:
            raise ValueError("n_samples must be positive")
        self.seq_len = int(seq_len)
        self.vocab_size = int(vocab_size)
        self.pattern = pattern

        rng = np.random.default_rng(seed)
        if pattern == "markov":
            transition_rng = np.random.default_rng(
                seed if transition_seed is None else transition_seed
            )
            self._transition_targets, self._transition_cdf = _build_markov_chain(
                vocab_size, transition_rng
            )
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
        # Vectorized categorical sampling from each previous state's support.
        support = self._transition_targets.shape[1]
        for t in range(1, self.seq_len):
            draws = rng.random(self.n_samples)
            prev = data[:, t - 1]
            cdf = self._transition_cdf[prev]  # [n, support]
            choice = (cdf < draws[:, None]).sum(axis=1)
            choice = np.minimum(choice, support - 1)
            data[:, t] = self._transition_targets[prev, choice]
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
        transition_seed=data_config.synthetic_seed,
    )
    val_set = SyntheticLMDataset(
        n_samples=max(64, data_config.synthetic_n_samples // 8),
        seq_len=data_config.synthetic_seq_len,
        vocab_size=data_config.synthetic_vocab_size,
        pattern=data_config.synthetic_pattern,
        seed=data_config.synthetic_seed + 1,
        transition_seed=data_config.synthetic_seed,
    )
    generator = torch.Generator()
    generator.manual_seed(data_config.seed)

    pin_memory = bool(data_config.pin_memory and torch.cuda.is_available())
    worker_options = (
        {"persistent_workers": True, "prefetch_factor": data_config.prefetch_factor}
        if num_workers > 0 else {}
    )
    train_loader = DataLoader(
        train_set,
        batch_size=train_batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=_seed_worker,
        collate_fn=collate_windows,
        generator=generator,
        **worker_options,
    )
    val_generator = torch.Generator()
    val_generator.manual_seed(data_config.seed + 1)
    val_loader = DataLoader(
        val_set,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=_seed_worker,
        collate_fn=collate_windows,
        generator=val_generator,
        **worker_options,
    )
    if len(train_loader) == 0:
        raise ValueError(
            "Synthetic training set is smaller than one full batch; "
            "increase synthetic_n_samples or reduce train_batch_size."
        )
    return {"train": train_loader, "validation": val_loader}


def collate_windows(batch):
    windows = np.stack(batch, axis=0).astype(np.int64, copy=False)
    tokens = torch.from_numpy(windows)
    x = tokens[:, :-1].contiguous()
    y = tokens[:, 1:].contiguous()
    return x, y
