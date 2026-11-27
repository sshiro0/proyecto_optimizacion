"""Backwards-compatible facade over the synthetic provider.

The generator now lives in ``datasets/synthetic.py`` and produces the shared
``datasets.base.Dataset`` contract. This module keeps the historical
``make_dataset(cfg)`` entry point working until the CLI selects datasets
explicitly.
"""

from __future__ import annotations

from config import Config
from datasets.base import Dataset
from datasets.synthetic import SyntheticSpec
from datasets.synthetic import make_dataset as _make_dataset

__all__ = ["Dataset", "SyntheticSpec", "make_dataset"]


def make_dataset(cfg: Config) -> Dataset:
    """Build the synthetic instance described by ``cfg``."""
    spec = SyntheticSpec(
        n=cfg.n,
        p=cfg.p,
        k_true=cfg.k_true,
        snr=cfg.snr,
        noise=cfg.noise,
        correlation=cfg.correlation,
        intercept=cfg.intercept,
    )
    return _make_dataset(spec, seed=cfg.seed, test_size=cfg.test_size)
