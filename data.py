from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config import Config


@dataclass
class Dataset:
    X: np.ndarray
    y: np.ndarray
    beta_true: np.ndarray
    support_true: np.ndarray
    intercept_true: float
    noise_scale: float
    X_test: np.ndarray | None = None
    y_test: np.ndarray | None = None


def make_dataset(cfg: Config) -> Dataset:
    rng = np.random.default_rng(cfg.seed)
    distance = np.abs(np.subtract.outer(np.arange(cfg.p), np.arange(cfg.p)))
    covariance = cfg.correlation**distance
    X = rng.normal(size=(cfg.n, cfg.p)) @ np.linalg.cholesky(covariance).T

    support = rng.choice(cfg.p, size=cfg.k_true, replace=False)
    magnitudes = np.array([3.0, 2.0, 1.5, 1.25, 1.0, 0.8, 0.6, 0.5])[: cfg.k_true]
    signs = rng.choice([-1.0, 1.0], size=cfg.k_true)
    beta = np.zeros(cfg.p)
    beta[support] = magnitudes * signs

    signal = X @ beta
    signal_scale = float(np.sqrt(np.mean(signal**2)))
    noise_scale = signal_scale / cfg.snr if signal_scale > 0 else 1.0
    if cfg.noise == "gaussian":
        noise = rng.normal(0.0, noise_scale, size=cfg.n)
    else:
        noise = rng.laplace(0.0, noise_scale / np.sqrt(2.0), size=cfg.n)
    y = cfg.intercept + signal + noise

    X_test = None
    y_test = None
    if cfg.test_size:
        order = rng.permutation(cfg.n)
        test_idx = order[: cfg.test_size]
        train_idx = order[cfg.test_size :]
        X_test = X[test_idx].copy()
        y_test = y[test_idx].copy()
        X = X[train_idx].copy()
        y = y[train_idx].copy()

    return Dataset(
        X=X,
        y=y,
        beta_true=beta,
        support_true=np.sort(support),
        intercept_true=cfg.intercept,
        noise_scale=noise_scale,
        X_test=X_test,
        y_test=y_test,
    )
