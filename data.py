"""Fachada compatible hacia atrás sobre el provider sintético.

El generador vive ahora en ``datasets/synthetic.py`` y produce el contrato
compartido ``datasets.base.Dataset``. Este módulo mantiene en funcionamiento
el punto de entrada histórico ``make_dataset(cfg)`` hasta que la CLI seleccione
los datasets de forma explícita.
"""

from __future__ import annotations

from config import Config
from datasets.base import Dataset
from datasets.synthetic import SyntheticSpec
from datasets.synthetic import make_dataset as _make_dataset

__all__ = ["Dataset", "SyntheticSpec", "make_dataset"]


def make_dataset(cfg: Config) -> Dataset:
    """Construye la instancia sintética descrita por ``cfg``."""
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
