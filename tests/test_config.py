"""Pruebas de la selección de dataset que lleva la configuración de ejecución."""

from __future__ import annotations

import pytest

import datasets
from config import Config


def test_config_rejects_unknown_dataset_name() -> None:
    with pytest.raises(ValueError) as excinfo:
        Config(dataset="diabets")

    message = str(excinfo.value)
    assert "diabets" in message
    assert "synthetic" in message


@pytest.mark.parametrize("name", datasets.list_datasets())
def test_config_accepts_every_registered_dataset(name: str) -> None:
    assert Config(dataset=name).dataset == name


def test_config_still_validates_the_synthetic_branch() -> None:
    with pytest.raises(ValueError, match="n debe ser > 2 y p debe ser > 1"):
        Config(dataset="synthetic", n=2)

    with pytest.raises(ValueError, match="requiere 1 <= k_true <= k <= p"):
        Config(dataset="synthetic", n=40, p=12, k=3, k_true=9)
