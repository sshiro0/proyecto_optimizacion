"""Providers de dataset uniformes para el benchmark de L0 + MAE.

Todos los solvers consumen el mismo contrato :class:`Dataset`, y cada instancia
proviene de un provider registrado en este paquete. ``list_datasets`` informa los
nombres registrados y ``load`` materializa uno de ellos. Los providers que
incluye este paquete son el generador sintético y los tres datasets reales
almacenados en el repositorio. La fuente, la licencia y la cita de cada uno
están en su ``Provenance``, y se imprimen en cada informe que genera la
herramienta.
"""

from __future__ import annotations

from . import diabetes
from . import parkinsons
from . import prostate
from . import riboflavin
from . import synthetic
from .base import (
    Dataset,
    DatasetError,
    DatasetProvider,
    Provenance,
    UnknownDatasetError,
    split_train_test,
)
from .sources import (
    DATA_DIR,
    MANIFEST_NAME,
    SourceError,
    VendoredFile,
    expected_sha256,
    read_manifest,
    sha256_bytes,
    sha256_file,
)
from .diabetes import DiabetesProvider
from .parkinsons import ParkinsonsProvider
from .prostate import ProstateProvider
from .riboflavin import RiboflavinProvider
from .synthetic import SyntheticProvider, SyntheticSpec

__all__ = [
    "DATA_DIR",
    "MANIFEST_NAME",
    "Dataset",
    "DatasetError",
    "DatasetProvider",
    "DiabetesProvider",
    "ParkinsonsProvider",
    "Provenance",
    "ProstateProvider",
    "RiboflavinProvider",
    "SourceError",
    "SyntheticProvider",
    "SyntheticSpec",
    "UnknownDatasetError",
    "VendoredFile",
    "expected_sha256",
    "get_provider",
    "list_datasets",
    "load",
    "read_manifest",
    "register",
    "sha256_bytes",
    "sha256_file",
    "split_train_test",
    "unregister",
]

_REGISTRY: dict[str, DatasetProvider] = {}


def register(provider: DatasetProvider) -> None:
    """Añade un provider al registro, reemplazando la entrada anterior."""
    name = getattr(provider, "name", "")
    if not name:
        raise DatasetError("un provider de dataset debe exponer un 'name' no vacío")
    _REGISTRY[name] = provider


def unregister(name: str) -> None:
    """Elimina un provider; los nombres desconocidos se ignoran."""
    _REGISTRY.pop(name, None)


def list_datasets() -> list[str]:
    """Nombres de los datasets registrados, ordenados."""
    return sorted(_REGISTRY)


def get_provider(name: str) -> DatasetProvider:
    """El provider registrado con el nombre ``name``."""
    try:
        return _REGISTRY[name]
    except KeyError:
        available = ", ".join(list_datasets()) or "(ninguno)"
        raise UnknownDatasetError(
            f"dataset desconocido {name!r}; datasets registrados: {available}"
        ) from None


def load(
    name: str, *, seed: int = 0, test_size: int = 0, **options: object
) -> Dataset:
    """Carga un dataset registrado por su nombre."""
    provider = get_provider(name)
    dataset = provider.load(seed=seed, test_size=test_size, **options)
    if not isinstance(dataset, Dataset):
        raise DatasetError(
            f"el provider {name!r} devolvió {type(dataset).__name__}, "
            "se esperaba Dataset"
        )
    return dataset


# Providers incluidos en el paquete. Añade una línea por cada fuente nueva.
register(synthetic.SyntheticProvider())
register(prostate.ProstateProvider())
register(parkinsons.ParkinsonsProvider())
register(diabetes.DiabetesProvider())
register(riboflavin.RiboflavinProvider())
