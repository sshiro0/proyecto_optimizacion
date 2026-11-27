from __future__ import annotations

from . import diabetes
from . import parkinsons
from . import prostate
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
    """Add a provider to the registry, replacing any previous entry of that name."""
    name = getattr(provider, "name", "")
    if not name:
        raise DatasetError("a dataset provider must expose a non-empty 'name'")
    _REGISTRY[name] = provider


def unregister(name: str) -> None:
    """Remove a provider; unknown names are ignored."""
    _REGISTRY.pop(name, None)


def list_datasets() -> list[str]:
    """Registered dataset names, sorted."""
    return sorted(_REGISTRY)


def get_provider(name: str) -> DatasetProvider:
    """The provider registered under ``name``."""
    try:
        return _REGISTRY[name]
    except KeyError:
        available = ", ".join(list_datasets()) or "(none)"
        raise UnknownDatasetError(
            f"unknown dataset {name!r}; registered datasets: {available}"
        ) from None


def load(
    name: str, *, seed: int = 0, test_size: int = 0, **options: object
) -> Dataset:
    """Load a registered dataset by name."""
    provider = get_provider(name)
    dataset = provider.load(seed=seed, test_size=test_size, **options)
    if not isinstance(dataset, Dataset):
        raise DatasetError(
            f"provider {name!r} returned {type(dataset).__name__}, expected Dataset"
        )
    return dataset


# Providers shipped with the package. Add one line per new dataset source.
register(synthetic.SyntheticProvider())
register(prostate.ProstateProvider())
register(parkinsons.ParkinsonsProvider())
register(diabetes.DiabetesProvider())
