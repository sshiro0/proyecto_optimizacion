"""Instancia de regresión de diabetes, desde los archivos raw de scikit-learn.

Dos archivos almacenados respaldan este provider, ambos delimitados por
espacios y ambos sin fila de encabezado:

``diabetes_data_raw.csv.gz``
    442 filas x 10 columnas: las variables de base de 442 pacientes diabéticos.
``diabetes_target.csv.gz``
    442 filas x 1 columna: la respuesta ``y``, una medida cuantitativa de la
    progresión de la enfermedad un año después de la línea base, con valores en
    ``[25, 346]``.

Las diez columnas de variables, en el orden del archivo, son ``age``, ``sex``,
``bmi``, ``bp`` y las seis mediciones de suero sanguíneo ``s1``..``s6``. La
respuesta no forma parte del archivo raw: se lee del archivo de respuestas
separado, un valor por fila, en el mismo orden que las filas de variables.

Con ``interactions=True`` la instancia crece hasta 55 columnas. Las diez
variables originales conservan sus posiciones y cada producto por pares de las
diez originales se añade detrás de ellas, en este orden determinista: para
``i`` desde ``0`` hasta ``p-1`` y, para cada ``i``, para ``j`` desde ``i+1``
hasta ``p-1``, se añade la columna ``"<name_i>_x_<name_j>"``. La primera columna
añadida es por tanto ``age_x_sex`` y la última es ``s5_x_s6``.
"""

from __future__ import annotations

import numpy as np

from .base import Dataset, DatasetError, Provenance, split_train_test
from .sources import VendoredFile, expected_sha256

RAW_FILENAME = "diabetes_data_raw.csv.gz"
TARGET_FILENAME = "diabetes_target.csv.gz"

FEATURE_NAMES: tuple[str, ...] = (
    "age",
    "sex",
    "bmi",
    "bp",
    "s1",
    "s2",
    "s3",
    "s4",
    "s5",
    "s6",
)
TARGET_NAME = "y"


def interaction_feature_names(
    names: tuple[str, ...] = FEATURE_NAMES,
) -> tuple[str, ...]:
    """Nombres de los productos por pares, en el orden de adición documentado.

    ``i`` va desde ``0`` hasta ``p-1`` y, para cada ``i``, ``j`` va desde
    ``i+1`` hasta ``p-1``, de modo que el resultado tiene ``p * (p - 1) / 2``
    entradas.
    """
    return tuple(
        f"{names[i]}_x_{names[j]}"
        for i in range(len(names))
        for j in range(i + 1, len(names))
    )


def _parse_floats(rows: list[list[str]], filename: str) -> list[list[float]]:
    parsed: list[list[float]] = []
    for index, row in enumerate(rows):
        try:
            parsed.append([float(value) for value in row])
        except ValueError as exc:
            raise DatasetError(
                f"diabetes: la fila {index} de {filename} no es numérica: {row!r}"
            ) from exc
    return parsed


def make_diabetes(
    *, seed: int = 0, test_size: int = 0, interactions: bool = False
) -> Dataset:
    """Carga la instancia de diabetes almacenada.

    ``interactions=True`` añade cada producto por pares de las diez variables.
    """
    raw_rows = VendoredFile(RAW_FILENAME).read_rows(delimiter=None)
    target_rows = VendoredFile(TARGET_FILENAME).read_rows(delimiter=None)
    if not raw_rows:
        raise DatasetError(f"diabetes: {RAW_FILENAME} no contiene filas")

    width = len(FEATURE_NAMES)
    for index, row in enumerate(raw_rows):
        if len(row) != width:
            raise DatasetError(
                f"diabetes: la fila {index} de {RAW_FILENAME} tiene {len(row)} "
                f"campos, se esperaban {width}"
            )
    for index, row in enumerate(target_rows):
        if len(row) != 1:
            raise DatasetError(
                f"diabetes: la fila {index} de {TARGET_FILENAME} tiene {len(row)} "
                "campos, se esperaba 1"
            )

    X = np.array(_parse_floats(raw_rows, RAW_FILENAME), dtype=float)
    y = np.array(
        [row[0] for row in _parse_floats(target_rows, TARGET_FILENAME)], dtype=float
    )
    if X.shape[0] != y.shape[0]:
        raise DatasetError(
            f"diabetes: {X.shape[0]} filas de variables pero {y.shape[0]} "
            "valores de respuesta"
        )

    feature_names = FEATURE_NAMES
    if interactions:
        pairs = tuple(
            (i, j) for i in range(width) for j in range(i + 1, width)
        )
        products = np.column_stack([X[:, i] * X[:, j] for i, j in pairs])
        X = np.hstack([X, products])
        feature_names = FEATURE_NAMES + interaction_feature_names(FEATURE_NAMES)

    X, y, X_test, y_test = split_train_test(X, y, test_size, seed)

    provenance = Provenance(
        source="scikit-learn",
        url=(
            "https://raw.githubusercontent.com/scikit-learn/scikit-learn/main/"
            "sklearn/datasets/data/diabetes_data_raw.csv.gz"
        ),
        license="public domain (Efron et al., 2004)",
        sha256=expected_sha256(RAW_FILENAME),
        citation="Efron et al. (2004), diabetes dataset redistributed with scikit-learn",
    )

    return Dataset(
        X=X,
        y=y,
        name="diabetes",
        feature_names=feature_names,
        target_name=TARGET_NAME,
        provenance=provenance,
        notes=(
            "Regresión de diabetes de Efron et al. (2004): 442 pacientes, 10 "
            "variables de base (age, sex, bmi, bp y seis mediciones de suero "
            "sanguíneo); la respuesta es la progresión de la enfermedad un año "
            "después de la línea base. No hay ground truth conocido, así que el "
            "soporte verdadero y los coeficientes son desconocidos."
        ),
        X_test=X_test,
        y_test=y_test,
    )


class DiabetesProvider:
    """Fuente de instancias reales sin ground truth."""

    name = "diabetes"
    description = (
        "Regresión de diabetes de Efron et al. (2004) (442x10), con variables "
        "de interacción por pares opcionales"
    )

    def load(
        self,
        *,
        seed: int = 0,
        test_size: int = 0,
        interactions: bool = False,
        **options: object,
    ) -> Dataset:
        if options:
            raise DatasetError(
                f"el provider diabetes no acepta las opciones: {sorted(options)}"
            )
        return make_diabetes(
            seed=seed, test_size=test_size, interactions=interactions
        )
