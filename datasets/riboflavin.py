"""El provider de riboflavin.

El archivo almacenado es el dataset ``riboflavin`` del paquete R ``hdi``,
convertido una vez a CSV desde el miembro ``riboflavin.RData`` del tarball de
CRAN. Son 71 observaciones sobre 4.088 genes de expresión génica de *Bacillus
subtilis*, con la respuesta ``y``: el logaritmo del ritmo de producción de
riboflavina.

Es el único dataset en el régimen ``p >> n`` (4.088 variables contra 71
observaciones), que es donde la penalización L0 es la herramienta natural. El
paquete está archivado en CRAN desde el 2026-07-10, de modo que la URL y el
digest son fijos. La fuente, la licencia y la cita están en el ``Provenance``
de este provider.
"""

from __future__ import annotations

import numpy as np

from .base import Dataset, DatasetError, Provenance, split_train_test
from .sources import VendoredFile, expected_sha256

FILE_NAME = "riboflavin.csv.gz"
SOURCE_URL = (
    "https://cran.r-project.org/src/contrib/Archive/hdi/hdi_0.1-10.tar.gz"
)
SOURCE = "hdi (R package)"
LICENSE = "GPL (hdi package)"
CITATION = (
    "Dezeure, Bühlmann, Meier y Meinshausen (2015), High-Dimensional Inference: "
    "Confidence Intervals, p-values and R-Software hdi, Statistical Science "
    "30 (4), 533-558"
)

TARGET = "y"

#: Dimensiones del archivo almacenado.
EXPECTED_OBSERVATIONS = 71
EXPECTED_FEATURES = 4088


def read_riboflavin_table() -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """Lee el CSV almacenado en ``(X, y, nombres)``.

    El archivo tiene una fila de encabezado con la respuesta y un nombre por
    gen, y una fila por observación. Todos los valores se analizan como
    flotantes.
    """
    header, rows = VendoredFile(FILE_NAME).read_csv()
    if not header:
        raise DatasetError(f"{FILE_NAME}: el archivo almacenado no tiene encabezado")
    if header[0] != TARGET:
        raise DatasetError(
            f"{FILE_NAME}: la primera columna debería ser {TARGET!r}, "
            f"es {header[0]!r}"
        )

    feature_names = tuple(header[1:])
    if len(feature_names) != EXPECTED_FEATURES:
        raise DatasetError(
            f"{FILE_NAME}: {len(feature_names)} variables, se esperaban "
            f"{EXPECTED_FEATURES}"
        )
    if len(rows) != EXPECTED_OBSERVATIONS:
        raise DatasetError(
            f"{FILE_NAME}: {len(rows)} observaciones, se esperaban "
            f"{EXPECTED_OBSERVATIONS}"
        )

    width = len(header)
    for number, row in enumerate(rows, start=1):
        if len(row) != width:
            raise DatasetError(
                f"{FILE_NAME}: la fila {number} tiene {len(row)} campos, "
                f"se esperaban {width}"
            )

    try:
        values = np.array(rows, dtype=float)
    except ValueError:
        for number, row in enumerate(rows, start=1):
            try:
                [float(value) for value in row]
            except ValueError:
                raise DatasetError(
                    f"{FILE_NAME}: la fila {number} tiene un valor que no es numérico"
                ) from None
        raise

    return values[:, 1:], values[:, 0], feature_names


def make_riboflavin(*, seed: int = 0, test_size: int = 0) -> Dataset:
    """Construye la instancia de regresión de riboflavina.

    No hay ground truth conocido para este dataset, así que el soporte
    verdadero y los coeficientes quedan desconocidos.
    """
    X, y, feature_names = read_riboflavin_table()
    X, y, X_test, y_test = split_train_test(X, y, test_size, seed)

    provenance = Provenance(
        source=SOURCE,
        url=SOURCE_URL,
        license=LICENSE,
        sha256=expected_sha256(FILE_NAME),
        citation=CITATION,
    )

    return Dataset(
        X=X,
        y=y,
        name="riboflavin",
        feature_names=feature_names,
        target_name=TARGET,
        provenance=provenance,
        notes=(
            "71 observaciones y 4.088 genes de expresión génica de Bacillus "
            "subtilis; la respuesta es el logaritmo del ritmo de producción de "
            "riboflavina. No hay ground truth conocido, así que el soporte "
            "verdadero y los coeficientes son desconocidos."
        ),
        X_test=X_test,
        y_test=y_test,
    )


class RiboflavinProvider:
    """Fuente de instancias reales de alta dimensionalidad, sin ground truth."""

    name = "riboflavin"
    description = (
        "Riboflavina (paquete R hdi): 71 observaciones x 4088 genes, con el "
        "logaritmo del ritmo de producción de riboflavina como respuesta"
    )

    def load(
        self,
        *,
        seed: int = 0,
        test_size: int = 0,
        **options: object,
    ) -> Dataset:
        if options:
            raise DatasetError(
                f"el provider riboflavin no acepta las opciones: {sorted(options)}"
            )
        return make_riboflavin(seed=seed, test_size=test_size)
