"""El provider de cáncer de próstata.

El archivo almacenado es el dataset ``prostate`` del paquete R ElemStatLearn,
convertido una vez a CSV desde el miembro ``.RData`` del archivo de CRAN con
R 4.6.1, de modo que en tiempo de ejecución no hace falta ninguna dependencia
de R. Contiene 97 observaciones sobre ocho variables, con la respuesta
``lpsa``. La columna ``train`` es un marcador de partición y no una variable,
por lo que se descarta.

La variante Stata de 380x9 del mismo estudio, que es la que usa la referencia
del libro de texto, se menciona como fuente alternativa; no es la que está
almacenada. La fuente, la licencia y la cita de lo que sí se usa están en el
``Provenance`` de este provider.
"""

from __future__ import annotations

import numpy as np

from .base import Dataset, DatasetError, Provenance, split_train_test
from .sources import VendoredFile, expected_sha256

FILE_NAME = "prostate.csv"
SOURCE_URL = (
    "https://cran.r-project.org/src/contrib/Archive/ElemStatLearn/"
    "ElemStatLearn_2015.6.26.2.tar.gz"
)
SOURCE = "ElemStatLearn (R package)"
LICENSE = "GPL-2 (ElemStatLearn package); underlying data public (Stata prostate.dta)"
CITATION = "ElemStatLearn::prostate, from the Stata prostate cancer dataset"

TARGET = "lpsa"
FEATURE_NAMES = (
    "lcavol",
    "lweight",
    "age",
    "lbph",
    "svi",
    "lcp",
    "gleason",
    "pgg45",
)


def read_prostate_table() -> tuple[np.ndarray, np.ndarray]:
    """Lee el CSV almacenado en ``(X, y)``.

    El archivo tiene una fila de encabezado y una fila por observación. Todos
    los valores se analizan como flotantes; las columnas que no son ni una
    variable ni la respuesta (el marcador de partición ``train``) se descartan
    sin analizarse.
    """
    header, rows = VendoredFile(FILE_NAME).read_csv()
    if not header:
        raise DatasetError(f"{FILE_NAME}: el archivo almacenado no tiene encabezado")

    positions = {name: position for position, name in enumerate(header)}
    missing = [name for name in (*FEATURE_NAMES, TARGET) if name not in positions]
    if missing:
        raise DatasetError(f"{FILE_NAME}: faltan las columnas {missing}")

    width = len(header)
    for number, row in enumerate(rows, start=1):
        if len(row) != width:
            raise DatasetError(
                f"{FILE_NAME}: la fila {number} tiene {len(row)} campos, "
                f"se esperaban {width}"
            )

    values: list[list[float]] = []
    for number, row in enumerate(rows, start=1):
        try:
            values.append([float(row[positions[name]]) for name in FEATURE_NAMES])
        except ValueError as exc:
            raise DatasetError(f"{FILE_NAME}: la fila {number} no es numérica") from exc

    try:
        y = np.array(
            [float(row[positions[TARGET]]) for row in rows], dtype=float
        ).reshape(-1)
    except ValueError as exc:
        raise DatasetError(
            f"{FILE_NAME}: la columna '{TARGET}' no es numérica"
        ) from exc

    X = np.array(values, dtype=float).reshape(len(rows), len(FEATURE_NAMES))
    return X, y


class ProstateProvider:
    """Instancia de regresión de cáncer de próstata del paquete ElemStatLearn."""

    name = "prostate"
    description = (
        "Regresión de cáncer de próstata sobre la instancia de ElemStatLearn de "
        "97 observaciones, con respuesta lpsa"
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
                f"el provider prostate no acepta las opciones: {sorted(options)}"
            )

        X, y = read_prostate_table()
        observations = y.shape[0]
        X, y, X_test, y_test = split_train_test(X, y, test_size, seed)

        return Dataset(
            X=X,
            y=y,
            name="prostate",
            feature_names=FEATURE_NAMES,
            target_name=TARGET,
            provenance=Provenance(
                source=SOURCE,
                url=SOURCE_URL,
                license=LICENSE,
                sha256=expected_sha256(FILE_NAME),
                citation=CITATION,
            ),
            notes=(
                f"El archivo de origen tiene {observations} observaciones; la "
                f"columna 'train', que marca la partición, se descartó y quedan "
                f"{len(FEATURE_NAMES)} variables."
            ),
            X_test=X_test,
            y_test=y_test,
        )
