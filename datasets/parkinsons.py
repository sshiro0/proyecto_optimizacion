"""El provider de Parkinsons Telemonitoring.

El archivo almacenado viene del UCI ML Repository, dataset id 189: 5,875
grabaciones de voz de 42 pacientes, con la puntuación UPDRS del clínico como
respuesta. La columna ``subject#`` identifica al paciente en lugar de
describirlo, por lo que se descarta. El diccionario de datos que acompaña al
dataset está almacenado y fijado junto a los demás archivos, aunque ningún
provider lo lee. La fuente, la licencia y la cita están en el ``Provenance`` de
este provider.
"""

from __future__ import annotations

import numpy as np

from .base import Dataset, DatasetError, Provenance, split_train_test
from .sources import VendoredFile, expected_sha256

FILENAME = "parkinsons_telemonitoring.csv"

SUBJECT_COLUMN = "subject#"
RESPONSES = ("motor_UPDRS", "total_UPDRS")
DEFAULT_TARGET = "motor_UPDRS"

#: Predictores que se conservan para la regresión: todos menos el identificador
#: del paciente y las dos puntuaciones del clínico.
FEATURE_NAMES = (
    "age",
    "sex",
    "test_time",
    "Jitter(%)",
    "Jitter(Abs)",
    "Jitter:RAP",
    "Jitter:PPQ5",
    "Jitter:DDP",
    "Shimmer",
    "Shimmer(dB)",
    "Shimmer:APQ3",
    "Shimmer:APQ5",
    "Shimmer:APQ11",
    "Shimmer:DDA",
    "NHR",
    "HNR",
    "RPDE",
    "DFA",
    "PPE",
)

#: Disposición de columnas del CSV almacenado, usada para comprobar el archivo
#: que leemos.
EXPECTED_HEADER = (
    "subject#",
    "age",
    "sex",
    "test_time",
    "motor_UPDRS",
    "total_UPDRS",
    "Jitter(%)",
    "Jitter(Abs)",
    "Jitter:RAP",
    "Jitter:PPQ5",
    "Jitter:DDP",
    "Shimmer",
    "Shimmer(dB)",
    "Shimmer:APQ3",
    "Shimmer:APQ5",
    "Shimmer:APQ11",
    "Shimmer:DDA",
    "NHR",
    "HNR",
    "RPDE",
    "DFA",
    "PPE",
)


def _read_source() -> list[list[str]]:
    """Filas del CSV almacenado, verificadas contra el manifiesto.

    La comprobación del resumen ocurre dentro de :meth:`VendoredFile.read_csv`;
    un archivo que no sea el almacenado lanza :class:`SourceError`.
    """
    header, rows = VendoredFile(FILENAME).read_csv()
    if tuple(header) != EXPECTED_HEADER:
        raise DatasetError(
            f"parkinsons: columnas inesperadas en {FILENAME}: {list(header)}"
        )
    return rows


def make_dataset(
    *,
    target: str = DEFAULT_TARGET,
    seed: int = 0,
    test_size: int = 0,
) -> Dataset:
    """Construye la instancia de regresión de Parkinsons Telemonitoring.

    ``target`` selecciona la puntuación del clínico que se predice, o bien
    ``motor_UPDRS`` o ``total_UPDRS``. La puntuación que no se selecciona se
    descarta de las variables: es una evaluación clínica y no una medición de
    voz, y usarla como predictor filtraría la respuesta.
    """
    if target not in RESPONSES:
        raise DatasetError(
            f"parkinsons: objetivo desconocido {target!r}; se esperaba uno de "
            f"{list(RESPONSES)}"
        )

    rows = _read_source()
    columns = {name: position for position, name in enumerate(EXPECTED_HEADER)}
    feature_positions = [columns[name] for name in FEATURE_NAMES]
    target_position = columns[target]

    try:
        table = np.array(rows, dtype=float)
    except ValueError as exc:
        raise DatasetError(
            f"parkinsons: valor no numérico en {FILENAME}: {exc}"
        ) from None

    X = table[:, feature_positions]
    y = table[:, target_position]
    X, y, X_test, y_test = split_train_test(X, y, test_size, seed)

    return Dataset(
        X=X,
        y=y,
        name="parkinsons",
        feature_names=FEATURE_NAMES,
        target_name=target,
        provenance=Provenance(
            source="UCI ML Repository",
            url=(
                "https://archive.ics.uci.edu/static/public/189/"
                "parkinsons+telemonitoring.zip"
            ),
            license="CC BY 4.0",
            sha256=expected_sha256(FILENAME),
            citation="UCI Parkinsons Telemonitoring, dataset id 189",
        ),
        notes=(
            "5,875 grabaciones de voz de 42 pacientes con Parkinson; el objetivo "
            "es una puntuación UPDRS del clínico y subject# se descarta por ser "
            "un identificador de paciente."
        ),
        X_test=X_test,
        y_test=y_test,
    )


class ParkinsonsProvider:
    """Fuente de instancias de UCI Parkinsons Telemonitoring."""

    name = "parkinsons"
    description = (
        "Grabaciones de voz de UCI Parkinsons Telemonitoring para predecir una "
        "puntuación UPDRS"
    )

    def load(
        self,
        *,
        seed: int = 0,
        test_size: int = 0,
        target: str = DEFAULT_TARGET,
        **options: object,
    ) -> Dataset:
        if options:
            raise DatasetError(
                f"el provider parkinsons no acepta las opciones: {sorted(options)}"
            )
        return make_dataset(target=target, seed=seed, test_size=test_size)
