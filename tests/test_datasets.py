from __future__ import annotations

import gzip

import numpy as np
import pytest

from config import Config
from data import make_dataset as legacy_make_dataset
from datasets import (
    DATA_DIR,
    MANIFEST_NAME,
    Dataset,
    DatasetError,
    Provenance,
    SourceError,
    SyntheticSpec,
    UnknownDatasetError,
    VendoredFile,
    expected_sha256,
    list_datasets,
    load,
    read_manifest,
    register,
    sha256_bytes,
    sha256_file,
    split_train_test,
    unregister,
)

PROVENANCE = Provenance(
    source="test",
    url="https://example.invalid/data.csv",
    license="CC0-1.0",
)


def build_dataset(name: str = "stub", n: int = 6, p: int = 3, **kwargs) -> Dataset:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, p))
    y = X @ np.arange(1, p + 1) + 0.5
    return Dataset(
        X=X,
        y=y,
        name=name,
        feature_names=tuple(f"x{i}" for i in range(p)),
        target_name="y",
        provenance=PROVENANCE,
        **kwargs,
    )


class StubProvider:
    name = "stub"
    description = "provider stub usado por las pruebas del registro"

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def load(self, *, seed: int = 0, test_size: int = 0, **options: object) -> Dataset:
        self.calls.append({"seed": seed, "test_size": test_size, "options": options})
        return build_dataset(self.name)


@pytest.fixture
def stub_provider():
    provider = StubProvider()
    register(provider)
    try:
        yield provider
    finally:
        unregister(provider.name)


def test_register_list_and_unregister(stub_provider: StubProvider) -> None:
    assert "stub" in list_datasets()
    assert list_datasets() == sorted(list_datasets())
    unregister(stub_provider.name)
    assert "stub" not in list_datasets()


def test_register_rejects_provider_without_name() -> None:
    class Nameless:
        name = ""
        description = "anónimo"

        def load(self, *, seed: int = 0, test_size: int = 0, **options: object):
            return build_dataset()

    with pytest.raises(DatasetError):
        register(Nameless())


def test_load_unknown_dataset_reports_registered_names(stub_provider: StubProvider) -> None:
    with pytest.raises(UnknownDatasetError) as excinfo:
        load("does-not-exist")
    message = str(excinfo.value)
    assert "does-not-exist" in message
    assert "stub" in message


def test_load_delegates_arguments_to_provider(stub_provider: StubProvider) -> None:
    dataset = load("stub", seed=7, test_size=2, extra="value")
    assert stub_provider.calls == [
        {"seed": 7, "test_size": 2, "options": {"extra": "value"}}
    ]
    assert isinstance(dataset, Dataset)
    assert dataset.name == "stub"


def test_load_rejects_provider_returning_non_dataset() -> None:
    class Broken:
        name = "broken"
        description = "devuelve el tipo equivocado"

        def load(self, *, seed: int = 0, test_size: int = 0, **options: object):
            return "not a dataset"

    register(Broken())
    try:
        with pytest.raises(DatasetError):
            load("broken")
    finally:
        unregister("broken")


def test_dataset_accepts_unknown_ground_truth() -> None:
    dataset = build_dataset()
    assert dataset.has_ground_truth is False
    assert dataset.beta_true is None
    assert dataset.support_true is None


def test_dataset_accepts_known_ground_truth() -> None:
    dataset = build_dataset(
        beta_true=np.array([1.0, 0.0, 2.0]), support_true=np.array([0, 2])
    )
    assert dataset.has_ground_truth is True
    assert dataset.support_true.tolist() == [0, 2]


def test_dataset_rejects_row_mismatch() -> None:
    with pytest.raises(DatasetError):
        Dataset(
            X=np.zeros((4, 2)),
            y=np.zeros(3),
            name="bad",
            feature_names=("a", "b"),
            target_name="y",
            provenance=PROVENANCE,
        )


def test_dataset_rejects_nan_features() -> None:
    X = np.zeros((3, 2))
    X[1, 1] = np.nan
    with pytest.raises(DatasetError):
        Dataset(
            X=X,
            y=np.zeros(3),
            name="bad",
            feature_names=("a", "b"),
            target_name="y",
            provenance=PROVENANCE,
        )


def test_dataset_rejects_non_finite_target() -> None:
    y = np.zeros(3)
    y[2] = np.inf
    with pytest.raises(DatasetError):
        Dataset(
            X=np.zeros((3, 2)),
            y=y,
            name="bad",
            feature_names=("a", "b"),
            target_name="y",
            provenance=PROVENANCE,
        )


def test_dataset_rejects_feature_name_mismatch() -> None:
    with pytest.raises(DatasetError):
        Dataset(
            X=np.zeros((3, 2)),
            y=np.zeros(3),
            name="bad",
            feature_names=("a",),
            target_name="y",
            provenance=PROVENANCE,
        )


def test_dataset_rejects_duplicate_feature_names() -> None:
    with pytest.raises(DatasetError):
        Dataset(
            X=np.zeros((3, 2)),
            y=np.zeros(3),
            name="bad",
            feature_names=("a", "a"),
            target_name="y",
            provenance=PROVENANCE,
        )


def test_dataset_rejects_support_out_of_range() -> None:
    with pytest.raises(DatasetError):
        build_dataset(beta_true=np.zeros(3), support_true=np.array([0, 7]))


def test_dataset_rejects_test_split_mismatch() -> None:
    with pytest.raises(DatasetError):
        build_dataset(X_test=np.zeros((2, 3)), y_test=np.zeros(3))


def test_split_train_test_is_deterministic_and_disjoint() -> None:
    X = np.arange(20).reshape(10, 2).astype(float)
    y = np.arange(10).astype(float)

    Xa, ya, Xt, yt = split_train_test(X, y, 3, seed=5)
    Xb, yb, Xt2, yt2 = split_train_test(X, y, 3, seed=5)

    assert np.array_equal(Xa, Xb)
    assert np.array_equal(ya, yb)
    assert np.array_equal(Xt, Xt2)
    assert np.array_equal(yt, yt2)
    assert Xa.shape[0] == 7
    assert Xt.shape[0] == 3
    assert len({tuple(row) for row in np.vstack([Xa, Xt])}) == 10


def test_split_train_test_without_test_size_keeps_everything() -> None:
    X, y, X_test, y_test = split_train_test(np.zeros((4, 2)), np.zeros(4), 0, seed=0)
    assert X.shape == (4, 2)
    assert X_test is None
    assert y_test is None


def test_split_train_test_rejects_out_of_range_size() -> None:
    with pytest.raises(DatasetError):
        split_train_test(np.zeros((4, 2)), np.zeros(4), 4, seed=0)


def test_sha256_of_file_matches_bytes(tmp_path) -> None:
    payload = b"proyecto optimizacion\n"
    path = tmp_path / "a.bin"
    path.write_bytes(payload)
    assert sha256_file(path) == sha256_bytes(payload)


def test_manifest_round_trip(tmp_path) -> None:
    digest = "a" * 64
    manifest = tmp_path / MANIFEST_NAME
    manifest.write_text(f"{digest}  file.csv\n", encoding="utf-8")
    assert read_manifest(manifest) == {"file.csv": digest}
    assert expected_sha256("file.csv", manifest) == digest


def test_manifest_skips_comments_and_blank_lines(tmp_path) -> None:
    digest = "b" * 64
    manifest = tmp_path / MANIFEST_NAME
    manifest.write_text(f"# comment\n\n{digest}  file.csv\n", encoding="utf-8")
    assert read_manifest(manifest) == {"file.csv": digest}


def test_manifest_rejects_malformed_digest(tmp_path) -> None:
    manifest = tmp_path / MANIFEST_NAME
    manifest.write_text("not-a-digest  file.csv\n", encoding="utf-8")
    with pytest.raises(SourceError):
        read_manifest(manifest)


def test_expected_sha256_requires_manifest_entry(tmp_path) -> None:
    manifest = tmp_path / MANIFEST_NAME
    manifest.write_text("", encoding="utf-8")
    with pytest.raises(SourceError):
        expected_sha256("missing.csv", manifest)


def test_vendored_file_verifies_against_manifest(tmp_path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    payload = b"payload"
    (data / "x.csv").write_bytes(payload)
    (data / MANIFEST_NAME).write_text(
        f"{sha256_bytes(payload)}  x.csv\n", encoding="utf-8"
    )

    vendored = VendoredFile("x.csv", directory=data)
    assert vendored.verify() == sha256_bytes(payload)
    assert vendored.read_text() == "payload"
    assert vendored.read_rows(delimiter=",") == [["payload"]]


def test_vendored_file_detects_checksum_mismatch(tmp_path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    (data / "x.csv").write_bytes(b"payload")
    (data / MANIFEST_NAME).write_text(f"{'0' * 64}  x.csv\n", encoding="utf-8")

    with pytest.raises(SourceError):
        VendoredFile("x.csv", directory=data).verify()


def test_vendored_file_requires_manifest_entry(tmp_path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    (data / "x.csv").write_bytes(b"payload")
    (data / MANIFEST_NAME).write_text("", encoding="utf-8")

    with pytest.raises(SourceError):
        VendoredFile("x.csv", directory=data).read_bytes()


def test_vendored_file_reads_missing_file(tmp_path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    with pytest.raises(SourceError):
        VendoredFile("absent.csv", directory=data).digest()


def test_vendored_file_reads_csv_with_quoted_header(tmp_path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    payload = b'"a","b"\n1,2\n3,4\n'
    (data / "x.csv").write_bytes(payload)
    (data / MANIFEST_NAME).write_text(
        f"{sha256_bytes(payload)}  x.csv\n", encoding="utf-8"
    )

    vendored = VendoredFile("x.csv", directory=data)
    header, rows = vendored.read_csv()
    assert header == ["a", "b"]
    assert rows == [["1", "2"], ["3", "4"]]


def test_vendored_file_reads_gzip(tmp_path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    payload = b"1,2,3\n4,5,6\n"
    (data / "x.csv.gz").write_bytes(gzip.compress(payload))
    (data / MANIFEST_NAME).write_text(
        f"{sha256_bytes(gzip.compress(payload))}  x.csv.gz\n", encoding="utf-8"
    )

    vendored = VendoredFile("x.csv.gz", directory=data)
    assert vendored.read_text() == payload.decode()
    assert vendored.read_rows() == [["1", "2", "3"], ["4", "5", "6"]]


def spec_from_config(cfg: Config) -> SyntheticSpec:
    return SyntheticSpec(
        n=cfg.n,
        p=cfg.p,
        k_true=cfg.k_true,
        snr=cfg.snr,
        noise=cfg.noise,
        correlation=cfg.correlation,
        intercept=cfg.intercept,
    )


def test_manifest_has_no_invisible_characters() -> None:
    """Un manifiesto de integridad debe leerse igual en todas partes, así que se
    mantiene en ASCII."""
    text = (DATA_DIR / MANIFEST_NAME).read_text(encoding="utf-8")

    assert text.isascii()
    assert all(character.isprintable() or character == "\n" for character in text)


def test_synthetic_provider_is_registered() -> None:
    assert "synthetic" in list_datasets()


def test_synthetic_provider_matches_legacy_generator() -> None:
    cfg = Config(n=26, p=6, k=2, k_true=2, seed=3, snr=15.0, time_limit=30.0)
    legacy = legacy_make_dataset(cfg)
    provider = load("synthetic", seed=cfg.seed, spec=spec_from_config(cfg))

    assert np.array_equal(legacy.X, provider.X)
    assert np.array_equal(legacy.y, provider.y)
    assert np.array_equal(legacy.beta_true, provider.beta_true)
    assert np.array_equal(legacy.support_true, provider.support_true)
    assert legacy.intercept_true == provider.intercept_true
    assert legacy.noise_scale == provider.noise_scale
    assert provider.X_test is None and provider.y_test is None


def test_synthetic_provider_split_matches_legacy_generator() -> None:
    cfg = Config(
        n=26, p=6, k=2, k_true=2, seed=3, snr=15.0, time_limit=30.0, test_size=5
    )
    legacy = legacy_make_dataset(cfg)
    provider = load(
        "synthetic", seed=cfg.seed, test_size=cfg.test_size, spec=spec_from_config(cfg)
    )

    assert np.array_equal(legacy.X, provider.X)
    assert np.array_equal(legacy.y, provider.y)
    assert np.array_equal(legacy.X_test, provider.X_test)
    assert np.array_equal(legacy.y_test, provider.y_test)


def test_synthetic_provider_keeps_ground_truth() -> None:
    provider = load("synthetic", seed=1, spec=SyntheticSpec(n=20, p=5, k_true=2))
    assert provider.has_ground_truth is True
    assert provider.beta_true is not None and provider.beta_true.shape == (5,)
    assert provider.support_true is not None and provider.support_true.shape == (2,)
    assert provider.name == "synthetic"
    assert provider.target_name == "y"
    assert len(provider.feature_names) == 5


def test_synthetic_provider_rejects_unknown_options() -> None:
    with pytest.raises(DatasetError):
        load("synthetic", interactions=True)


def test_synthetic_supports_more_coefficients_than_the_fixed_ladder() -> None:
    """Con ``k_true`` mayor que la escalera fija, los coeficientes se siguen generando."""
    dataset = load(
        "synthetic", seed=0, spec=SyntheticSpec(n=60, p=12, k_true=12, snr=10.0)
    )

    assert dataset.beta_true is not None
    assert int(np.count_nonzero(dataset.beta_true)) == 12
    magnitudes = np.sort(np.abs(dataset.beta_true[dataset.beta_true != 0.0]))[::-1]
    assert np.all(magnitudes > 0.0)
    assert np.all(np.diff(magnitudes) < 0.0)
    assert magnitudes[0] == 3.0
    assert magnitudes[-1] < 0.5


def test_synthetic_keeps_the_first_magnitudes_unchanged() -> None:
    """La escalera fija no cambia, para que las instancias existentes no se muevan."""
    dataset = load(
        "synthetic", seed=0, spec=SyntheticSpec(n=60, p=12, k_true=3, snr=10.0)
    )

    assert dataset.beta_true is not None
    magnitudes = np.sort(np.abs(dataset.beta_true[dataset.beta_true != 0.0]))
    assert list(magnitudes) == [1.5, 2.0, 3.0]


@pytest.mark.parametrize(
    "overrides",
    [
        {"n": 2},
        {"p": 1},
        {"k_true": 0},
        {"k_true": 99},
        {"snr": 0.0},
        {"correlation": 1.0},
        {"correlation": -0.1},
        {"noise": "cauchy"},
    ],
)
def test_synthetic_spec_rejects_invalid_parameters(overrides) -> None:
    values = {"n": 20, "p": 5, "k_true": 2}
    values.update(overrides)
    with pytest.raises(ValueError):
        SyntheticSpec(**values)


def test_split_train_test_continues_a_shared_generator() -> None:
    X = np.arange(20).reshape(10, 2).astype(float)
    y = np.arange(10).astype(float)

    shared = np.random.default_rng(42)
    shared.random(3)
    expected_order = shared.permutation(10)

    shared = np.random.default_rng(42)
    shared.random(3)
    X_train, y_train, X_test, y_test = split_train_test(
        X, y, 3, seed=0, rng=shared
    )

    assert np.array_equal(X_test, X[expected_order[:3]])
    assert np.array_equal(X_train, X[expected_order[3:]])
    assert y_test is not None and y_train is not None
