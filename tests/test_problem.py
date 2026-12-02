import numpy as np
import pytest

from atoms_eval.problem import discover_designs, load_design, write_design
from atoms_eval.problem import Design


def _design(shape=(4, 3, 2)) -> Design:
    rho = np.linspace(-0.5, 1.2, int(np.prod(shape))).reshape(shape)
    return Design(
        id="beam",
        shape=shape,
        bc=np.array([[0.0, 0.0, 0.0, 1, 1, 1]], dtype=float),
        load=np.array([[1.0, 0.5, 0.5, 0, -1, 0]], dtype=float),
        volume_fraction=0.3,
        density_space="raw",
        source="model-a",
        rho=rho,
        directory=None,  # type: ignore[arg-type]
    )


def test_round_trip(tmp_path):
    design = _design()
    saved = Design(
        id=design.id,
        shape=design.shape,
        bc=design.bc,
        load=design.load,
        volume_fraction=design.volume_fraction,
        density_space=design.density_space,
        source=design.source,
        rho=design.rho,
        directory=tmp_path,
    )
    write_design(tmp_path, saved)
    loaded = load_design(tmp_path)
    assert loaded.id == "beam"
    assert loaded.shape == (4, 3, 2)
    assert loaded.source == "model-a"
    assert loaded.bc.shape == (1, 6)
    np.testing.assert_allclose(loaded.rho, design.rho)


def test_flat_rho_is_reshaped(tmp_path):
    design = _design(shape=(2, 2))
    design = Design(
        id="plate",
        shape=(2, 2),
        bc=np.array([[0.0, 0.0, 1, 1]], dtype=float),
        load=np.array([[1.0, 0.5, 0, -1]], dtype=float),
        volume_fraction=0.5,
        density_space="simp",
        source=None,
        rho=np.array([0.1, 0.2, 0.8, 0.9]),
        directory=tmp_path,
    )
    write_design(tmp_path, design)
    flat = np.load(tmp_path / "rho.npy").reshape(-1)
    np.save(tmp_path / "rho.npy", flat)
    loaded = load_design(tmp_path)
    assert loaded.rho.shape == (2, 2)
    assert loaded.source is None


def test_discover_by_id(tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    for folder, name in ((a, "one"), (b, "two")):
        write_design(
            folder,
            Design(
                id=name,
                shape=(2, 2),
                bc=np.zeros((1, 4)),
                load=np.zeros((1, 4)),
                volume_fraction=0.5,
                density_space="simp",
                source=None,
                rho=np.full((2, 2), 0.6),
                directory=folder,
            ),
        )
    found = discover_designs(tmp_path, "two")
    assert [path.name for path in found] == ["b"]


def test_bad_volume_fraction(tmp_path):
    write_design(
        tmp_path,
        Design(
            id="x",
            shape=(2, 2),
            bc=np.zeros((1, 4)),
            load=np.zeros((1, 4)),
            volume_fraction=0.5,
            density_space="simp",
            source=None,
            rho=np.full((2, 2), 0.6),
            directory=tmp_path,
        ),
    )
    text = (tmp_path / "problem.json").read_text().replace("0.5", "0.0", 1)
    (tmp_path / "problem.json").write_text(text)
    with pytest.raises(ValueError, match="volume_fraction"):
        load_design(tmp_path)
