import numpy as np
import pytest

from atoms_eval.problem import Design, write_design
from atoms_eval.view import view_path


def test_export_writes_a_png(tmp_path):
    pytest.importorskip("pyvista")
    design = Design(
        id="block",
        shape=(4, 3, 3),
        bc=np.array([[0.0, 0.0, 0.0, 1, 1, 1], [0.0, 1.0, 1.0, 1, 1, 1]]),
        load=np.array([[1.0, 0.5, 0.5, 0.0, -1.0, 0.0]]),
        volume_fraction=0.5,
        density_space="simp",
        source=None,
        rho=np.zeros((4, 3, 3)),
        directory=tmp_path,
    )
    design.rho[:, 1:, :] = 1.0
    write_design(tmp_path, design)
    written = view_path(tmp_path, export=True)
    assert len(written) == 1
    assert written[0].name == "preview_step0.png"
    assert written[0].stat().st_size > 0


def test_folder_export_uses_refined_cuts(tmp_path):
    pytest.importorskip("pyvista")
    design_dir = tmp_path / "designs" / "block"
    design_dir.mkdir(parents=True)
    rho = np.zeros((3, 3, 3))
    rho[0] = 1
    design = Design(
        id="block",
        shape=(3, 3, 3),
        bc=np.array([[0.0, 0.0, 0.0, 1, 1, 1]]),
        load=np.array([[1.0, 0.5, 0.5, 1.0, 0.0, 0.0]]),
        volume_fraction=0.3,
        density_space="simp",
        source=None,
        rho=rho,
        directory=design_dir,
    )
    write_design(design_dir, design)
    np.save(design_dir / "rho_bin_step0.npy", (rho > 0.5).astype(np.uint8))
    np.save(design_dir / "rho_bin_step2.npy", np.ones(rho.shape, dtype=np.uint8))
    (design_dir / "summary.json").write_text('{"id": "block", "status": "ok", "steps": {}}\n')
    written = view_path(tmp_path, steps=[0, 2], export=True)
    names = sorted(path.name for path in written)
    assert names == ["preview_step0.png", "preview_step2.png"]
