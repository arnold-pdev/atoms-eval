import numpy as np
import pytest

from atoms_eval.problem import Design
from atoms_eval.solver import atoms_available, evaluate_design


pytestmark = pytest.mark.skipif(not atoms_available(), reason="nito submodule is not present")


def test_step_zero_and_one_on_a_small_block(tmp_path):
    shape = (4, 4, 4)
    rho = np.full(shape, 0.6)
    design = Design(
        id="block",
        shape=shape,
        bc=np.array(
            [
                [0.0, 0.0, 0.0, 1, 1, 1],
                [0.0, 1.0, 0.0, 1, 1, 1],
                [0.0, 0.0, 1.0, 1, 1, 1],
                [0.0, 1.0, 1.0, 1, 1, 1],
            ],
            dtype=float,
        ),
        load=np.array([[1.0, 0.5, 0.5, 0.0, -1.0, 0.0]]),
        volume_fraction=0.4,
        density_space="simp",
        source=None,
        rho=rho,
        directory=tmp_path,
    )
    try:
        result = evaluate_design(design, steps=[0, 1])
    except ImportError as exc:
        pytest.skip(f"ATOMS import failed: {exc}")
    assert set(result.steps) == {0, 1}
    assert result.steps[0].compliance > 0.0
    assert result.steps[1].rho.shape == shape
    assert result.steps[1].improvement_pct is not None
    assert np.all((result.steps[1].rho > 0.0) & (result.steps[1].rho < 1.0))
