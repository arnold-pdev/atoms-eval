import numpy as np
import pytest

from atoms_eval.remap import SIMP_CUTOFF, prepare_density, raw_to_simp


def test_zero_crosses_at_half_and_volume_fraction_is_preserved():
    raw = np.array([-1.5, -0.2, 0.0, 0.4, 2.0])
    rho, record = raw_to_simp(raw)
    assert rho[2] == pytest.approx(0.5)
    assert record.scale == pytest.approx(2.0)
    assert record.vf_raw_at_cutoff == pytest.approx(record.vf_simp_at_cutoff)
    assert np.mean(raw > 0) == pytest.approx(np.mean(rho > SIMP_CUTOFF))


def test_endpoints_stay_on_the_same_side_of_the_cut():
    rho, _record = raw_to_simp(np.array([-2.0, 0.0, 3.0]))
    assert rho[0] < SIMP_CUTOFF
    assert rho[2] > SIMP_CUTOFF
    assert rho.min() > 0.0
    assert rho.max() < 1.0


def test_all_zeros_are_rejected():
    with pytest.raises(ValueError, match="all zeros"):
        raw_to_simp(np.zeros(4))


def test_simp_input_is_clipped_without_a_remap():
    rho, record = prepare_density(np.array([0.0, 0.2, 1.0]), "simp")
    assert record is None
    assert rho[0] > 0.0
    assert rho[-1] < 1.0


def test_simp_input_outside_unit_interval_is_rejected():
    with pytest.raises(ValueError, match="outside"):
        prepare_density(np.array([-0.2, 0.4]), "simp")
