"""Thin adapter over upstream ATOMS. ATOMS is not vendored in this repo."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from atoms_eval.problem import Design
from atoms_eval.remap import SIMP_CUTOFF, VOID, RemapRecord, prepare_density

DEFAULT_MOVE = 0.2
DEFAULT_PENALTY = 3.0
GRAY_LO = 0.05
GRAY_HI = 0.95


def nito_root() -> Path:
    """Checkout that contains the ``ATOMS`` package.

    ``ATOMS_NITO_ROOT`` wins. Otherwise the first parent of this file that
    contains ``nito/ATOMS`` (the submodule at the repo root).
    """
    env = os.environ.get("ATOMS_NITO_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "nito" / "ATOMS").is_dir():
            return parent / "nito"
    return here.parents[2] / "nito"


def atoms_available() -> bool:
    return (nito_root() / "ATOMS" / "solver.py").is_file()


def ensure_nito_on_path() -> Path:
    root = nito_root()
    if not (root / "ATOMS").is_dir():
        raise FileNotFoundError(
            f"ATOMS not found at {root}. Initialize the submodule "
            "(git submodule update --init --depth 1 nito) or set ATOMS_NITO_ROOT."
        )
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return root


@dataclass
class StepResult:
    step: int
    compliance: float
    vf_binary: float
    vf_target: float
    gray_fraction: float
    improvement_pct: float | None
    rho: np.ndarray


@dataclass
class Evaluation:
    remap: RemapRecord | None
    move: float
    penalty: float
    steps: dict[int, StepResult]


def _import_atoms():
    ensure_nito_on_path()
    from ATOMS.MaterialModels import SingleMaterial
    from ATOMS.geometry import generate_structured_mesh
    from ATOMS.solver import Solver
    from ATOMS.utils import filter_2D_structured, filter_3D_structured

    return SingleMaterial, generate_structured_mesh, Solver, filter_2D_structured, filter_3D_structured


def build_solver(shape: np.ndarray, *, penalty: float, volume_fraction: float, move: float):
    """Structured-grid ATOMS solver. Domain lengths are ``shape / max(shape)``."""
    SingleMaterial, generate_structured_mesh, Solver, filter_2d, filter_3d = _import_atoms()
    shape = np.asarray(shape, dtype=int)
    dim = int(shape.size)
    if dim not in (2, 3):
        raise ValueError(f"expected 2D or 3D shape, got {shape}")
    scale = float(shape.max())
    elements, nodes = generate_structured_mesh(dim=shape / scale, nel=shape)
    filter_radius = 1.5 / scale
    if dim == 2:
        kernel = filter_2d(
            elements=elements,
            nodes=nodes,
            nelx=int(shape[0]),
            nely=int(shape[1]),
            r_min=filter_radius,
        )
    else:
        kernel = filter_3d(
            elements=elements,
            nodes=nodes,
            nelx=int(shape[0]),
            nely=int(shape[1]),
            nelz=int(shape[2]),
            r_min=filter_radius,
        )
    material = SingleMaterial(
        E=1.0,
        nu=0.33,
        penalty=float(penalty),
        volume_fraction=float(volume_fraction),
        void=VOID,
    )
    solver = Solver(
        mesh=(nodes, elements),
        material_model=material,
        filter_kernel=kernel,
        structured=True,
        solver="cholesky",
    )
    solver.move = float(move)
    return solver


def apply_bcs(solver, shape: np.ndarray, bc: np.ndarray, load: np.ndarray) -> None:
    """Snap supports and loads to the nearest mesh nodes.

    Positions are already in the mesh frame: divided by ``max(shape)``.
    """
    dim = int(np.asarray(shape).size)
    solver.reset_BC()
    solver.reset_F()
    bc = np.atleast_2d(np.asarray(bc, dtype=float))
    load = np.atleast_2d(np.asarray(load, dtype=float))
    if bc.size:
        solver.add_BCs(bc[:, :dim], bc[:, dim : 2 * dim])
    if load.size:
        solver.add_Forces(load[:, :dim], load[:, dim : 2 * dim])


def binary_compliance(solver, rho: np.ndarray) -> float:
    """Compliance of the 0.5-cut, not the filtered continuous objective."""
    cut = np.asarray(rho, dtype=float).reshape(-1, 1) > SIMP_CUTOFF
    compliance = float(solver.FEA(rho=cut)[1])
    if not np.isfinite(compliance):
        raise RuntimeError("compliance was not finite")
    return compliance


def gray_fraction(rho: np.ndarray) -> float:
    values = np.asarray(rho, dtype=float).ravel()
    return float(np.mean((values > GRAY_LO) & (values < GRAY_HI)))


def improvement_pct(compliance_0: float, compliance_k: float) -> float | None:
    if compliance_0 == 0.0:
        return None
    return 100.0 * (compliance_0 - compliance_k) / compliance_0


def _optimize(solver, rho: np.ndarray, n_step: int) -> list[np.ndarray]:
    """Return the density after each of ``n_step`` SIMP updates, in order."""
    column = np.asarray(rho, dtype=float).reshape(-1, 1).copy()
    _rho, _chk, hist = solver.fs_optimize(
        rho=column,
        n_step=int(n_step),
        chk_steps=int(n_step),
        save_rho_history=True,
    )
    history = hist.get("rho_history") or []
    if len(history) != int(n_step):
        raise RuntimeError(f"expected {n_step} density updates, got {len(history)}")
    expected = column.size
    out: list[np.ndarray] = []
    for item in history:
        flat = np.asarray(item, dtype=float).reshape(-1)
        if flat.size != expected:
            raise RuntimeError(f"density length {flat.size} != {expected}")
        out.append(flat.copy())
    return out


def evaluate_design(
    design: Design,
    steps: list[int],
    *,
    move: float = DEFAULT_MOVE,
    penalty: float = DEFAULT_PENALTY,
) -> Evaluation:
    """Compliance at step 0 and after each requested SIMP step.

    Step 0 is the SIMP field before any update. Later steps come from one
    ATOMS run of length ``max(steps)``; intermediate steps are kept when asked for.
    """
    if not steps:
        raise ValueError("no steps")
    if design.bc.size == 0:
        raise ValueError("design has no supports")
    if design.load.size == 0:
        raise ValueError("design has no loads")

    rho0, remap = prepare_density(design.rho, design.density_space)
    rho0 = np.asarray(rho0, dtype=float).reshape(-1)
    solver = build_solver(
        np.asarray(design.shape, dtype=int),
        penalty=penalty,
        volume_fraction=design.volume_fraction,
        move=move,
    )
    apply_bcs(solver, np.asarray(design.shape, dtype=int), design.bc, design.load)

    wanted = sorted(set(int(s) for s in steps))
    fields: dict[int, np.ndarray] = {0: rho0}
    last = wanted[-1]
    if last > 0:
        history = _optimize(solver, rho0, last)
        for step in wanted:
            if step == 0:
                continue
            fields[step] = history[step - 1]

    c0 = binary_compliance(solver, fields[0])
    results: dict[int, StepResult] = {}
    for step in wanted:
        rho = fields[step]
        compliance = c0 if step == 0 else binary_compliance(solver, rho)
        results[step] = StepResult(
            step=step,
            compliance=compliance,
            vf_binary=float(np.mean(rho > SIMP_CUTOFF)),
            vf_target=float(design.volume_fraction),
            gray_fraction=gray_fraction(rho),
            improvement_pct=None if step == 0 else improvement_pct(c0, compliance),
            rho=rho.reshape(design.shape),
        )
    return Evaluation(remap=remap, move=float(move), penalty=float(penalty), steps=results)
