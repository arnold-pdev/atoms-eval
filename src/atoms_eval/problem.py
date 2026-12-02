"""One design on disk: a density field plus supports, loads, and a volume target."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

DENSITY_SPACES = ("raw", "simp")


@dataclass(frozen=True)
class Design:
    id: str
    shape: tuple[int, ...]
    bc: np.ndarray
    load: np.ndarray
    volume_fraction: float
    density_space: str
    source: str | None
    rho: np.ndarray
    directory: Path

    @property
    def dim(self) -> int:
        return len(self.shape)


def _as_rows(value: Any, *, dim: int, name: str) -> np.ndarray:
    rows = np.asarray(value, dtype=float)
    if rows.size == 0:
        return np.zeros((0, 2 * dim), dtype=float)
    if rows.ndim == 1:
        rows = rows.reshape(1, -1)
    if rows.ndim != 2 or rows.shape[1] != 2 * dim:
        raise ValueError(
            f"{name} must have shape (n, {2 * dim}) for a {dim}D design, got {rows.shape}"
        )
    if not np.all(np.isfinite(rows)):
        raise ValueError(f"{name} must be finite")
    return rows


def load_design(directory: Path) -> Design:
    """Read ``problem.json`` and ``rho.npy`` from a design directory."""
    directory = Path(directory)
    problem_path = directory / "problem.json"
    rho_path = directory / "rho.npy"
    if not problem_path.is_file():
        raise FileNotFoundError(f"missing {problem_path}")
    if not rho_path.is_file():
        raise FileNotFoundError(f"missing {rho_path}")

    data = json.loads(problem_path.read_text())
    design_id = str(data.get("id") or directory.name)
    if not design_id or "/" in design_id or "\\" in design_id:
        raise ValueError(f"invalid id {design_id!r}")

    shape_list = data.get("shape")
    if not isinstance(shape_list, (list, tuple)) or len(shape_list) not in (2, 3):
        raise ValueError("shape must be a list of 2 or 3 positive integers")
    shape = tuple(int(v) for v in shape_list)
    if any(v < 1 for v in shape):
        raise ValueError(f"shape must be positive, got {shape}")

    density_space = data.get("density_space")
    if density_space not in DENSITY_SPACES:
        raise ValueError("density_space must be 'raw' or 'simp'")

    volume_fraction = float(data["volume_fraction"])
    if not np.isfinite(volume_fraction) or not 0.0 < volume_fraction <= 1.0:
        raise ValueError("volume_fraction must be in (0, 1]")

    source = data.get("source")
    if source is not None:
        source = str(source).strip() or None

    rho = np.load(rho_path)
    if rho.shape != shape:
        if rho.shape == (int(np.prod(shape)),):
            rho = rho.reshape(shape)
        else:
            raise ValueError(f"rho shape {rho.shape} != problem shape {shape}")
    rho = np.asarray(rho, dtype=float)
    if not np.all(np.isfinite(rho)):
        raise ValueError("rho must be finite")

    dim = len(shape)
    return Design(
        id=design_id,
        shape=shape,
        bc=_as_rows(data.get("bc", []), dim=dim, name="bc"),
        load=_as_rows(data.get("load", []), dim=dim, name="load"),
        volume_fraction=volume_fraction,
        density_space=density_space,
        source=source,
        rho=rho,
        directory=directory.resolve(),
    )


def problem_payload(design: Design) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": design.id,
        "shape": list(design.shape),
        "bc": np.asarray(design.bc, dtype=float).tolist(),
        "load": np.asarray(design.load, dtype=float).tolist(),
        "volume_fraction": float(design.volume_fraction),
        "density_space": design.density_space,
    }
    if design.source:
        payload["source"] = design.source
    return payload


def write_design(directory: Path, design: Design) -> None:
    """Write a design directory. ``rho`` is stored in ``design.shape`` order."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    payload = problem_payload(design)
    (directory / "problem.json").write_text(json.dumps(payload, indent=2) + "\n")
    rho = np.asarray(design.rho, dtype=np.float64).reshape(design.shape)
    np.save(directory / "rho.npy", rho)


def discover_designs(batch: Path, design_id: str | None = None) -> list[Path]:
    """Immediate child directories that contain ``problem.json``."""
    batch = Path(batch)
    if not batch.is_dir():
        raise FileNotFoundError(f"batch folder not found: {batch}")
    children = sorted(p for p in batch.iterdir() if p.is_dir() and (p / "problem.json").is_file())
    if design_id is not None:
        matches = []
        for path in children:
            try:
                data = json.loads((path / "problem.json").read_text())
            except json.JSONDecodeError:
                continue
            if str(data.get("id") or path.name) == design_id or path.name == design_id:
                matches.append(path)
        if not matches:
            raise FileNotFoundError(f"no design {design_id!r} under {batch}")
        return matches
    if not children:
        raise FileNotFoundError(f"no design directories under {batch}")
    return children
