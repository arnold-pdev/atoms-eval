"""PyVista view of one part: solid voxels, supports, and loads."""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np

from atoms_eval.problem import Design, load_design
from atoms_eval.remap import RAW_CUTOFF, SIMP_CUTOFF

_BIN_STEP = re.compile(r"rho_bin_step(\d+)\.npy$")


def _pyvista(off_screen: bool):
    if off_screen:
        os.environ["PYVISTA_OFF_SCREEN"] = "true"
    import pyvista as pv

    if off_screen:
        pv.OFF_SCREEN = True
    return pv


def occupancy_from_rho(rho: np.ndarray, density_space: str) -> np.ndarray:
    cutoff = RAW_CUTOFF if density_space == "raw" else SIMP_CUTOFF
    return (np.asarray(rho) > cutoff).astype(np.uint8)


def _as_volume(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask)
    if mask.ndim == 2:
        mask = mask[:, :, None]
    if mask.ndim != 3:
        raise ValueError(f"occupancy must be 2D or 3D, got {mask.shape}")
    return (mask > 0).astype(np.uint8)


def _marker_positions(design: Design) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit-voxel coordinates. Problem positions are divided by max(shape)."""
    scale = float(max(design.shape))
    dim = design.dim
    supports = np.zeros((0, 3), dtype=float)
    loads = np.zeros((0, 3), dtype=float)
    directions = np.zeros((0, 3), dtype=float)
    if design.bc.size:
        xyz = np.zeros((design.bc.shape[0], 3), dtype=float)
        xyz[:, :dim] = design.bc[:, :dim] * scale
        supports = xyz
    if design.load.size:
        xyz = np.zeros((design.load.shape[0], 3), dtype=float)
        force = np.zeros((design.load.shape[0], 3), dtype=float)
        xyz[:, :dim] = design.load[:, :dim] * scale
        force[:, :dim] = design.load[:, dim : 2 * dim]
        length = 0.3 * scale
        norms = np.linalg.norm(force, axis=1, keepdims=True)
        keep = norms.ravel() > 0
        loads = xyz[keep]
        directions = force[keep] / norms[keep] * length
    return supports, loads, directions


def _add_part(plotter, occupancy: np.ndarray, design: Design, title: str) -> None:
    import pyvista as pv

    volume = _as_volume(occupancy)
    grid = pv.ImageData(dimensions=tuple(int(n) + 1 for n in volume.shape))
    grid.cell_data["solid"] = volume.astype(np.float64).ravel(order="F")
    plotter.add_mesh(grid.outline(), color="black")
    body = grid.threshold(0.5, scalars="solid")
    if body.n_cells:
        plotter.add_mesh(body, color="#d9d9d9", label="solid")
    supports, loads, directions = _marker_positions(design)
    if len(supports):
        plotter.add_points(
            supports,
            color="#c0392b",
            point_size=14,
            render_points_as_spheres=True,
            label="support",
        )
    if len(loads):
        plotter.add_arrows(loads, directions, mag=1.0, color="#2471a3", label="load")
    plotter.add_text(title, font_size=10)
    plotter.add_legend(bcolor="white")
    plotter.set_background("white")
    plotter.view_isometric()
    plotter.reset_camera()


def _render(panels: list[tuple[str, np.ndarray]], design: Design, *, export_dir: Path | None) -> None:
    off_screen = export_dir is not None
    pv = _pyvista(off_screen)
    if off_screen:
        assert export_dir is not None
        for title, occupancy in panels:
            plotter = pv.Plotter(off_screen=True, window_size=(900, 700))
            _add_part(plotter, occupancy, design, title)
            step = title.rsplit("step ", 1)[-1]
            plotter.screenshot(export_dir / f"preview_step{step}.png")
            plotter.close()
        return
    plotter = pv.Plotter(shape=(1, len(panels)), window_size=(900 * len(panels), 700))
    for index, (title, occupancy) in enumerate(panels):
        plotter.subplot(0, index)
        _add_part(plotter, occupancy, design, title)
    if len(panels) > 1:
        plotter.link_views()
    plotter.show()


def _bin_steps(directory: Path) -> list[int]:
    found = []
    for path in directory.glob("rho_bin_step*.npy"):
        match = _BIN_STEP.search(path.name)
        if match:
            found.append(int(match.group(1)))
    return sorted(found)


def _result_panels(directory: Path, steps: list[int] | None) -> list[tuple[str, np.ndarray]]:
    available = _bin_steps(directory)
    if not available:
        raise FileNotFoundError(f"no rho_bin_step*.npy in {directory}")
    chosen = available if steps is None else steps
    missing = [step for step in chosen if step not in available]
    if missing:
        raise FileNotFoundError(f"missing steps {missing} in {directory} (have {available})")
    panels = []
    for step in chosen:
        mask = np.load(directory / f"rho_bin_step{step}.npy")
        panels.append((f"step {step}", mask))
    return panels


def result_design_dirs(folder: Path) -> list[Path]:
    folder = Path(folder)
    designs = folder / "designs"
    root = designs if designs.is_dir() else folder
    return sorted(path for path in root.iterdir() if path.is_dir() and (path / "summary.json").is_file())


def view_path(path: Path, *, steps: list[int] | None = None, export: bool = False) -> list[Path]:
    """Open a window, or with ``export`` write ``preview_step{k}.png`` next to each part.

    A results root (or its ``designs`` folder) is only accepted with ``export``.
    """
    path = Path(path)
    if (path / "designs").is_dir() or (
        path.is_dir() and any(path.glob("*/summary.json")) and not (path / "problem.json").is_file()
    ):
        if not export:
            raise ValueError("pass a single design directory, or add --export to render the whole folder")
        written: list[Path] = []
        directories = result_design_dirs(path)
        if not directories:
            raise ValueError(f"no design summaries under {path}")
        for directory in directories:
            available = _bin_steps(directory)
            chosen = available if steps is None else [step for step in steps if step in available]
            if not chosen:
                continue
            design = load_design(directory)
            panels = _result_panels(directory, chosen)
            _render(panels, design, export_dir=directory)
            written.extend(directory / f"preview_step{title.rsplit('step ', 1)[-1]}.png" for title, _ in panels)
        if not written:
            raise ValueError(f"no refined densities to draw under {path}")
        return written

    if not (path / "problem.json").is_file():
        raise ValueError(f"not a design directory: {path}")

    design = load_design(path)
    if (path / "summary.json").is_file() and _bin_steps(path):
        panels = _result_panels(path, steps if steps is not None else [_bin_steps(path)[-1]])
    else:
        if steps and any(step != 0 for step in steps):
            raise ValueError("this design has no refined steps; run it first or omit --steps")
        mask = occupancy_from_rho(design.rho, design.density_space)
        panels = [("step 0", mask)]
    export_dir = path if export else None
    _render(panels, design, export_dir=export_dir)
    if export_dir is None:
        return []
    return [export_dir / f"preview_step{title.rsplit('step ', 1)[-1]}.png" for title, _ in panels]
