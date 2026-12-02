"""Matplotlib figures from a results folder."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from atoms_eval.stats import DesignRecord, collect_records

PLOT_NAMES = (
    "improvement_hist.png",
    "compliance_scatter.png",
    "volume_fraction.png",
)


def choose_step(records: list[DesignRecord], step: int | None) -> int:
    present = sorted({item for record in records for item in record.steps})
    if not present:
        raise ValueError("no step results in this folder")
    if step is None:
        step = present[-1]
    if step not in present:
        raise ValueError(f"step {step} is not in this folder (have {present})")
    if step == 0:
        raise ValueError("step 0 has no compliance improvement; choose a refinement step")
    return step


def series_mode(records: list[DesignRecord]) -> str:
    if any(record.folder_label for record in records):
        return "folder"
    if any(record.source for record in records):
        return "source"
    return "all"


def series_name(record: DesignRecord, mode: str) -> str:
    if mode == "folder":
        return record.folder_label or "all"
    if mode == "source":
        return record.source or "all"
    return "all"


def usable_records(records: list[DesignRecord], step: int) -> list[DesignRecord]:
    kept = []
    for record in records:
        if record.status != "ok":
            continue
        if 0 not in record.steps or step not in record.steps:
            continue
        if record.steps[step].improvement_pct is None:
            continue
        kept.append(record)
    return kept


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _title(step: int, n_drawn: int, n_fail: int) -> str:
    return f"step {step} · {n_drawn} designs · {n_fail} failed"


def plot_improvement(groups: dict[str, list[DesignRecord]], step: int, n_fail: int, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    values = [
        record.steps[step].improvement_pct
        for rows in groups.values()
        for record in rows
        if record.steps[step].improvement_pct is not None
    ]
    lo = min(0.0, min(values))
    hi = max(values)
    if hi == lo:
        hi = lo + 1.0
    bins = np.linspace(lo, hi + 0.02 * (hi - lo), 25)
    for name, rows in groups.items():
        sample = [record.steps[step].improvement_pct for record in rows]
        _counts, _edges, patches = ax.hist(sample, bins=bins, alpha=0.55, label=name)
        color = patches[0].get_facecolor() if patches else None
        ax.axvline(float(np.median(sample)), color=color, linestyle="--", linewidth=1)
    if len(groups) > 1:
        ax.legend(frameon=False)
    ax.set_xlabel("Compliance improvement  (C0 − Ck) / C0   (%)")
    ax.set_ylabel("designs")
    n_drawn = sum(len(rows) for rows in groups.values())
    ax.set_title(_title(step, n_drawn, n_fail))
    fig.tight_layout()
    _save(fig, path)


def plot_scatter(groups: dict[str, list[DesignRecord]], step: int, n_fail: int, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    xs: list[float] = []
    ys: list[float] = []
    for name, rows in groups.items():
        x = [record.steps[0].compliance for record in rows]
        y = [record.steps[step].compliance for record in rows]
        xs.extend(x)
        ys.extend(y)
        ax.scatter(x, y, alpha=0.8, label=name)
    lo = min(xs + ys)
    hi = max(xs + ys)
    ax.plot([lo, hi], [lo, hi], color="0.6", linewidth=1, label="unchanged")
    ax.legend(frameon=False)
    ax.set_xlabel("compliance at step 0")
    ax.set_ylabel(f"compliance at step {step}")
    n_drawn = sum(len(rows) for rows in groups.values())
    ax.set_title(_title(step, n_drawn, n_fail))
    fig.tight_layout()
    _save(fig, path)


def plot_volume(groups: dict[str, list[DesignRecord]], step: int, n_fail: int, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    targets: list[float] = []
    for name, rows in groups.items():
        x = [record.steps[0].vf_binary for record in rows]
        y = [record.steps[step].vf_binary for record in rows]
        targets.extend(record.steps[step].vf_target for record in rows)
        ax.scatter(x, y, alpha=0.8, label=name)
    if targets:
        unique = sorted(set(np.round(targets, decimals=8)))
        ax.scatter(unique, unique, marker="x", color="0.3", label="target")
    lo = 0.0
    hi = 1.0
    ax.plot([lo, hi], [lo, hi], color="0.75", linewidth=1)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("volume fraction at step 0")
    ax.set_ylabel(f"volume fraction at step {step}")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(frameon=False)
    n_drawn = sum(len(rows) for rows in groups.values())
    ax.set_title(_title(step, n_drawn, n_fail))
    fig.tight_layout()
    _save(fig, path)


def plot_folders(folders: list[Path], *, step: int | None = None, out: Path | None = None) -> Path:
    """Write the three figures. One folder writes into ``<folder>/plots``."""
    if not folders:
        raise ValueError("no folders to plot")
    if len(folders) > 1 and out is None:
        raise ValueError("pass --out when plotting more than one folder")
    records = collect_records(folders)
    if not records:
        raise ValueError("no design summaries under the given folder")
    chosen = choose_step(records, step)
    drawn = usable_records(records, chosen)
    if not drawn:
        raise ValueError(f"no successful designs with step {chosen}")
    mode = series_mode(records)
    groups: dict[str, list[DesignRecord]] = defaultdict(list)
    for record in drawn:
        groups[series_name(record, mode)].append(record)
    ordered = dict(sorted(groups.items()))
    n_fail = sum(1 for record in records if record.status != "ok")
    dest = Path(out) if out is not None else Path(folders[0]) / "plots"
    plot_improvement(ordered, chosen, n_fail, dest / PLOT_NAMES[0])
    plot_scatter(ordered, chosen, n_fail, dest / PLOT_NAMES[1])
    plot_volume(ordered, chosen, n_fail, dest / PLOT_NAMES[2])
    return dest
