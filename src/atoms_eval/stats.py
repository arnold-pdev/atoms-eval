"""Read and aggregate per-design summaries."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CSV_COLUMNS = (
    "id",
    "source",
    "step",
    "status",
    "compliance",
    "improvement_pct",
    "vf_binary",
    "vf_target",
    "gray_fraction",
    "error",
)


def format_float(value: float | None) -> str:
    if value is None:
        return ""
    return format(float(value), ".8g")


@dataclass(frozen=True)
class StepRecord:
    step: int
    compliance: float
    improvement_pct: float | None
    vf_binary: float
    vf_target: float
    gray_fraction: float


@dataclass(frozen=True)
class DesignRecord:
    id: str
    source: str | None
    status: str
    error: str | None
    steps: dict[int, StepRecord]
    folder_label: str | None = None
    directory: Path | None = None


def _optional_float(value: object) -> float | None:
    if value is None or value == "":
        return None
    number = float(value)
    if not np.isfinite(number):
        return None
    return number


def load_summary(path: Path, *, folder_label: str | None = None) -> DesignRecord:
    path = Path(path)
    data = json.loads(path.read_text())
    steps: dict[int, StepRecord] = {}
    for key, payload in (data.get("steps") or {}).items():
        step = int(key)
        steps[step] = StepRecord(
            step=step,
            compliance=float(payload["compliance"]),
            improvement_pct=_optional_float(payload.get("improvement_pct")),
            vf_binary=float(payload["vf_binary"]),
            vf_target=float(payload["vf_target"]),
            gray_fraction=float(payload["gray_fraction"]),
        )
    source = data.get("source")
    if source is not None:
        source = str(source).strip() or None
    error = data.get("error")
    return DesignRecord(
        id=str(data.get("id") or path.parent.name),
        source=source,
        status=str(data.get("status") or "fail"),
        error=None if error in (None, "") else str(error),
        steps=steps,
        folder_label=folder_label,
        directory=path.parent,
    )


def iter_summaries(folder: Path, *, folder_label: str | None = None) -> list[DesignRecord]:
    """Summaries directly under ``folder/designs/*`` or, failing that, ``folder/*``."""
    folder = Path(folder)
    designs = folder / "designs"
    root = designs if designs.is_dir() else folder
    records = []
    for path in sorted(root.iterdir()):
        summary = path / "summary.json" if path.is_dir() else None
        if summary is not None and summary.is_file():
            records.append(load_summary(summary, folder_label=folder_label))
    return records


def collect_records(folders: list[Path]) -> list[DesignRecord]:
    several = len(folders) > 1
    records: list[DesignRecord] = []
    for folder in folders:
        label = folder.name if several else None
        records.extend(iter_summaries(folder, folder_label=label))
    return records


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    return float(np.median(np.asarray(values, dtype=float)))


def _iqr(values: list[float]) -> float | None:
    if not values:
        return None
    q75, q25 = np.percentile(np.asarray(values, dtype=float), [75, 25])
    return float(q75 - q25)


def batch_summary(records: list[DesignRecord]) -> dict[str, object]:
    """Counts plus, per step, median improvement, IQR, and volume-fraction drift."""
    n_fail = sum(1 for record in records if record.status != "ok")
    step_ids = sorted({step for record in records for step in record.steps})
    steps: dict[str, dict[str, float | int | None]] = {}
    for step in step_ids:
        rows = [
            record.steps[step]
            for record in records
            if record.status == "ok" and step in record.steps
        ]
        improvements = [row.improvement_pct for row in rows if row.improvement_pct is not None]
        drifts = [row.vf_binary - row.vf_target for row in rows]
        entry: dict[str, float | int | None] = {
            "n": len(rows),
            "median_vf_drift": _median(drifts),
        }
        if step > 0:
            entry["median_improvement_pct"] = _median(improvements)
            entry["iqr_improvement_pct"] = _iqr(improvements)
            entry["fraction_improved"] = (
                float(np.mean(np.asarray(improvements) > 0.0)) if improvements else None
            )
        steps[str(step)] = entry
    return {"n": len(records), "n_fail": n_fail, "steps": steps}


def records_to_rows(records: list[DesignRecord]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    ordered = sorted(records, key=lambda record: record.id)
    for record in ordered:
        if record.status != "ok" or not record.steps:
            rows.append(
                {
                    "id": record.id,
                    "source": record.source or "",
                    "step": "",
                    "status": record.status,
                    "compliance": "",
                    "improvement_pct": "",
                    "vf_binary": "",
                    "vf_target": "",
                    "gray_fraction": "",
                    "error": record.error or "",
                }
            )
            continue
        for step in sorted(record.steps):
            item = record.steps[step]
            rows.append(
                {
                    "id": record.id,
                    "source": record.source or "",
                    "step": str(step),
                    "status": record.status,
                    "compliance": format_float(item.compliance),
                    "improvement_pct": format_float(item.improvement_pct),
                    "vf_binary": format_float(item.vf_binary),
                    "vf_target": format_float(item.vf_target),
                    "gray_fraction": format_float(item.gray_fraction),
                    "error": "",
                }
            )
    return rows


def write_csv(path: Path, records: list[DesignRecord]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(records_to_rows(records))


def write_batch_json(path: Path, records: list[DesignRecord]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(batch_summary(records), indent=2) + "\n")
