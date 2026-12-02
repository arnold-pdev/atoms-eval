"""Map a raw density field into the SIMP interval (0, 1)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RAW_CUTOFF = 0.0
SIMP_CUTOFF = 0.5
VOID = 1e-9


@dataclass(frozen=True)
class RemapRecord:
    """Audit of one raw → SIMP map. Zero in the raw field lands on 0.5."""

    method: str
    raw_min: float
    raw_max: float
    raw_cutoff: float
    simp_cutoff: float
    scale: float
    vf_raw_at_cutoff: float
    vf_simp_at_cutoff: float

    def to_json(self) -> dict[str, float | str]:
        return {
            "method": self.method,
            "raw_min": self.raw_min,
            "raw_max": self.raw_max,
            "raw_cutoff": self.raw_cutoff,
            "simp_cutoff": self.simp_cutoff,
            "scale": self.scale,
            "vf_raw_at_cutoff": self.vf_raw_at_cutoff,
            "vf_simp_at_cutoff": self.vf_simp_at_cutoff,
        }


def raw_to_simp(rho_raw: np.ndarray, *, void: float = VOID) -> tuple[np.ndarray, RemapRecord]:
    """Per-design scale that pins the raw zero crossing at SIMP 0.5.

    ``scale = max(|min|, |max|)`` and ``rho = 0.5 + 0.5 * raw / scale``, clipped
    to ``[void, 1 - void]``. The clip does not change the 0.5-cut, so

        mean(raw > 0) == mean(rho > 0.5)
    """
    raw = np.asarray(rho_raw, dtype=float)
    if raw.size == 0 or not np.all(np.isfinite(raw)):
        raise ValueError("raw density must be non-empty and finite")
    raw_min = float(raw.min())
    raw_max = float(raw.max())
    scale = max(abs(raw_min), abs(raw_max))
    if scale <= 0.0:
        raise ValueError("degenerate raw density field (all zeros)")

    rho = np.clip(0.5 + 0.5 * (raw / scale), void, 1.0 - void)
    record = RemapRecord(
        method="zero_centered",
        raw_min=raw_min,
        raw_max=raw_max,
        raw_cutoff=RAW_CUTOFF,
        simp_cutoff=SIMP_CUTOFF,
        scale=scale,
        vf_raw_at_cutoff=float(np.mean(raw > RAW_CUTOFF)),
        vf_simp_at_cutoff=float(np.mean(rho > SIMP_CUTOFF)),
    )
    return rho, record


def prepare_density(rho: np.ndarray, density_space: str) -> tuple[np.ndarray, RemapRecord | None]:
    """Return a SIMP field in ``(void, 1 - void)`` and the remap record, if any."""
    values = np.asarray(rho, dtype=float)
    if density_space == "raw":
        mapped, record = raw_to_simp(values)
        return mapped, record
    if density_space != "simp":
        raise ValueError(f"density_space must be 'raw' or 'simp', got {density_space!r}")
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("density must be non-empty and finite")
    if float(values.min()) < -1e-8 or float(values.max()) > 1.0 + 1e-8:
        raise ValueError("simp density is outside [0, 1]")
    return np.clip(values, VOID, 1.0 - VOID), None
