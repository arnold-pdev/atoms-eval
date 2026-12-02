"""Run compliance and SIMP refinement over a folder of designs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np

from atoms_eval.problem import Design, discover_designs, load_design
from atoms_eval.remap import SIMP_CUTOFF
from atoms_eval.solver import DEFAULT_MOVE, DEFAULT_PENALTY, Evaluation
from atoms_eval.stats import iter_summaries, write_batch_json, write_csv


def normalize_steps(steps: list[int]) -> list[int]:
    """Sorted unique steps. Step 0 is included whenever a later step is requested."""
    if not steps:
        raise ValueError("no steps")
    cleaned = sorted({int(step) for step in steps})
    if any(step < 0 for step in cleaned):
        raise ValueError("steps must be >= 0")
    if cleaned[-1] > 0 and cleaned[0] != 0:
        cleaned = [0, *cleaned]
    return cleaned


def _one_line(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}".splitlines()
    return text[0] if text else type(exc).__name__


def _summary_payload(design: Design, evaluation: Evaluation) -> dict:
    steps = {}
    for step, item in sorted(evaluation.steps.items()):
        steps[str(step)] = {
            "compliance": item.compliance,
            "vf_binary": item.vf_binary,
            "vf_target": item.vf_target,
            "gray_fraction": item.gray_fraction,
            "improvement_pct": item.improvement_pct,
        }
    return {
        "id": design.id,
        "source": design.source,
        "status": "ok",
        "error": None,
        "remap": None if evaluation.remap is None else evaluation.remap.to_json(),
        "atoms": {
            "move": evaluation.move,
            "penalty": evaluation.penalty,
            "cutoff": SIMP_CUTOFF,
        },
        "steps": steps,
    }


def _fail_payload(design_id: str, source: str | None, message: str) -> dict:
    return {
        "id": design_id,
        "source": source,
        "status": "fail",
        "error": message,
        "remap": None,
        "atoms": None,
        "steps": {},
    }


def _covers(summary_path: Path, steps: list[int]) -> bool:
    if not summary_path.is_file():
        return False
    data = json.loads(summary_path.read_text())
    if data.get("status") != "ok":
        return False
    present = set(data.get("steps") or {})
    return all(str(step) in present for step in steps)


def _clear_outputs(directory: Path) -> None:
    for pattern in ("rho_step*.npy", "rho_bin_step*.npy", "preview_step*.png"):
        for path in directory.glob(pattern):
            path.unlink()


def _write_success(directory: Path, design: Design, evaluation: Evaluation) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    _clear_outputs(directory)
    problem = design.directory / "problem.json"
    (directory / "problem.json").write_bytes(problem.read_bytes())
    rho = design.directory / "rho.npy"
    if rho.is_file():
        (directory / "rho.npy").write_bytes(rho.read_bytes())
    for step, item in evaluation.steps.items():
        np.save(directory / f"rho_step{step}.npy", np.asarray(item.rho, dtype=np.float64))
        binary = (np.asarray(item.rho) > SIMP_CUTOFF).astype(np.uint8)
        np.save(directory / f"rho_bin_step{step}.npy", binary)
    (directory / "summary.json").write_text(
        json.dumps(_summary_payload(design, evaluation), indent=2) + "\n"
    )


def _write_failure(directory: Path, design_id: str, source: str | None, message: str, problem: Path | None) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    _clear_outputs(directory)
    if problem is not None and problem.is_file():
        (directory / "problem.json").write_bytes(problem.read_bytes())
        rho = problem.parent / "rho.npy"
        if rho.is_file():
            (directory / "rho.npy").write_bytes(rho.read_bytes())
    (directory / "summary.json").write_text(
        json.dumps(_fail_payload(design_id, source, message), indent=2) + "\n"
    )


def run_batch(
    batch: Path,
    out: Path,
    steps: list[int],
    *,
    design_id: str | None = None,
    force: bool = False,
    move: float = DEFAULT_MOVE,
    penalty: float = DEFAULT_PENALTY,
    evaluate: Callable[..., Evaluation] | None = None,
    echo: Callable[[str], None] | None = print,
) -> dict:
    """Evaluate each design. Failures are recorded and the batch continues.

    Finished designs are skipped unless ``force``. The CSV and batch summary
    are rewritten from every design already in ``out``, not only this invocation.
    """
    steps = normalize_steps(list(steps))
    if evaluate is None:
        from atoms_eval.solver import evaluate_design

        def evaluate(design: Design, requested: list[int], *, move: float, penalty: float) -> Evaluation:
            return evaluate_design(design, requested, move=move, penalty=penalty)

    paths = discover_designs(batch, design_id)
    out = Path(out)
    designs_root = out / "designs"
    designs_root.mkdir(parents=True, exist_ok=True)
    seen: dict[str, Path] = {}
    total = len(paths)

    for index, path in enumerate(paths, start=1):
        design: Design | None = None
        try:
            design = load_design(path)
            if design.id in seen:
                raise ValueError(f"duplicate id {design.id!r} ({seen[design.id].name} and {path.name})")
            seen[design.id] = path
            dest = designs_root / design.id
            if not force and _covers(dest / "summary.json", steps):
                if echo:
                    echo(f"[{index}/{total}] {design.id}  skip")
                continue
            evaluation = evaluate(design, steps, move=move, penalty=penalty)
            _write_success(dest, design, evaluation)
            last = steps[-1]
            item = evaluation.steps[last]
            if echo:
                extra = ""
                if item.improvement_pct is not None:
                    extra = f"  {item.improvement_pct:+.2f}%"
                echo(
                    f"[{index}/{total}] {design.id}  ok  step {last}  "
                    f"C={item.compliance:.6g}{extra}"
                )
        except Exception as exc:
            message = _one_line(exc)
            failed_id = design.id if design is not None else path.name
            source = design.source if design is not None else None
            # A second directory reusing an id must not wipe the first result.
            if design is not None and design.id in seen and seen[design.id] != path:
                if echo:
                    echo(f"[{index}/{total}] {failed_id}  fail  {message}")
                continue
            _write_failure(designs_root / failed_id, failed_id, source, message, path / "problem.json")
            if echo:
                echo(f"[{index}/{total}] {failed_id}  fail  {message}")

    records = iter_summaries(out)
    write_csv(out / "summary.csv", records)
    write_batch_json(out / "summary.json", records)
    n_fail = sum(1 for record in records if record.status != "ok")
    if echo:
        echo(f"wrote {out}  ({len(records)} designs, {n_fail} failed)")
    return {"n": len(records), "n_fail": n_fail, "out": str(out.resolve())}
