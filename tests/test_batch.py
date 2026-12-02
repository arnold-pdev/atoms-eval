import json

import numpy as np

from atoms_eval.batch import normalize_steps, run_batch
from atoms_eval.problem import Design, write_design
from atoms_eval.solver import Evaluation, StepResult
from atoms_eval.stats import batch_summary, format_float


def _write(folder, name, source=None):
    write_design(
        folder / name,
        Design(
            id=name,
            shape=(2, 2, 2),
            bc=np.array([[0.0, 0.0, 0.0, 1, 1, 1]]),
            load=np.array([[1.0, 0.5, 0.5, 0, -1, 0]]),
            volume_fraction=0.25,
            density_space="simp",
            source=source,
            rho=np.full((2, 2, 2), 0.7),
            directory=folder / name,
        ),
    )


def _fake(calls):
    def evaluate(design, steps, *, move, penalty):
        calls.append(design.id)
        steps_out = {}
        for step in steps:
            rho = np.full(design.shape, 0.2 if step else 0.8)
            steps_out[step] = StepResult(
                step=step,
                compliance=4.0 if step == 0 else 2.0,
                vf_binary=0.0 if step else 1.0,
                vf_target=design.volume_fraction,
                gray_fraction=0.0,
                improvement_pct=None if step == 0 else 50.0,
                rho=rho,
            )
        return Evaluation(remap=None, move=move, penalty=penalty, steps=steps_out)

    return evaluate


def test_normalize_steps_includes_step_zero():
    assert normalize_steps([5, 1, 5]) == [0, 1, 5]


def test_batch_records_failure_and_skips_finished(tmp_path):
    batch = tmp_path / "batch"
    _write(batch, "ok-part", source="a")
    _write(batch, "bad-part", source="a")
    calls: list[str] = []

    def evaluate(design, steps, *, move, penalty):
        if design.id == "bad-part":
            raise RuntimeError("singular\nsecond line")
        return _fake(calls)(design, steps, move=move, penalty=penalty)

    out = tmp_path / "results"
    lines: list[str] = []
    summary = run_batch(batch, out, [5], evaluate=evaluate, echo=lines.append)
    assert summary["n_fail"] == 1
    assert calls == ["ok-part"]
    saved = json.loads((out / "designs" / "ok-part" / "summary.json").read_text())
    assert set(saved["steps"]) == {"0", "5"}
    assert (out / "designs" / "ok-part" / "rho_bin_step5.npy").is_file()
    assert (out / "designs" / "ok-part" / "rho.npy").is_file()
    failed = json.loads((out / "designs" / "bad-part" / "summary.json").read_text())
    assert failed["status"] == "fail"
    assert failed["error"] == "RuntimeError: singular"
    csv = (out / "summary.csv").read_text()
    assert "ok-part" in csv and "bad-part" in csv
    assert format_float(50.0) in csv

    run_batch(batch, out, [5], design_id="ok-part", evaluate=evaluate, echo=lines.append)
    assert calls == ["ok-part"]
    assert any("skip" in line for line in lines)

    run_batch(batch, out, [5], design_id="ok-part", force=True, evaluate=evaluate, echo=lines.append)
    assert calls == ["ok-part", "ok-part"]


def test_duplicate_id_does_not_replace_the_first_result(tmp_path):
    batch = tmp_path / "batch"
    _write(batch, "first")
    _write(batch, "second")
    text = (batch / "second" / "problem.json").read_text().replace("second", "first")
    (batch / "second" / "problem.json").write_text(text)
    calls: list[str] = []
    run_batch(batch, tmp_path / "out", [0], evaluate=_fake(calls), echo=lambda _line: None)
    assert calls == ["first"]
    summary = json.loads((tmp_path / "out" / "designs" / "first" / "summary.json").read_text())
    assert summary["status"] == "ok"


def test_batch_summary_median_and_iqr():
    def record(improvement):
        from atoms_eval.stats import DesignRecord, StepRecord

        return DesignRecord(
            id=str(improvement),
            source=None,
            status="ok",
            error=None,
            steps={
                0: StepRecord(0, 2.0, None, 0.2, 0.25, 0.0),
                1: StepRecord(1, 1.0, float(improvement), 0.2, 0.25, 0.0),
            },
        )

    summary = batch_summary([record(v) for v in (1, 2, 3, 4)])
    step = summary["steps"]["1"]
    assert step["median_improvement_pct"] == 2.5
    assert step["iqr_improvement_pct"] == 1.5
    assert step["fraction_improved"] == 1.0
    assert summary["n"] == 4
    assert summary["n_fail"] == 0
