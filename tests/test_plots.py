import json
from pathlib import Path

import pytest

from atoms_eval.plots import plot_folders, series_mode
from atoms_eval.stats import collect_records


def _summary(directory: Path, design_id: str, source: str | None, improvement: float) -> None:
    directory.mkdir(parents=True)
    payload = {
        "id": design_id,
        "source": source,
        "status": "ok",
        "error": None,
        "steps": {
            "0": {
                "compliance": 4.0,
                "improvement_pct": None,
                "vf_binary": 0.3,
                "vf_target": 0.25,
                "gray_fraction": 0.1,
            },
            "5": {
                "compliance": 4.0 * (1.0 - improvement / 100.0),
                "improvement_pct": improvement,
                "vf_binary": 0.24,
                "vf_target": 0.25,
                "gray_fraction": 0.05,
            },
        },
    }
    (directory / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")


def test_plot_groups_sources_inside_one_folder(tmp_path):
    root = tmp_path / "results"
    _summary(root / "designs" / "a", "a", "alpha", 10.0)
    _summary(root / "designs" / "b", "b", "beta", 40.0)
    _summary(root / "designs" / "c", "c", None, -5.0)
    failed = root / "designs" / "d"
    failed.mkdir(parents=True)
    (failed / "summary.json").write_text(
        json.dumps({"id": "d", "source": "alpha", "status": "fail", "error": "nope", "steps": {}}) + "\n"
    )
    records = collect_records([root])
    assert series_mode(records) == "source"
    dest = plot_folders([root], step=5)
    for name in ("improvement_hist.png", "compliance_scatter.png", "volume_fraction.png"):
        assert (dest / name).stat().st_size > 0


def test_plot_several_folders_needs_an_output_directory(tmp_path):
    first = tmp_path / "model-a"
    second = tmp_path / "model-b"
    _summary(first / "designs" / "a", "a", None, 12.0)
    _summary(second / "designs" / "b", "b", None, 18.0)
    with pytest.raises(ValueError, match="--out"):
        plot_folders([first, second])
    dest = plot_folders([first, second], out=tmp_path / "comparison")
    assert (dest / "improvement_hist.png").is_file()
    records = collect_records([first, second])
    assert series_mode(records) == "folder"
