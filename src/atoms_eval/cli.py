"""Command line for compliance, refinement, plots, and the 3D view."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_steps(text: str) -> list[int]:
    parts = [part.strip() for part in text.split(",") if part.strip()]
    if not parts:
        raise ValueError("empty --steps")
    try:
        steps = [int(part) for part in parts]
    except ValueError:
        raise ValueError(f"invalid --steps {text!r}") from None
    if any(step < 0 for step in steps):
        raise ValueError("--steps must be >= 0")
    return sorted(set(steps))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="atoms-eval",
        description="Compliance and a few SIMP refinement steps for a folder of voxel designs.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="evaluate and refine every design in a folder")
    run.add_argument("batch", type=Path, help="folder of design directories")
    run.add_argument("--steps", default="0,1,5,10", help="comma-separated SIMP steps (default: 0,1,5,10)")
    run.add_argument("--out", type=Path, required=True, help="results folder to create")
    run.add_argument("--id", default=None, help="only this design id")
    run.add_argument("--force", action="store_true", help="recompute designs that already finished")
    run.add_argument("--move", type=float, default=0.2)
    run.add_argument("--penalty", type=float, default=3.0)

    plot = sub.add_parser("plot", help="histograms and companion plots from a results folder")
    plot.add_argument("folders", nargs="+", type=Path, help="one or more results folders")
    plot.add_argument("--step", type=int, default=None, help="refinement step (default: the largest present)")
    plot.add_argument("--out", type=Path, default=None, help="required when passing more than one folder")

    view = sub.add_parser("view", help="3D view of a part, or PNG export of a results folder")
    view.add_argument("path", type=Path, help="a design directory or a results folder")
    view.add_argument("--steps", default=None, help="comma-separated steps to show, side by side")
    view.add_argument("--export", action="store_true", help="write preview_step{k}.png and do not open a window")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.cmd == "run":
            from atoms_eval.batch import run_batch

            run_batch(
                args.batch,
                args.out,
                parse_steps(args.steps),
                design_id=args.id,
                force=args.force,
                move=args.move,
                penalty=args.penalty,
            )
            return 0
        if args.cmd == "plot":
            from atoms_eval.plots import plot_folders

            dest = plot_folders(args.folders, step=args.step, out=args.out)
            print(f"wrote {dest}")
            return 0
        if args.cmd == "view":
            from atoms_eval.view import view_path

            steps = None if args.steps is None else parse_steps(args.steps)
            written = view_path(args.path, steps=steps, export=args.export)
            for path in written:
                print(f"wrote {path}")
            return 0
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 2
