# atoms-eval

Compliance of a voxel design, and a few SIMP density steps that try to lower it.

The finite-element solver is [ATOMS](https://github.com/ahnobari/NITO_Public), from the `nito` submodule. This repository does not copy or modify ATOMS. It builds one structured-grid problem per design, reports the compliance of the 0.5-cut, and can take a fixed number of density updates.

Shape derivatives, surface meshing, and a web viewer are out of scope.

## Install

`scikit-sparse` (the Cholesky factorization ATOMS imports) has no `linux/arm64` build. On Apple Silicon, use a `linux/amd64` container.

```bash
git submodule update --init --depth 1 nito
git -C nito checkout 48bb051d5b63e44dbb471d88ab058835eb2e9c79
conda env create -f environment.yml
conda activate atoms-eval
pip install -e .
```

`ATOMS_NITO_ROOT` can point at a checkout of NITO_Public if `nito/` is not the submodule.

## A design

A batch is a folder of directories. Each directory is one design:

```
batch/cantilever/
  problem.json
  rho.npy
```

`problem.json` holds the grid shape, supports, loads, volume-fraction target, and whether `rho.npy` is a raw field (`"raw"`) or already in `(0, 1)` (`"simp"`). Positions are divided by `max(shape)`, which is the coordinate frame ATOMS uses. Details and the remap formula are in [docs/problem.md](docs/problem.md).

`examples/one` is a small cantilever, already a 0/1 beam at its volume target. A short run should report almost no change; a raw generator field is where the steps move the design.

## Commands

```bash
atoms-eval run examples --steps 0,1 --out results/example
atoms-eval plot results/example --step 1
atoms-eval view examples/one
atoms-eval view results/example/designs/cantilever --steps 0,1
atoms-eval view results/example --export
```

`run` walks each design directory, one at a time. Step 0 is always written: it is the field before any SIMP update, and later improvements are relative to it. A design whose summary already covers the requested steps is skipped. `--force` recomputes it. One failed design is recorded and the batch continues.

`plot` reads whatever design summaries are in the folder. One folder writes `plots/` inside it. Several folders need `--out`; each folder is one series, named by the folder. Inside a single folder, an optional `source` string on each design splits the series.

`view` opens a PyVista window: solid voxels, support points, load arrows. `--export` writes `preview_step{k}.png` and does not open a window. A raw input is drawn at the 0-cut. Refined steps are drawn at the 0.5-cut.

## Output

```
results/example/
  summary.csv
  summary.json
  plots/
    improvement_hist.png
    compliance_scatter.png
    volume_fraction.png
  designs/cantilever/
    problem.json
    rho.npy
    summary.json
    rho_step0.npy
    rho_bin_step0.npy
    preview_step0.png
```

The input batch is not modified. Column definitions, the improvement percentage, and how a plot chooses its series are in [docs/output.md](docs/output.md) and [docs/metrics.md](docs/metrics.md).

## Python

```python
from atoms_eval.problem import load_design
from atoms_eval.solver import evaluate_design

design = load_design("examples/one")
result = evaluate_design(design, steps=[0, 1])
print(result.steps[1].improvement_pct)
```
