# Results folder

`atoms-eval run` writes only under `--out`.

```
results/
  summary.csv
  summary.json
  plots/                          # written by `plot`, not by `run`
    improvement_hist.png
    compliance_scatter.png
    volume_fraction.png
  designs/<id>/
    problem.json                  # copy of the input
    rho.npy                       # copy of the input field
    summary.json
    rho_step0.npy                 # float64 SIMP field
    rho_bin_step0.npy             # uint8 0.5-cut
    rho_step5.npy
    rho_bin_step5.npy
    preview_step0.png             # written by `view --export`
```

JSON is indented two spaces and ends with a newline. Arrays are `.npy`. Figures are PNG at 160 dpi.

`summary.csv` has one row per design and step:

`id`, `source`, `step`, `status`, `compliance`, `improvement_pct`, `vf_binary`, `vf_target`, `gray_fraction`, `error`

Floats use 8 significant digits. A failed design is one row with `status` `fail` and a one-line `error`.

## Plots from a folder

`atoms-eval plot results/` loads every `designs/*/summary.json` (or, if you point it at `designs/` itself, every child summary).

- The default step is the largest step number present.
- Failed designs are omitted from the figures. The title counts how many were drawn and how many failed.
- If any design sets `source`, each source is a series. Designs with no source are the series `all`.
- `atoms-eval plot results/a results/b --out comparison/` draws one series per folder, labeled by the folder name. `--out` is required for more than one folder.

The three figures are the improvement histogram (dashed line at each series median), compliance at step 0 against compliance at the chosen step, and volume fraction before against after. The volume-fraction figure marks each distinct target on the diagonal.
