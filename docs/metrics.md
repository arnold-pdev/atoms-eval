# What is measured

Material is unit Young's modulus and Poisson ratio 0.33. The density filter radius is `1.5 / max(shape)`. The SIMP penalty defaults to 3 and the move limit to 0.2.

## Compliance

Compliance is the finite-element compliance of the **0.5-cut** of the SIMP field. Cells with density above 0.5 are solid; the rest are void. This is not the filtered continuous objective that the optimizer sees internally.

Step 0 is that cut before any density update. Step `k` is the field after `k` SIMP updates, cut the same way. One optimizer run produces every requested step, so step 5 and step 10 are prefixes of the same sequence.

## Improvement

```
improvement_pct = 100 * (C0 - Ck) / C0
```

Positive means the cut got stiffer. Step 0 has no improvement. If `C0` is 0 the percentage is left empty.

## Other columns

- `vf_binary` is the solid fraction of the 0.5-cut.
- `vf_target` is `volume_fraction` from the design.
- Volume-fraction drift in the batch summary is `vf_binary - vf_target`.
- `gray_fraction` is the share of cells with density strictly between 0.05 and 0.95, measured on the continuous field before the cut.

The batch `summary.json` reports, for each step, how many designs succeeded, the median and interquartile range of improvement (steps after 0), the fraction with improvement above 0, and the median volume-fraction drift.
