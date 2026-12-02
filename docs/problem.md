# Design directory

```
<id>/
  problem.json
  rho.npy
```

`rho.npy` is a `float64` array with shape `shape` (C order). A flat array of length `nx * ny * nz` is accepted and reshaped in C order.

```json
{
  "id": "cantilever",
  "source": "model-a",
  "shape": [8, 4, 4],
  "bc": [
    [0.0, 0.125, 0.125, 1, 1, 1],
    [0.0, 0.375, 0.125, 1, 1, 1],
    [0.0, 0.125, 0.375, 1, 1, 1],
    [0.0, 0.375, 0.375, 1, 1, 1]
  ],
  "load": [[1.0, 0.25, 0.25, 0, -1, 0]],
  "volume_fraction": 0.25,
  "density_space": "raw"
}
```

| Field | Meaning |
| --- | --- |
| `id` | Used as the results folder name. Defaults to the directory name. |
| `source` | Optional label. In a single results folder, plots draw one series per source. |
| `shape` | Two or three positive integers, element counts. |
| `bc` | One row per support: position, then a 0/1 flag per axis. |
| `load` | One row per load: position, then the force components. |
| `volume_fraction` | Target solid fraction in `(0, 1]`. |
| `density_space` | `"raw"` or `"simp"`. |

In 2D each row has 4 numbers. In 3D each row has 6. The supports in `examples/one` are the four corners of the beam's fixed face. A support at the corner of the whole grid can land in void and leave the solid unrestrained.

## Coordinates

Positions are divided by `max(shape)`. ATOMS builds the mesh with domain lengths `shape / max(shape)`, so a stored position is already a mesh coordinate. The viewer draws unit voxels and places markers at `position * max(shape)`.

## Raw and SIMP fields

`"simp"` is already in `[0, 1]`. Values are clipped to `[1e-9, 1 - 1e-9]` and are not rescaled.

`"raw"` can fall outside `[-1, 1]`. It is mapped per design so the raw zero crossing stays at 0.5:

```
scale = max(|raw_min|, |raw_max|)
rho   = clip(0.5 + 0.5 * raw / scale,  1e-9,  1 - 1e-9)
```

Then `mean(raw > 0) == mean(rho > 0.5)`. The scale, the raw range, and both solid fractions are stored in the design summary under `remap`. An all-zero raw field is rejected.

Compliance and the refined 0.5-cut both use this SIMP field. The viewer, when pointed at an input directory, shows the raw 0-cut so you see the field you supplied.
