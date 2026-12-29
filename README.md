# Particle movement histograms

Two legacy Python scripts for exploring particle trajectories and plotting movement magnitudes, spatial density, trajectories, correlations, and displacement statistics. This repository is a reference for the analysis workflow, not a validated or ready-to-run scientific analysis package.

## Files

- [`movment_size.py`](movment_size.py): early movement-magnitude histogram prototype.
- [`movment_size_hist.py`](movment_size_hist.py): more extensive analysis functions and a script that attempts to generate plots, PDF files, and an analysis summary.

The scripts use NumPy and Matplotlib; the larger script also imports SciPy, seaborn, and scikit-learn. The input and output paths in the main scripts are hard-coded, and importing them can execute the analysis. Do not run them against real data without adapting and reviewing the source first.

## Small, reproducible reference example

The following independent NumPy example illustrates how to check three-dimensional movement lengths and mean squared displacement from the initial frame. It uses synthetic coordinates only, with one particle and three frames. It does not import either legacy script.

```python
import numpy as np

positions = np.array([[[0., 0., 0.]],
                      [[2., 0., 0.]],
                      [[2., 3., 0.]]])
steps = np.linalg.norm(np.diff(positions, axis=0), axis=-1).ravel()
msd = np.mean(np.sum((positions - positions[0])**2, axis=-1), axis=1)
print(steps.tolist())
print(msd.tolist())
```

Expected output:

```text
[2.0, 3.0]
[0.0, 4.0, 13.0]
```

The displacement is measured from the initial frame, not averaged over lag times. Distances use the same units as the input coordinates; MSD uses squared units.

## Input format and known limitations

The `read_xyz` function treats a single integer line as a frame separator and reads the first three numeric columns as `x, y, z`. Conventional XYZ rows with an element label in column one are not supported by this parser. It does not validate particle counts or persistent identities.

- **Step sizes:** the current `calculate_step_sizes` slices each three-coordinate tuple as `[1:4]`, dropping the x coordinate. The synthetic example above produces `[0.0, 3.0]` in the legacy function instead of `[2.0, 3.0]`.
- **Particle identities:** functions that interpret the first field as an atom identifier are inconsistent with the parser's three-coordinate format.
- **MSD:** the isolated `calculate_msd` function agrees with the reference example to floating-point tolerance. This is a narrow synthetic check, not validation of the full workflow.
- The early histogram prototype has hard-coded paths and incomplete frame parsing. Its output should not be used for quantitative conclusions without correction and validation.

Before using either script for research, validate frame parsing, stable particle ordering or explicit identifiers, 3D movement calculations, coordinate units, and the intended statistical estimators with known synthetic trajectories.
