<div align="center">

# SO-ARM101 MuJoCo ILC Experiments

### Trajectory-tracking experiments for the SO-ARM101 robot in MuJoCo

Compare Riemannian Adam-ILC, Euclidean Adam-ILC, PD-ILC, and PID on tracking trajectories defined on an ellipsoidal surface.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-3.4%2B-00A6D6)](https://mujoco.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.21%2B-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-3.5%2B-11557C)](https://matplotlib.org/)
[![License](https://img.shields.io/badge/License-Apache--2.0-0B7DBE)](LICENSE)

[Installation](#installation) · [Quick Start](#quick-start) · [Outputs](#outputs) · [Project Structure](#project-structure) · [License](#license)

</div>

---

## Overview

This project provides reproducible SO-ARM101 pen-drawing experiments in MuJoCo. It compares four control and learning methods on 200-point heart, circle, and triangle trajectories defined on an implicit ellipsoidal surface.

The experiments evaluate the following methods:

- **Riemannian Adam-ILC:** adaptive trial-to-trial learning on an implicit joint manifold.
- **Euclidean Adam-ILC:** Adam-style trial-to-trial updates in the ambient Euclidean joint space.
- **PD-ILC:** proportional-derivative corrections learned across repeated trials.
- **PID:** a single Cartesian PID correction of the frozen nominal trajectory.

The package includes analytical Denavit-Hartenberg forward kinematics, MuJoCo forward-kinematics consistency checks, experiment logging, per-run summaries, and comparison plots.

## Installation

### Requirements

- Python 3.10 or later
- MuJoCo 3.4 or later
- A local desktop with OpenGL support for interactive visualization

### Linux and macOS

```bash
python -m pip install -e .
```

### Windows PowerShell

```powershell
py -m pip install -e .
```

## Quick Start

Start with a short Riemannian Adam-ILC smoke test:

```bash
soarm101-radam \
  --experiment-id radam_smoke \
  --trials 2 \
  --render-every 0 \
  --auto-close-final-viewer
```

Run the other methods with their corresponding commands:

```bash
soarm101-euclidean-adam-ilc --experiment-id euclidean_smoke --trials 2 --render-every 0 --auto-close-final-viewer
soarm101-pd-ilc --experiment-id pd_smoke --trials 2 --render-every 0 --auto-close-final-viewer
soarm101-pid --experiment-id pid_smoke --render-every 0 --auto-close-final-viewer
```

Choose the initial trajectory with:

```bash
--initialization heart|circle|triangle
```

Run the complete four-method comparison for a heart trajectory:

```bash
python run_all_experiments.py heart
```

The comparison runs 10 trials for each ILC method, renders every second trial, and runs PID once. After all four methods complete, it automatically exports tracking RMSE and maximum gouge depth plots in metres.

In every experiment viewer, later visible trajectory segments cover earlier
segments where their strokes overlap.

## Outputs

Results are written to `results/` by default:

| File | Description |
| --- | --- |
| `sample_arrays.npz` | Per-trajectory-point data |
| `optimizer_state_arrays.npz` | Optimizer state for applicable methods |
| `trial_metrics.csv` | Per-trial metrics; distance fields use metres |
| `seed_summary.yaml` | Summary for each random seed |
| `comparison_summary.csv` | Aggregated four-method comparison |
| `comparison_tracking_rmse.png` | `tracking_rmse_m`: 3D tracking RMSE over the 200 points in each trial |
| `comparison_gouge.png` | `paper_inward_surface_distance_max_m`: maximum inward surface distance over the 200 points in each trial |

The comparison figures and summary are saved in
`results/four_experiments_<timestamp>/unit_experiment_<timestamp>/`. The plots
connect the recorded ILC trial values without smoothing and show the single PID
execution as a horizontal dashed baseline.

Gouge is the maximum first-order inward surface distance among the 200 raw-FK
pen-tip points in each trial, measured in metres. It is a geometric approximation
of penetration depth rather than measured material deformation.

## Project Structure

```text
.
├── run_all_experiments.py        # One-command comparison launcher
├── pyproject.toml                # Package metadata and dependencies
└── src/soarm101_mujoco/
    ├── assets/                   # YAML, MJCF, STL, and DH parameters
    ├── control/                  # Path feedback and joint updates
    ├── core/                     # Model loading and MuJoCo simulation
    ├── evaluation/               # Recording, aggregation, and plotting
    ├── experiments/              # Algorithm and validation entry points
    ├── kinematics/               # Analytical DH, FK, and Jacobian tools
    └── optimization/             # Manifold and optimizer implementations
```

## License

This project is licensed under the [Apache License 2.0](LICENSE).
