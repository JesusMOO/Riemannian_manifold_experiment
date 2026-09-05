<div align="center">

# SO-ARM101 MuJoCo ILC Experiments

### Trajectory-tracking experiments for the SO-ARM101 robot in MuJoCo

Compare Riemannian Adam-ILC, Euclidean Adam-ILC, PD-ILC, and PID on drawing tasks constrained to an ellipsoidal surface.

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
- **PID:** a single Cartesian PID correction of the frozen nominal trajectory, using the controller ported from `so_arm_drawing_ws`.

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

On a headless system, disable periodic rendering and automatically close the final viewer:

```bash
--render-every 0 --auto-close-final-viewer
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

### PID controller

The PID control implementation is ported from
`/home/spenta/so_arm_drawing_ws/src/soarm101_mujoco/soarm101_mujoco/control/cartesian_pid.py`.
Its origin and SHA-256 are recorded in `pid.yaml` and each new PID run manifest.
It measures all 200 nominal pen-tip positions from the frozen initial joint
trajectory `Q1`, computes `error[t] = desired[t] - FK(Q1[t])`, and applies each
PID correction to `Q1[t]` using its damped position Jacobian inverse. Integral
and previous-error states carry across points and reset at the start of each
execution. Corrected joint positions do not carry into the next point.

| Behavior | Previous sequential PID | Current frozen-nominal PID |
| --- | --- | --- |
| Joint configuration before correction | Previous corrected command plus the nominal joint increment | The current point of frozen `Q1` |
| Error and Jacobian evaluated at | The propagated pre-feedback configuration | The nominal configuration |
| Correction at one point affects later joint-state bases | Yes | No; only the PID integral and previous-error states carry across points |
| Gains | `Kp=0.85`, `Ki=0.04`, `Kd=0.08` | Same gains and correction limits as the source controller |

The source project defaults to 140 repeated fixed-controller evaluations. This
project keeps **one execution**, a horizontal PID plot baseline, RMSE and maximum
gouge in **m**, and CSVs without P95 columns. The source project's deformation
metric is not imported; all four methods retain this project's common distance
definition. Both PID versions use kinematic FK evaluation without output
projection or manifold retraction.

New PID `sample_arrays.npz` files store `measured_nominal_mujoco_fk_xyz_m` and
the corrected `mujoco_fk_output_xyz_m`. Sequential-state and online-replay fields
are replaced by the nominal measurement. `joint_correction_rad` follows the
source controller: it is the correction after norm limiting and before final
joint-limit clipping; `commanded_joint_position_rad` is the clipped command.
New CSV measurement counts are `nominal_measurement_count` and
`output_measurement_count`. Existing result directories retain their original
PID algorithm and schemas; use the new experiment's manifest to identify its
controller version.

## Outputs

Results are written to `results/` by default:

| File | Description |
| --- | --- |
| `sample_arrays.npz` | Per-trajectory-point data |
| `optimizer_state_arrays.npz` | Optimizer state for applicable methods |
| `trial_metrics.csv` | Metrics for each trial; distance fields use metres and P95 columns are omitted |
| `seed_summary.yaml` | Summary for each random seed |
| `comparison_summary.csv` | Aggregated four-method comparison |
| `comparison_tracking_rmse.png` | Per-trial tracking RMSE (m), comparing all four methods |
| `comparison_gouge.png` | Per-trial maximum gouge depth (m), comparing all four methods |

The two comparison figures and `comparison_summary.csv` are saved in
`results/four_experiments_<timestamp>/unit_experiment_<timestamp>/`.
Both plots connect the recorded ILC trial values without smoothing. PID is shown
as a horizontal dashed line labelled **PID (single execution baseline)**, using
its single recorded execution. The horizontal axis denotes ILC trials.

The plotted fields are read directly from each method's `trial_metrics.csv`:

| Plot | CSV field | Statistic over the 200 points in each trial |
| --- | --- | --- |
| RMSE | `tracking_rmse_m` | Square root of the mean squared 3D distance from the desired trajectory |
| Gouge | `paper_inward_surface_distance_max_m` | Maximum inward surface distance within that trial |

Gouge uses the existing first-order inward distance
`max(0, -h(p) / ||grad h(p)||)` of the raw FK pen-tip output, where `h = 0`
defines the ellipsoid and `h < 0` is inside. It is a geometric approximation of
penetration depth, not measured material deformation. A value of zero means no
inward penetration; the original values are preserved. Each trial has its own
maximum; the gouge curve is neither a running maximum nor a final-trial-only
statistic. Both vertical axes use **m**, with no conversion to mm or percentages.

For all four methods, `trial_metrics.csv` retains the mean and maximum inward
distances but omits `tracking_p95_m`, `surface_conformity_p95_m`, and
`paper_inward_surface_distance_p95_m`. Seed summaries also omit the derived P95
entry. Per-point arrays in `sample_arrays.npz` are retained.
Contact-ratio and normalized-convergence plots are no longer exported;
re-exporting a batch removes those obsolete comparison images and the old mean
inward-distance image. Other recorded diagnostics remain available in the CSV
and seed summaries.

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
