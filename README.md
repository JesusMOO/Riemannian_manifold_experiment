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

The research objective is to compensate for model error through iterative
learning. ILC methods update the joint trajectory between trials; PID is a non-learning
feedback baseline. The current implementation evaluates raw MuJoCo forward
kinematics and checks consistency with the analytical model; it does not inject
a separate nominal-versus-plant model mismatch. Tracking RMSE alone therefore
does not isolate model error from initialization and numerical errors.

Runs are identified by experiment ID, method, and initialization case, with no
random-seed option or seed field. New results are written directly under
`<output-root>/<experiment-id>/<method>/<initialization>/`, with
`run_summary.yaml`. Historical `seed_XX/` directories and `seed_summary.yaml`
files remain unchanged; comparison reports and trial CSV readers accept the
historical result layout/schema. Use a new experiment ID for each new run.

The experiments evaluate the following methods:

- **Riemannian Adam-ILC:** adaptive trial-to-trial learning on an implicit joint manifold.
- **Euclidean Adam-ILC:** Adam-style trial-to-trial updates in the ambient Euclidean joint space.
- **PD-ILC:** proportional-derivative corrections learned across repeated trials.
- **PID:** a single Cartesian PID correction of the frozen nominal trajectory.

The package includes analytical Denavit-Hartenberg forward kinematics, MuJoCo forward-kinematics consistency checks, experiment logging, per-run summaries, and comparison plots.

## Formal R-ILC parameters

All three initializations (`heart`, `circle`, and `triangle`) use the same formal
R-ILC parameters, whether run individually or in the four-method comparison:

| Parameter | Formal setting |
| --- | --- |
| Learning-rate schedule | `eta_k = 0.03 / k^0.6` |
| Momentum weight | `beta_k = 0.9` |
| Second-moment weight | `theta_k = 1 - 0.04 / k^0.6` |
| Stabilizer | `epsilon = 1e-16`, inside the square root |
| Adaptive denominator | `sqrt(v_k_t + 1e-16)` |

Both the normal update and the momentum-restart update use
`-eta_k * m_k_t / sqrt(v_k_t + epsilon)` before filtering, step limiting, and
constraint correction. The denominator floor is `sqrt(epsilon) = 1e-8`.
The authoritative runtime settings are in `src/soarm101_mujoco/assets/config/radam.yaml`;
`key_point.yaml` records the same parameter and formula contract.

Euclidean Adam-ILC retains its own baseline stabilizer and update rule. Each new
run records its resolved parameters in `run_manifest.yaml` and its epsilon in
`trial_metrics.csv` and `optimizer_state_arrays.npz`. Existing result archives
retain the parameters used when they were generated; changing the configuration
does not update their trajectories or metrics.

## Shared baseline correction limits

Euclidean Adam-ILC, PD-ILC, and PID use the same correction limits for all
three initializations (`heart`, `circle`, and `triangle`):

| Parameter | Shared setting |
| --- | --- |
| Cartesian correction vector L2 norm | 0.03 m (30 mm) |
| Five-joint correction vector L2 norm | 0.20 rad |

Each method first limits its Cartesian correction, maps it through the damped
position Jacobian inverse, and then limits the joint correction. Corrections
exceeding either limit are scaled uniformly to preserve their direction.
The joint limit applies to the entire correction vector, not to each joint
separately; joint position bounds are checked separately afterward.

The runtime values are defined in `euclidean_adam_ilc.yaml`, `pd_ilc.yaml`, and
`pid.yaml` under `src/soarm101_mujoco/assets/config/`. These settings apply to both
standalone and four-method comparison runs. Riemannian Adam-ILC retains its
separate error-relative step limit. PID's integral-state limit remains
0.025 m·knot; it is distinct from the Cartesian correction limit.

Archived results and their parameter snapshots retain the limits used when
they were generated. New limits require new experiment runs; existing metrics
must not be relabeled as results under the shared limits.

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

The comparison runs 10 trials for each ILC method, renders every second trial, and runs PID once. After all four methods complete, it exports a comparison CSV with tracking RMSE and whole-run maximum inward and outward distances, plus R-ILC gradient-norm and loss plots, linear and logarithmic tracking RMSE comparisons, and one inward/outward bar chart per algorithm. All distance fields use metres.

In every experiment viewer, later visible trajectory segments cover earlier
segments where their strokes overlap.

## Outputs

Each standalone experiment (`soarm101-radam`, `soarm101-euclidean-adam-ilc`,
`soarm101-pd-ilc`, and `soarm101-pid`) automatically exports its directional
surface-distance chart after saving trial data, before waiting for the final
viewer window to close. The PNG is saved beside `trial_metrics.csv` in
`<output-root>/<experiment-id>/<method>/<initialization>/` as
`surface_deviation_<method>.png`. No four-method batch run is required.
When some trials fail, the chart includes only completed trials; no chart is
created if none completed.

Results are written to `results/` by default:

| File | Description |
| --- | --- |
| `sample_arrays.npz` | Per-trajectory-point data |
| `optimizer_state_arrays.npz` | Optimizer state for applicable methods |
| `trial_metrics.csv` | Per-trial metrics, including `surface_conformity_max_m`: maximum two-sided surface deviation |
| `run_summary.yaml` | Summary for each method and initialization run |
| `comparison_summary.csv` | Four-method comparison, including maximum inward and maximum outward distances across all trials |
| `riemannian_gradient_norm.png` | R-ILC `global_riemannian_gradient_norm` per completed trial |
| `loss.png` | R-ILC `loss_f_qk` evaluated before the trial update |
| `comparison_tracking_rmse.png` | Four-method `tracking_rmse_m` comparison on a linear vertical axis |
| `comparison_tracking_rmse_log.png` | The same RMSE values on a logarithmic vertical axis |
| `surface_deviation_<method>.png` | Per-algorithm directional bars: each trial's outward maximum above zero and inward maximum below zero; 300-DPI PNG |

The comparison figures and summary are saved in
`results/four_experiments_<timestamp>/unit_experiment_<timestamp>/`. The batch automatically generates eight PNG figures: four convergence plots and
four directional surface-distance charts. The convergence plots follow the
reference images in `example/`: white backgrounds, bold serif text, complete
axis frames, light gray grids, and the exact titles `Riemannian Gradient Norm`,
`Loss`, and `Tracking RMSE`. Their horizontal axis is labeled `ILC Trial`.
Both RMSE plots connect recorded ILC trial values without smoothing and show the
single PID execution as a cyan horizontal dashed baseline; R-ILC, Euclidean
Adam-ILC, and PD-ILC are blue, red, and green, respectively. Gradient norm and
loss use scientific notation and only R-ILC data. All four are 300-DPI PNGs.
Axis ranges follow the actual data rather than copying historical example values. The four surface-distance charts use
trial numbers on the horizontal axis, positive outward maxima and negative inward
maxima on the vertical axis, and a shared zero baseline within each chart. PID
has one trial, so its chart contains one pair of directional bars. Each chart uses
the same symmetric linear vertical scale: -6 to +6 with a fixed multiplier
of 10^-3 m (limits -0.006 to +0.006 m, ticks every 0.002 m). This applies to both
standalone and batch plots. Tiny R-ILC residuals appear close to zero; the caption
retains their numerical maxima. If data exceed the shared limits, export raises
an error instead of silently clipping bars; update `SURFACE_DISTANCE_AXIS_LIMIT_M`
for all algorithms together. All vertical distances are in metres.

The comparison CSV reports two directional surface-distance statistics across
all completed trials and all 200 raw-FK pen-tip points in each trial:

| Field | Meaning |
| --- | --- |
| `maximum_inward_surface_distance_max_m` | Maximum inward distance over the entire run |
| `maximum_outward_surface_distance_max_m` | Maximum outward distance over the entire run |

For signed first-order normal distance `d = phi(y) / ||grad phi(y)||`, negative
values indicate inward penetration and positive values indicate outward departure.
The two CSV statistics are `max_{k,t} max(0, -d)` and `max_{k,t} max(0, d)`,
respectively, in metres. A side with no departure has maximum distance zero.
These are whole-run maxima, not averages or final-trial-only measurements.

The summary reads `trial_index`, `implicit_constraint_residual`, and
`surface_conformity_distance_m` from each run's `sample_arrays.npz`, checking
that every completed trial has its recorded number of points. Per-trial CSVs
retain their detailed metrics. Each directional bar is the maximum for that
trial, while the comparison CSV reports the maximum across the whole run.
Re-exporting replaces the old `comparison_gouge.png` with the four directional
charts. These distances are geometric approximations,
not measurements of contact force or material deformation.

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
