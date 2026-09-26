# Hyperparameter Grid Search

Exhaustive hyperparameter search for R-ILC, Euclidean Adam-ILC, PD-ILC, and PID using the existing experiment implementations.

## Run

```bash
python -m experiment_hpo R-ILC
```

Algorithm identifiers: `R-ILC`, `Adam-ILC`, `PD-ILC`, and `PID`. Commands are executed from the repository root.

The selected search is prepared automatically and runs headlessly with four concurrent workers. Each algorithm evaluates 54 parameter combinations across the `heart`, `circle`, and `triangle` initializations: 162 tasks per algorithm and 648 tasks in total.

Candidate values are defined in `src/soarm101_mujoco/assets/config/hpo_grid.yaml`. All combinations are evaluated. Repeating an algorithm command resumes its existing search, skips completed and failed tasks, and restarts interrupted tasks.

## Resume

```bash
python -m experiment_hpo --resume
```

Resumes the most recently launched search with four concurrent workers. Use `Ctrl+C` to interrupt execution. Interrupted tasks restart from the beginning; individual ILC trials are not resumed from checkpoints.

Source code, configuration files, model assets, and dependency versions must match the frozen search manifest. Changes require a new search directory.

## Export Combined Results

```bash
python -m experiment_hpo --summary
```

Exports a single combined file after all four algorithm searches have finished and each has a valid optimum:

```text
experiment_hpo/results/best_parameters.yaml
```

The file contains the selected parameters, score, combination identifier, and source directory for each algorithm. Missing, incomplete, or entirely invalid searches prevent export. If an earlier combined file exists while the selected searches are incomplete, it is removed to prevent stale results from being used.

## Evaluation Protocol

Each parameter combination is evaluated under all three initializations:

```text
normalized_error = final_tracking_rmse / initial_tracking_rmse
score = mean(normalized_error_heart, normalized_error_circle, normalized_error_triangle)
```

- **Initial error:** Cartesian position RMSE over 200 samples between the desired trajectory and the raw MuJoCo forward-kinematics output of the frozen IK-initialized joint trajectory. The IK solver residual is not used for scoring.
- **Final error:** Trial 10 for the three ILC methods, or the output of one complete PID correction. ILC trial 1 evaluates the initial trajectory before learning updates.
- **Selection:** Each algorithm minimizes its own mean normalized error. A failure under any initialization excludes the parameter combination from the valid ranking. Surface deviation is recorded but does not enter the score.

## Output Files

Algorithm-specific results are stored under `experiment_hpo/results/` in `radam_ilc/`, `euclidean_adam_ilc/`, `pd_ilc/`, and `pid/`.

| Path | Contents |
|---|---|
| `reports/ranking.csv` | Parameter rankings, initialization-specific error ratios, and mean scores |
| `reports/summary.yaml` | Completion counts, failure counts, and search summary |
| `reports/best_<method>.yaml` | Complete configuration for the selected optimum after the search finishes |
| `runs/` | Per-task logs, execution states, and raw results |

Individual search directories do not export `best_parameters.yaml`. The combined file is generated exclusively by `--summary`.
