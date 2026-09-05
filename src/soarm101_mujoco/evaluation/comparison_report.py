"""Export tracking RMSE and maximum gouge depth in metres for four methods."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass(frozen=True)
class ComparisonMethod:
    method: str
    label: str
    color: str


COMPARISON_METHODS = (
    ComparisonMethod("radam_ilc", "Riemannian Adam-ILC", "#0072B2"),
    ComparisonMethod("euclidean_adam_ilc", "Euclidean Adam-ILC", "#E69F00"),
    ComparisonMethod("pd_ilc", "PD-ILC", "#009E73"),
    ComparisonMethod("pid", "PID", "#CC79A7"),
)

SUMMARY_FIELDS = (
    "algorithm",
    "method",
    "shape",
    "run_status",
    "trial_count",
    "completed_trial_count",
    "final_trial",
    "initial_tracking_rmse_m",
    "final_tracking_rmse_m",
    "best_tracking_rmse_m",
    "tracking_improvement_percent",
    "recent_up_to_10_tracking_rmse_mean_m",
    "final_contact_ratio",
    "minimum_contact_ratio",
    "final_inward_surface_distance_mean_m",
    "final_inward_surface_distance_max_m",
    "maximum_inward_surface_distance_max_m",
    "total_trial_wall_time_s",
    "trial_metrics_csv",
)


def _trial_csv(batch_directory: Path, method: str) -> Path:
    candidates = sorted(
        path
        for path in batch_directory.rglob("trial_metrics.csv")
        if method in path.parts
    )
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"expected one trial_metrics.csv for {method}, found {len(candidates)}"
        )
    return candidates[0]


def _read_trials(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"trial metrics are empty: {path}")
    required = {
        "method",
        "initialization_case",
        "trial_index",
        "trial_status",
        "tracking_rmse_m",
        "geometric_contact_ratio",
        "paper_inward_surface_distance_mean_m",
        "paper_inward_surface_distance_max_m",
        "trial_wall_time_s",
    }
    missing = required.difference(rows[0])
    if missing:
        raise ValueError(f"{path} is missing fields: {', '.join(sorted(missing))}")
    return sorted(rows, key=lambda row: int(row["trial_index"]))


def _finite_values(rows: Iterable[Mapping[str, str]], field: str) -> list[float]:
    values = []
    for row in rows:
        try:
            value = float(row[field])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(value):
            values.append(value)
    return values


def _series(
    rows: Sequence[Mapping[str, str]], field: str
) -> tuple[list[int], list[float]]:
    trials = []
    values = []
    for row in rows:
        try:
            trial = int(row["trial_index"])
            value = float(row[field])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(value):
            trials.append(trial)
            values.append(value)
    return trials, values


def _summary_row(
    method: ComparisonMethod,
    rows: Sequence[Mapping[str, str]],
    source: Path,
) -> dict[str, object]:
    completed = [row for row in rows if row["trial_status"] == "completed"]
    if not completed:
        raise ValueError(f"no completed trials in {source}")
    tracking = _finite_values(completed, "tracking_rmse_m")
    contact = _finite_values(completed, "geometric_contact_ratio")
    inward_distance_mean = _finite_values(
        completed, "paper_inward_surface_distance_mean_m"
    )
    inward_distance_max = _finite_values(
        completed, "paper_inward_surface_distance_max_m"
    )
    wall_time = _finite_values(completed, "trial_wall_time_s")
    if not all((tracking, contact, inward_distance_mean, inward_distance_max)):
        raise ValueError(f"comparison metrics are incomplete in {source}")
    initial_rmse = tracking[0]
    final_rmse = tracking[-1]
    improvement = (
        0.0
        if initial_rmse == 0.0
        else 100.0 * (initial_rmse - final_rmse) / initial_rmse
    )
    return {
        "algorithm": method.label,
        "method": method.method,
        "shape": completed[-1]["initialization_case"],
        "run_status": (
            "completed"
            if len(completed) == len(rows)
            and all(row["trial_status"] == "completed" for row in rows)
            else "incomplete"
        ),
        "trial_count": len(rows),
        "completed_trial_count": len(completed),
        "final_trial": int(completed[-1]["trial_index"]),
        "initial_tracking_rmse_m": initial_rmse,
        "final_tracking_rmse_m": final_rmse,
        "best_tracking_rmse_m": min(tracking),
        "tracking_improvement_percent": improvement,
        "recent_up_to_10_tracking_rmse_mean_m": (
            sum(tracking[-10:]) / len(tracking[-10:])
        ),
        "final_contact_ratio": contact[-1],
        "minimum_contact_ratio": min(contact),
        "final_inward_surface_distance_mean_m": inward_distance_mean[-1],
        "final_inward_surface_distance_max_m": inward_distance_max[-1],
        "maximum_inward_surface_distance_max_m": max(inward_distance_max),
        "total_trial_wall_time_s": sum(wall_time),
        "trial_metrics_csv": str(source),
    }


def _prepare_axes(title: str, ylabel: str):
    figure, axes = plt.subplots(figsize=(10.5, 6.0), constrained_layout=True)
    figure.patch.set_facecolor("#F7F8FA")
    axes.set_facecolor("#FFFFFF")
    axes.set_title(title, fontsize=16, fontweight="bold", pad=14)
    axes.set_xlabel("ILC trial", fontsize=11)
    axes.set_ylabel(ylabel, fontsize=11)
    axes.grid(True, color="#DDE2E7", linewidth=0.8, alpha=0.8)
    axes.spines[["top", "right"]].set_visible(False)
    return figure, axes


def _save_metric_plot(
    destination: Path,
    datasets: Mapping[str, Sequence[Mapping[str, str]]],
    *,
    field: str,
    title: str,
    ylabel: str,
) -> None:
    figure, axes = _prepare_axes(title, ylabel)
    for method in COMPARISON_METHODS:
        trials, values = _series(datasets[method.method], field)
        if method.method == "pid" and len(values) == 1:
            axes.axhline(
                values[0],
                label="PID (single execution baseline)",
                color=method.color,
                linewidth=2.2,
                linestyle="--",
            )
            continue
        axes.plot(
            trials,
            values,
            label=method.label,
            color=method.color,
            linewidth=2.2,
            marker="o" if len(trials) == 1 else None,
            markersize=6.0,
        )
    axes.legend(frameon=False, ncol=2, fontsize=9)
    figure.savefig(destination, dpi=180, facecolor=figure.get_facecolor())
    plt.close(figure)


def generate_comparison_report(
    batch_directory: Path, *, experiment_timestamp: str
) -> dict[str, Path]:
    """Create a summary and two per-trial plots; both distance axes use metres."""
    batch_directory = Path(batch_directory).expanduser().resolve()
    if not batch_directory.is_dir():
        raise FileNotFoundError(f"batch directory does not exist: {batch_directory}")
    experiment_timestamp = str(experiment_timestamp).strip()
    if (
        not experiment_timestamp
        or Path(experiment_timestamp).name != experiment_timestamp
    ):
        raise ValueError("experiment_timestamp must be one non-empty path component")

    datasets: dict[str, list[dict[str, str]]] = {}
    summary_rows = []
    for method in COMPARISON_METHODS:
        source = _trial_csv(batch_directory, method.method)
        rows = _read_trials(source)
        datasets[method.method] = rows
        summary_rows.append(_summary_row(method, rows, source))

    shapes = {str(row["shape"]) for row in summary_rows}
    if len(shapes) != 1:
        raise ValueError(f"comparison runs use different shapes: {sorted(shapes)}")
    shape = next(iter(shapes))

    report_directory = batch_directory / f"unit_experiment_{experiment_timestamp}"
    report_directory.mkdir(exist_ok=True)
    outputs = {
        "summary": report_directory / "comparison_summary.csv",
        "tracking_rmse": report_directory / "comparison_tracking_rmse.png",
        "gouge": report_directory / "comparison_gouge.png",
    }
    with outputs["summary"].open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary_rows)

    title_suffix = f" ({shape.capitalize()} Initialization)"
    _save_metric_plot(
        outputs["tracking_rmse"],
        datasets,
        field="tracking_rmse_m",
        title="Tracking RMSE" + title_suffix,
        ylabel="Tracking RMSE (m)",
    )
    _save_metric_plot(
        outputs["gouge"],
        datasets,
        field="paper_inward_surface_distance_max_m",
        title="Maximum Gouge Depth" + title_suffix,
        ylabel="Maximum gouge depth (m)",
    )
    # Re-exporting an older batch should leave only the current comparison plots.
    for obsolete in (
        "comparison_inward_surface_distance.png",
        "comparison_contact_ratio.png",
        "comparison_convergence.png",
    ):
        (report_directory / obsolete).unlink(missing_ok=True)
    return outputs
