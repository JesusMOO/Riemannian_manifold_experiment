"""Summarize inward/outward distances and plot each method across trials."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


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

SURFACE_DISTANCE_AXIS_LIMIT_M = 6.0e-3
SURFACE_DISTANCE_AXIS_EXPONENT = -3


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
    "maximum_inward_surface_distance_max_m",
    "maximum_outward_surface_distance_max_m",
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
        "sample_count",
        "tracking_rmse_m",
        "geometric_contact_ratio",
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


def _surface_distance_series(
    source: Path, completed: Sequence[Mapping[str, str]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-trial inward/outward maxima from signed raw-FK residuals."""
    sample_path = source.with_name("sample_arrays.npz")
    with np.load(sample_path, allow_pickle=False) as samples:
        trial = samples["trial_index"]
        residual = samples["implicit_constraint_residual"]
        distance = samples["surface_conformity_distance_m"]
    if trial.ndim != 1 or trial.shape != residual.shape or trial.shape != distance.shape:
        raise ValueError(f"surface sample shapes do not match in {sample_path}")
    trial_ids, inward, outward = [], [], []
    for row in sorted(completed, key=lambda item: int(item["trial_index"])):
        trial_id = int(row["trial_index"])
        mask = trial == trial_id
        count = np.count_nonzero(mask)
        if count == 0 or count != int(row["sample_count"]):
            raise ValueError(f"completed-trial samples are incomplete in {sample_path}")
        signed_residual, magnitude = residual[mask], distance[mask]
        if (
            not np.all(np.isfinite(signed_residual))
            or not np.all(np.isfinite(magnitude))
            or np.any(magnitude < 0.0)
        ):
            raise ValueError(
                f"surface samples must be finite and distances nonnegative in {sample_path}"
            )
        trial_ids.append(trial_id)
        inward.append(float(np.max(np.where(signed_residual < 0.0, magnitude, 0.0))))
        outward.append(float(np.max(np.where(signed_residual > 0.0, magnitude, 0.0))))
    if not trial_ids:
        raise ValueError(f"no completed trials in {source}")
    return np.asarray(trial_ids), np.asarray(inward), np.asarray(outward)


def _surface_distance_maxima(
    source: Path, completed: Sequence[Mapping[str, str]]
) -> tuple[float, float]:
    """Summarize the same per-trial distances used in the directional bar plots."""
    _, inward, outward = _surface_distance_series(source, completed)
    return float(np.max(inward)), float(np.max(outward))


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
    inward_max, outward_max = _surface_distance_maxima(source, completed)
    wall_time = _finite_values(completed, "trial_wall_time_s")
    if not all((tracking, contact)):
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
        "maximum_inward_surface_distance_max_m": inward_max,
        "maximum_outward_surface_distance_max_m": outward_max,
        "total_trial_wall_time_s": sum(wall_time),
        "trial_metrics_csv": str(source),
    }


# Match example/0.png, 1.png, 3.png, and 4.png without changing the
# independent directional surface-distance chart style.
REFERENCE_PLOT_STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 8,
    "font.weight": "bold",
    "axes.labelweight": "bold",
    "axes.linewidth": 0.8,
    "mathtext.fontset": "stix",
}
REFERENCE_COLORS = ("#1E90FF", "#FF0000", "#228B22", "#00BFE8")


def _save_metric_plot(
    destination: Path,
    datasets: Mapping[str, Sequence[Mapping[str, str]]],
    *,
    field: str,
    title: str,
    ylabel: str,
    logarithmic: bool = False,
    radam_only: bool = False,
) -> None:
    """Plot recorded trial values using the supplied example figures' style."""
    with plt.rc_context(REFERENCE_PLOT_STYLE):
        figure = plt.figure(figsize=(1570 / 300, 1002 / 300), facecolor="white")
        axes = figure.add_axes((0.13, 0.14, 0.845, 0.65))
        axes.set_facecolor("white")
        axes.set_axisbelow(True)
        axes.grid(True, which="major", color="#D3D3D3", linewidth=0.5)
        axes.set_xlabel("ILC Trial", fontsize=10, labelpad=6)
        axes.set_ylabel(ylabel, fontsize=10, labelpad=6)
        axes.tick_params(labelsize=8, width=0.6, length=3, pad=2)
        all_trials = []
        methods = COMPARISON_METHODS[:1] if radam_only else COMPARISON_METHODS
        for method, color in zip(methods, REFERENCE_COLORS):
            completed = [row for row in datasets[method.method]
                         if row["trial_status"] == "completed"]
            trials, values = _series(completed, field)
            if not values or len(values) != len(completed):
                raise ValueError(f"missing or nonfinite {field} for {method.method}")
            if logarithmic and any(value <= 0 for value in values):
                raise ValueError(f"logarithmic {field} requires positive values")
            all_trials.extend(trials)
            if method.method == "pid" and len(values) == 1:
                axes.axhline(values[0], label="PID", color=color,
                             linewidth=1.2, linestyle=(0, (6, 4)))
            else:
                axes.plot(trials, values, label=method.label, color=color,
                          linewidth=1.2, marker="o", markersize=1.5,
                          markeredgewidth=0)
        first, last = min(all_trials), max(all_trials)
        axes.set_xticks(sorted(set(all_trials)))
        axes.set_xlim(first - 0.08, last + 0.08 if last > first else first + 0.5)
        if logarithmic:
            from matplotlib.ticker import LogLocator, NullFormatter

            axes.set_yscale("log")
            axes.yaxis.set_minor_locator(LogLocator(base=10, subs=(2, 5)))
            axes.yaxis.set_minor_formatter(NullFormatter())
            axes.grid(True, which="minor", axis="y", color="#D3D3D3", linewidth=0.5)
        elif radam_only:
            axes.ticklabel_format(axis="y", style="sci", scilimits=(0, 0),
                                  useMathText=True, useOffset=False)
        else:
            from matplotlib.ticker import FormatStrFormatter

            axes.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        figure.text(0.5525, 0.93 if radam_only else 0.975, title,
                    ha="center", va="top", fontsize=14, fontweight="bold")
        if not radam_only:
            axes.legend(frameon=False, ncol=2, fontsize=7.5,
                        loc="lower center", bbox_to_anchor=(0.5, 1.035),
                        borderaxespad=0, columnspacing=1.8, handlelength=2.5)
        try:
            figure.savefig(destination, dpi=300, facecolor="white")
        finally:
            plt.close(figure)


def _save_surface_distance_plot(
    destination: Path,
    method: ComparisonMethod,
    source: Path,
    rows: Sequence[Mapping[str, str]],
    *,
    shape: str,
) -> None:
    """Draw outward maxima above zero and inward maxima below zero for each trial."""
    completed = [row for row in rows if row["trial_status"] == "completed"]
    trials, inward, outward = _surface_distance_series(source, completed)
    peak = float(max(np.max(inward), np.max(outward)))
    if peak > SURFACE_DISTANCE_AXIS_LIMIT_M:
        raise ValueError(
            f"surface distance {peak:.6g} m exceeds the shared plot limit "
            f"{SURFACE_DISTANCE_AXIS_LIMIT_M:.6g} m; increase "
            "SURFACE_DISTANCE_AXIS_LIMIT_M for all algorithms before exporting"
        )
    with plt.rc_context({
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "axes.linewidth": 1.2,
    }):
        figure, axes = plt.subplots(figsize=(9.0, 5.6))
        figure.patch.set_facecolor("white")
        axes.set_facecolor("white")
        axes.set_axisbelow(True)
        axes.grid(axis="y", color="#DDE2E7", linewidth=0.7)
        axes.bar(
            trials, outward, width=0.58, color="#3775BA", edgecolor="#272727",
            linewidth=0.8, label="Outward max (+)", zorder=3,
        )
        axes.bar(
            trials, -inward, width=0.58, color="#E9A6A1", edgecolor="#272727",
            linewidth=0.8, hatch="///", label="Inward max (-)", zorder=3,
        )
        axes.axhline(0.0, color="#272727", linewidth=1.4, zorder=4)
        axes.set_ylim(-SURFACE_DISTANCE_AXIS_LIMIT_M, SURFACE_DISTANCE_AXIS_LIMIT_M)
        axes.set_yticks(np.linspace(-SURFACE_DISTANCE_AXIS_LIMIT_M, SURFACE_DISTANCE_AXIS_LIMIT_M, 7))
        axes.set_xlim(float(trials.min()) - 0.7, float(trials.max()) + 0.7)
        axes.set_xticks(trials)
        axes.set_xlabel("Trial")
        axes.set_ylabel("Surface distance (m)\nInward (-) / Outward (+)")
        axes.ticklabel_format(
            axis="y", style="sci",
            scilimits=(SURFACE_DISTANCE_AXIS_EXPONENT, SURFACE_DISTANCE_AXIS_EXPONENT),
            useMathText=True, useOffset=False,
        )
        axes.spines[["top", "right"]].set_visible(False)
        axes.set_title(
            f"{method.label}\n{shape.capitalize()} initialization",
            fontsize=15, pad=48,
        )
        axes.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2)
        figure.text(
            0.5, 0.025,
            f"Run max: outward {np.max(outward):.3e} m  |  inward {np.max(inward):.3e} m"
            "\nPer-trial maxima; shared vertical scale across all algorithms.",
            ha="center", va="bottom", fontsize=10, color="#4D4D4D",
        )
        figure.tight_layout(pad=1.5, rect=(0.0, 0.12, 1.0, 1.0))
        figure.savefig(destination, dpi=300, facecolor="white")
        plt.close(figure)


def generate_experiment_surface_plot(output_directory: Path) -> dict[str, Path]:
    """Export a single experiment's directional chart after its arrays are saved."""
    output_directory = Path(output_directory).expanduser().resolve()
    source = output_directory / "trial_metrics.csv"
    rows = _read_trials(source)
    completed = [row for row in rows if row["trial_status"] == "completed"]
    if not completed:
        return {}
    methods = {row["method"] for row in completed}
    shapes = {row["initialization_case"] for row in completed}
    if len(methods) != 1 or len(shapes) != 1:
        raise ValueError(f"single experiment has mixed methods or initializations: {source}")
    method_name = next(iter(methods))
    method = next((item for item in COMPARISON_METHODS if item.method == method_name), None)
    if method is None:
        raise ValueError(f"unsupported experiment method: {method_name}")
    destination = output_directory / f"surface_deviation_{method.method}.png"
    _save_surface_distance_plot(destination, method, source, rows, shape=next(iter(shapes)))
    return {"png": destination}


def generate_comparison_report(
    batch_directory: Path, *, experiment_timestamp: str
) -> dict[str, Path]:
    """Create a summary, four convergence plots, and four directional bar plots."""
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
        "tracking_rmse_log": report_directory / "comparison_tracking_rmse_log.png",
        "riemannian_gradient_norm": report_directory / "riemannian_gradient_norm.png",
        "loss": report_directory / "loss.png",
    }
    with outputs["summary"].open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary_rows)

    for key, field, title, ylabel, logarithmic, radam_only in (
        ("riemannian_gradient_norm", "global_riemannian_gradient_norm",
         "Riemannian Gradient Norm", "Riemannian Gradient Norm", False, True),
        ("loss", "loss_f_qk", "Loss", "Loss", False, True),
        ("tracking_rmse", "tracking_rmse_m", "Tracking RMSE",
         "Tracking RMSE (m)", False, False),
        ("tracking_rmse_log", "tracking_rmse_m", "Tracking RMSE",
         "Tracking RMSE (m)", True, False),
    ):
        _save_metric_plot(outputs[key], datasets, field=field, title=title,
                          ylabel=ylabel, logarithmic=logarithmic,
                          radam_only=radam_only)
    for method in COMPARISON_METHODS:
        key = f"surface_deviation_{method.method}"
        destination = report_directory / f"{key}.png"
        _save_surface_distance_plot(
            destination,
            method,
            _trial_csv(batch_directory, method.method),
            datasets[method.method],
            shape=shape,
        )
        outputs[key] = destination
    # Re-exporting an older batch should leave only the current comparison plots.
    for obsolete in (
        "comparison_gouge.png",
        "comparison_inward_surface_distance.png",
        "comparison_contact_ratio.png",
        "comparison_convergence.png",
    ):
        (report_directory / obsolete).unlink(missing_ok=True)
    return outputs
