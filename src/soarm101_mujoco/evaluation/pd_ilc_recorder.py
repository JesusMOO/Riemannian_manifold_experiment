"""Recording contract for the ambient-chordal PD-ILC baseline."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml


PD_ILC_SAMPLE_ARRAY_KEYS = (
    "trial_index",
    "knot_index",
    "desired_chart_uv",
    "desired_surface_xyz_m",
    "input_joint_position_rad",
    "analytical_fk_output_xyz_m",
    "mujoco_fk_output_xyz_m",
    "fk_backend_difference_m",
    "position_jacobian",
    "tracking_error_xyz_m",
    "tracking_error_norm_m",
    "implicit_constraint_residual",
    "surface_conformity_distance_m",
    "paper_inward_surface_distance_m",
    "output_is_on_manifold",
    "geometric_contact_active",
    "ambient_command_proxy_xyz_m",
    "next_ambient_command_target_xyz_m",
    "chordal_learning_error_xyz_m",
    "chordal_error_derivative_xyz_m_per_knot",
    "proportional_learning_term_xyz_m",
    "derivative_learning_term_xyz_m",
    "unsaturated_ambient_learning_signal_xyz_m",
    "ambient_learning_signal_xyz_m",
    "ambient_learning_signal_saturated",
    "joint_update_rad",
    "joint_update_saturated",
    "next_joint_position_rad",
    "joint_limit_clipped",
)


PD_ILC_TRIAL_COLUMNS = (
    "experiment_id",
    "run_id",
    "method",
    "seed",
    "initialization_case",
    "trial_index",
    "trial_status",
    "failure_reason",
    "sample_count",
    "command_update_between_trials",
    "tracking_rmse_m",
    "tracking_mae_m",
    "tracking_p95_m",
    "tracking_max_m",
    "surface_conformity_rmse_m",
    "surface_conformity_p95_m",
    "surface_conformity_max_m",
    "implicit_constraint_residual_mean_abs",
    "implicit_constraint_residual_max_abs",
    "manifold_membership_ratio",
    "geometric_contact_ratio",
    "paper_inward_surface_distance_mean_m",
    "paper_inward_surface_distance_p95_m",
    "paper_inward_surface_distance_max_m",
    "minimum_input_joint_limit_margin_rad",
    "minimum_next_joint_limit_margin_rad",
    "joint_limit_clipping_ratio",
    "maximum_fk_backend_difference_m",
    "mean_ambient_learning_signal_m",
    "maximum_ambient_learning_signal_m",
    "ambient_learning_signal_saturation_ratio",
    "mean_joint_update_rad",
    "maximum_joint_update_rad",
    "joint_update_saturation_ratio",
    "executed_endpoint_gap_m",
    "learning_gain_p",
    "learning_gain_d",
    "canonical_step",
    "jacobian_damping",
    "all_values_finite",
    "trial_wall_time_s",
)


def _safe_component(value: Any, name: str) -> str:
    text = str(value).strip()
    if not text or text in {".", ".."} or "/" in text or "\\" in text:
        raise ValueError(f"{name} is not a safe path component: {value!r}")
    return text


def _require_exact_keys(mapping: Mapping[str, Any], expected, label: str) -> None:
    actual = set(mapping)
    expected_set = set(expected)
    if actual != expected_set:
        raise ValueError(
            f"{label} schema mismatch; missing={sorted(expected_set - actual)}, "
            f"unknown={sorted(actual - expected_set)}"
        )


def _csv_value(value: Any) -> Any:
    if value is None:
        return "NaN"
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return "NaN"
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    return value


class PDILCRunRecorder:
    """Write one PD-ILC method/seed run with explicit learning signals."""

    def __init__(
        self,
        root_directory,
        *,
        experiment_id: str,
        run_id: str,
        seed: int,
        initialization_case: str,
        membership_tolerance: float,
    ):
        self.experiment_id = _safe_component(experiment_id, "experiment_id")
        self.run_id = _safe_component(run_id, "run_id")
        self.method = "pd_ilc"
        self.seed = int(seed)
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        self.initialization_case = _safe_component(
            initialization_case, "initialization_case"
        )
        self.membership_tolerance = float(membership_tolerance)
        if (
            not np.isfinite(self.membership_tolerance)
            or self.membership_tolerance <= 0.0
        ):
            raise ValueError("membership_tolerance must be positive and finite")
        self.output_directory = (
            Path(root_directory).expanduser().resolve()
            / self.experiment_id
            / self.method
            / self.initialization_case
            / f"seed_{self.seed:02d}"
        )
        self.output_directory.mkdir(parents=True, exist_ok=True)

    def write_manifest(self, manifest: Mapping[str, Any], *, overwrite=False) -> Path:
        required = {
            "experiment_id",
            "run_id",
            "method",
            "seed",
            "initialization_case",
            "paper_run_readiness",
            "experiment_semantics",
            "resolved_config_sha256",
            "source_revision",
            "dh_csv_sha256",
            "mjcf_sha256",
            "mesh_sha256",
            "desired_trajectory_sha256",
            "initial_joint_trajectory_sha256",
        }
        missing = sorted(required - set(manifest))
        if missing:
            raise ValueError(f"PD-ILC manifest missing keys: {missing}")
        identity = {
            "experiment_id": self.experiment_id,
            "run_id": self.run_id,
            "method": self.method,
            "seed": self.seed,
            "initialization_case": self.initialization_case,
        }
        for key, expected in identity.items():
            if manifest[key] != expected:
                raise ValueError(f"manifest {key} does not match recorder identity")
        readiness = manifest["paper_run_readiness"]
        if readiness != "ready":
            raise ValueError("paper_run_readiness must be ready")
        path = self.output_directory / "run_manifest.yaml"
        if path.exists() and not overwrite:
            raise FileExistsError(f"refusing to overwrite run manifest: {path}")
        path.write_text(
            yaml.safe_dump(dict(manifest), sort_keys=False), encoding="utf-8"
        )
        return path

    def write_initial_joint_trajectory(
        self, arrays: Mapping[str, Any], *, overwrite=False
    ) -> Path:
        expected = (
            "initial_joint_position_rad",
            "intended_initial_surface_xyz_m",
            "initial_fk_output_xyz_m",
            "initialization_ik_success",
            "initialization_ik_position_error_m",
            "initialization_ik_iterations",
            "post_retraction_constraint_residual",
        )
        _require_exact_keys(arrays, expected, "PD-ILC initial joint trajectory")
        converted = {key: np.asarray(value) for key, value in arrays.items()}
        shapes = {
            "initial_joint_position_rad": (200, 5),
            "intended_initial_surface_xyz_m": (200, 3),
            "initial_fk_output_xyz_m": (200, 3),
            "initialization_ik_success": (200,),
            "initialization_ik_position_error_m": (200,),
            "initialization_ik_iterations": (200,),
            "post_retraction_constraint_residual": (200,),
        }
        for key, shape in shapes.items():
            if converted[key].shape != shape:
                raise ValueError(f"{key} must have shape {shape}")
        if not np.all(np.asarray(converted["initialization_ik_success"], dtype=bool)):
            raise ValueError("all offline PD-ILC Q1 initialization solves must succeed")
        if np.max(np.abs(converted["post_retraction_constraint_residual"])) > (
            self.membership_tolerance
        ):
            raise ValueError("PD-ILC frozen Q1 does not satisfy the implicit manifold")
        path = self.output_directory / "initial_joint_trajectory.npz"
        if path.exists() and not overwrite:
            raise FileExistsError(f"refusing to overwrite Q1 artifact: {path}")
        np.savez_compressed(path, **converted)
        return path

    def write_sample_arrays(self, arrays: Mapping[str, Any], *, overwrite=False) -> Path:
        _require_exact_keys(arrays, PD_ILC_SAMPLE_ARRAY_KEYS, "PD-ILC sample arrays")
        converted = {key: np.asarray(value) for key, value in arrays.items()}
        lengths = {key: len(value) for key, value in converted.items()}
        if len(set(lengths.values())) != 1 or not next(iter(lengths.values())):
            raise ValueError(
                f"PD-ILC sample arrays have inconsistent lengths: {lengths}"
            )
        count = next(iter(lengths.values()))
        shapes = {
            "desired_chart_uv": (count, 2),
            "desired_surface_xyz_m": (count, 3),
            "input_joint_position_rad": (count, 5),
            "analytical_fk_output_xyz_m": (count, 3),
            "mujoco_fk_output_xyz_m": (count, 3),
            "position_jacobian": (count, 3, 5),
            "tracking_error_xyz_m": (count, 3),
            "ambient_command_proxy_xyz_m": (count, 3),
            "next_ambient_command_target_xyz_m": (count, 3),
            "chordal_learning_error_xyz_m": (count, 3),
            "chordal_error_derivative_xyz_m_per_knot": (count, 3),
            "proportional_learning_term_xyz_m": (count, 3),
            "derivative_learning_term_xyz_m": (count, 3),
            "unsaturated_ambient_learning_signal_xyz_m": (count, 3),
            "ambient_learning_signal_xyz_m": (count, 3),
            "joint_update_rad": (count, 5),
            "next_joint_position_rad": (count, 5),
        }
        for key, shape in shapes.items():
            if converted[key].shape != shape:
                raise ValueError(f"{key} must have shape {shape}")
        if not np.array_equal(
            np.asarray(converted["geometric_contact_active"], dtype=bool),
            np.asarray(converted["output_is_on_manifold"], dtype=bool),
        ):
            raise ValueError("PD-ILC geometric contact must equal manifold membership")
        path = self.output_directory / "sample_arrays.npz"
        if path.exists() and not overwrite:
            raise FileExistsError(f"refusing to overwrite PD-ILC samples: {path}")
        np.savez_compressed(path, **converted)
        return path

    def append_trial_metrics(self, metrics: Mapping[str, Any]) -> Path:
        unknown = sorted(set(metrics) - set(PD_ILC_TRIAL_COLUMNS))
        if unknown:
            raise ValueError(f"unknown PD-ILC metrics: {unknown}")
        row = {key: metrics.get(key) for key in PD_ILC_TRIAL_COLUMNS}
        row.update(
            {
                "experiment_id": self.experiment_id,
                "run_id": self.run_id,
                "method": self.method,
                "seed": self.seed,
                "initialization_case": self.initialization_case,
            }
        )
        trial_index = int(row["trial_index"])
        if not 1 <= trial_index <= 10:
            raise ValueError("trial_index must lie in [1, 10]")
        status = str(row["trial_status"])
        if status not in {"completed", "failed", "invalid"}:
            raise ValueError(f"unsupported PD-ILC trial_status: {status!r}")
        if status != "completed" and not str(row["failure_reason"] or "").strip():
            raise ValueError("failed/invalid PD-ILC trials require a reason")
        if status == "completed":
            non_numeric = {
                "experiment_id",
                "run_id",
                "method",
                "seed",
                "initialization_case",
                "trial_index",
                "trial_status",
                "failure_reason",
                "command_update_between_trials",
                "all_values_finite",
            }
            for key in set(PD_ILC_TRIAL_COLUMNS) - non_numeric:
                try:
                    number = float(row[key])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{key} must be finite") from exc
                if not np.isfinite(number):
                    raise ValueError(f"{key} must be finite")
            if int(row["sample_count"]) != 200:
                raise ValueError("completed PD-ILC trials require 200 knots")
            if not bool(row["command_update_between_trials"]):
                raise ValueError("PD-ILC must update commands between trials")
            if not bool(row["all_values_finite"]):
                raise ValueError("completed PD-ILC trial requires finite values")
            if not 0.0 <= float(row["geometric_contact_ratio"]) <= 1.0:
                raise ValueError("PD-ILC geometric contact ratio must lie in [0, 1]")
            if not np.isclose(
                float(row["geometric_contact_ratio"]),
                float(row["manifold_membership_ratio"]),
            ):
                raise ValueError("PD-ILC geometric contact and manifold ratios must agree")
        path = self.output_directory / "trial_metrics.csv"
        exists = path.exists()
        if exists:
            with path.open("r", encoding="utf-8", newline="") as stream:
                if any(
                    int(item["trial_index"]) == trial_index
                    for item in csv.DictReader(stream)
                ):
                    raise ValueError(f"trial {trial_index} is already recorded")
        with path.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=PD_ILC_TRIAL_COLUMNS)
            if not exists:
                writer.writeheader()
            writer.writerow({key: _csv_value(value) for key, value in row.items()})
        return path

    def write_seed_summary(self, summary: Mapping[str, Any], *, overwrite=False) -> Path:
        path = self.output_directory / "seed_summary.yaml"
        if path.exists() and not overwrite:
            raise FileExistsError(f"refusing to overwrite PD-ILC seed summary: {path}")
        path.write_text(
            yaml.safe_dump(dict(summary), sort_keys=False), encoding="utf-8"
        )
        return path


def read_pd_ilc_trials(path) -> list[dict[str, str]]:
    source = Path(path)
    with source.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != PD_ILC_TRIAL_COLUMNS:
            raise ValueError(f"unexpected PD-ILC trial schema: {source}")
        return list(reader)


def aggregate_pd_ilc_seed(
    rows: list[Mapping[str, Any]], *, expected_trial_count: int = 10
) -> dict[str, Any]:
    """Aggregate 200 knots -> trial -> seed for an across-trial method."""
    if not rows:
        raise ValueError("cannot aggregate an empty PD-ILC run")
    ordered = sorted(rows, key=lambda row: int(row["trial_index"]))
    expected = list(range(1, int(expected_trial_count) + 1))
    indices = [int(row["trial_index"]) for row in ordered]
    complete = indices == expected and all(
        row["trial_status"] == "completed" for row in ordered
    )
    result = {
        "experiment_id": ordered[0]["experiment_id"],
        "run_id": ordered[0]["run_id"],
        "method": "pd_ilc",
        "initialization_case": ordered[0]["initialization_case"],
        "seed": int(ordered[0]["seed"]),
        "method_semantics": "ambient_chordal_error_across_trial_learning",
        "seed_status": "complete" if complete else "failed_or_incomplete",
        "valid_trial_count": sum(row["trial_status"] == "completed" for row in ordered),
        "failed_trial_count": sum(row["trial_status"] == "failed" for row in ordered),
        "invalid_trial_count": sum(row["trial_status"] == "invalid" for row in ordered),
    }
    if not complete:
        return result

    def values(key: str) -> np.ndarray:
        return np.asarray([float(row[key]) for row in ordered], dtype=float)

    tracking = values("tracking_rmse_m")
    half = 0.5 * tracking[0]
    reached = np.flatnonzero(tracking <= half)
    tail = slice(-10, None)
    result.update(
        {
            "tail10_tracking_rmse_m": float(np.mean(tracking[tail])),
            "auc10_normalized_tracking_rmse": float(np.mean(tracking / tracking[0])),
            "k50": None if not len(reached) else int(reached[0] + 1),
            "k50_censored": not len(reached),
            "tail10_surface_conformity_rmse_m": float(
                np.mean(values("surface_conformity_rmse_m")[tail])
            ),
            "run_max_surface_conformity_m": float(
                np.max(values("surface_conformity_max_m"))
            ),
            "run_max_implicit_constraint_residual": float(
                np.max(values("implicit_constraint_residual_max_abs"))
            ),
            "tail10_geometric_contact_ratio": float(
                np.mean(values("geometric_contact_ratio")[tail])
            ),
            "final_geometric_contact_ratio": float(
                values("geometric_contact_ratio")[-1]
            ),
            "minimum_geometric_contact_ratio": float(
                np.min(values("geometric_contact_ratio"))
            ),
            "tail10_paper_inward_surface_distance_mean_m": float(
                np.mean(values("paper_inward_surface_distance_mean_m")[tail])
            ),
            "final_paper_inward_surface_distance_mean_m": float(
                values("paper_inward_surface_distance_mean_m")[-1]
            ),
            "final_paper_inward_surface_distance_p95_m": float(
                values("paper_inward_surface_distance_p95_m")[-1]
            ),
            "final_paper_inward_surface_distance_max_m": float(
                values("paper_inward_surface_distance_max_m")[-1]
            ),
            "run_max_paper_inward_surface_distance_m": float(
                np.max(values("paper_inward_surface_distance_max_m"))
            ),
            "final_loss_f_qk": None,
            "final_riemannian_gradient_norm": None,
            "total_run_wall_time_s": float(np.sum(values("trial_wall_time_s"))),
        }
    )
    return result
