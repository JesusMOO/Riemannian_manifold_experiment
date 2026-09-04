"""Recording contract for the 200-knot implicit-joint-manifold experiment."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml


JOINT_MANIFOLD_SAMPLE_ARRAY_KEYS = (
    "trial_index",
    "knot_index",
    "desired_chart_uv",
    "desired_surface_xyz_m",
    "input_joint_position_rad",
    "analytical_fk_output_xyz_m",
    "mujoco_fk_output_xyz_m",
    "fk_backend_difference_m",
    "position_jacobian",
    "output_chart_uv",
    "desired_metric_tensor_G",
    "chart_tracking_error_uv",
    "chart_tracking_distance_m",
    "chart_gradient_covector",
    "chart_to_joint_jacobian",
    "pullback_metric_H",
    "tracking_error_xyz_m",
    "tracking_error_norm_m",
    "implicit_constraint_residual",
    "surface_conformity_distance_m",
    "paper_inward_surface_distance_m",
    "joint_manifold_normal",
    "euclidean_gradient",
    "riemannian_gradient",
    "output_is_on_manifold",
    "geometric_contact_active",
)


JOINT_MANIFOLD_OPTIMIZER_ARRAY_KEYS = (
    "trial_index",
    "input_joint_trajectory_rad",
    "next_joint_trajectory_rad",
    "loss_f_qk",
    "tracking_loss",
    "smoothness_loss",
    "accepted_loss_f_qk_plus_1",
    "accepted_tracking_loss",
    "accepted_smoothness_loss",
    "loss_decrease",
    "eta_k",
    "beta_k",
    "theta_k",
    "epsilon",
    "transported_momentum",
    "first_moment_tangent",
    "block_scalar_second_moment",
    "unfiltered_tangent_step",
    "q_filtered_tangent_step",
    "q_filter_correction_norm",
    "error_relative_step_scale",
    "error_limited_knot_count",
    "effective_tangent_step",
    "effective_tangent_step_norm",
    "primary_retraction_iterations_per_knot",
    "endpoint_closure_retraction_iterations_per_knot",
    "retraction_iterations_per_knot",
    "retraction_correction_norm_rad",
    "retraction_implicit_residual",
    "retraction_step_scale",
    "line_search_steps",
    "directional_derivative",
    "descent_cosine",
    "momentum_restarted",
    "maximum_transport_norm_error",
)


JOINT_MANIFOLD_TRIAL_COLUMNS = (
    "experiment_id",
    "run_id",
    "method",
    "seed",
    "initialization_case",
    "trial_index",
    "trial_status",
    "failure_reason",
    "sample_count",
    "loss_f_qk",
    "tracking_loss",
    "smoothness_loss",
    "accepted_loss_f_qk_plus_1",
    "loss_decrease",
    "tracking_rmse_m",
    "tracking_mae_m",
    "tracking_p95_m",
    "tracking_max_m",
    "trajectory_increment_error_rmse_m",
    "trajectory_second_difference_error_max_m",
    "trajectory_segment_length_cv",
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
    "minimum_joint_limit_margin_rad",
    "joint_limit_violation",
    "maximum_fk_backend_difference_m",
    "global_euclidean_gradient_norm",
    "global_riemannian_gradient_norm",
    "global_update_norm",
    "eta_k",
    "beta_k",
    "theta_k",
    "epsilon",
    "retraction_success",
    "retraction_failure_count",
    "maximum_primary_retraction_iterations",
    "maximum_endpoint_closure_retraction_iterations",
    "maximum_retraction_iterations",
    "maximum_retraction_correction_norm_rad",
    "retraction_step_scale",
    "line_search_steps",
    "directional_derivative",
    "descent_cosine",
    "momentum_restarted",
    "error_limited_knot_count",
    "maximum_retraction_residual_abs",
    "minimum_joint_manifold_normal_norm",
    "maximum_transport_norm_error",
    "all_values_finite",
    "trial_wall_time_s",
)


def _safe_component(value: Any, name: str) -> str:
    text = str(value).strip()
    if not text or text in {".", ".."} or "/" in text or "\\" in text:
        raise ValueError(f"{name} is not a safe path component: {value!r}")
    return text


def _array(value: Any, name: str) -> np.ndarray:
    result = np.asarray(value)
    if result.dtype == object:
        raise ValueError(f"{name} must not require pickle/object storage")
    return result


def _require_exact_keys(mapping: Mapping[str, Any], expected, label: str) -> None:
    actual = set(mapping)
    expected_set = set(expected)
    if actual != expected_set:
        missing = sorted(expected_set - actual)
        unknown = sorted(actual - expected_set)
        raise ValueError(
            f"{label} schema mismatch; missing={missing}, unknown={unknown}"
        )


def _csv_value(value: Any) -> Any:
    if value is None:
        return "NaN"
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return "NaN"
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    return value


def _finite(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


class JointManifoldRunRecorder:
    """Write one method/seed run without old IK/contact/projection fields."""

    def __init__(
        self,
        root_directory,
        *,
        experiment_id: str,
        run_id: str,
        method: str,
        seed: int,
        initialization_case: str,
        membership_tolerance: float,
    ):
        self.experiment_id = _safe_component(experiment_id, "experiment_id")
        self.run_id = _safe_component(run_id, "run_id")
        self.method = str(method)
        if self.method != "radam_ilc":
            raise ValueError("joint-manifold recorder currently requires radam_ilc")
        self.seed = int(seed)
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        self.initialization_case = _safe_component(
            initialization_case, "initialization_case"
        )
        self.membership_tolerance = float(membership_tolerance)
        if self.membership_tolerance <= 0.0 or not np.isfinite(
            self.membership_tolerance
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
            raise ValueError(f"joint-manifold manifest missing keys: {missing}")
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
        _require_exact_keys(arrays, expected, "initial joint trajectory")
        converted = {key: _array(value, key) for key, value in arrays.items()}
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
            raise ValueError("all offline Q1 initialization solves must succeed")
        if np.max(np.abs(converted["post_retraction_constraint_residual"])) > (
            self.membership_tolerance
        ):
            raise ValueError("frozen Q1 does not satisfy the implicit joint manifold")
        path = self.output_directory / "initial_joint_trajectory.npz"
        if path.exists() and not overwrite:
            raise FileExistsError(f"refusing to overwrite Q1 artifact: {path}")
        np.savez_compressed(path, **converted)
        return path

    def write_sample_arrays(
        self, arrays: Mapping[str, Any], *, overwrite=False
    ) -> Path:
        _require_exact_keys(
            arrays, JOINT_MANIFOLD_SAMPLE_ARRAY_KEYS, "joint-manifold sample arrays"
        )
        converted = {key: _array(value, key) for key, value in arrays.items()}
        lengths = {key: len(value) for key, value in converted.items()}
        if len(set(lengths.values())) != 1 or not next(iter(lengths.values())):
            raise ValueError(f"sample arrays have inconsistent lengths: {lengths}")
        count = next(iter(lengths.values()))
        shapes = {
            "desired_chart_uv": (count, 2),
            "desired_surface_xyz_m": (count, 3),
            "input_joint_position_rad": (count, 5),
            "analytical_fk_output_xyz_m": (count, 3),
            "mujoco_fk_output_xyz_m": (count, 3),
            "position_jacobian": (count, 3, 5),
            "output_chart_uv": (count, 2),
            "desired_metric_tensor_G": (count, 2, 2),
            "chart_tracking_error_uv": (count, 2),
            "chart_gradient_covector": (count, 2),
            "chart_to_joint_jacobian": (count, 2, 5),
            "pullback_metric_H": (count, 5, 5),
            "tracking_error_xyz_m": (count, 3),
            "joint_manifold_normal": (count, 5),
            "euclidean_gradient": (count, 5),
            "riemannian_gradient": (count, 5),
        }
        for key, shape in shapes.items():
            if converted[key].shape != shape:
                raise ValueError(f"{key} must have shape {shape}")
        if not np.array_equal(
            np.asarray(converted["geometric_contact_active"], dtype=bool),
            np.asarray(converted["output_is_on_manifold"], dtype=bool),
        ):
            raise ValueError("RAdam geometric contact must equal manifold membership")
        path = self.output_directory / "sample_arrays.npz"
        if path.exists() and not overwrite:
            raise FileExistsError(f"refusing to overwrite sample arrays: {path}")
        np.savez_compressed(path, **converted)
        return path

    def write_optimizer_arrays(
        self, arrays: Mapping[str, Any], *, overwrite=False
    ) -> Path:
        _require_exact_keys(
            arrays,
            JOINT_MANIFOLD_OPTIMIZER_ARRAY_KEYS,
            "joint-manifold optimizer arrays",
        )
        converted = {key: _array(value, key) for key, value in arrays.items()}
        lengths = {key: len(value) for key, value in converted.items()}
        if len(set(lengths.values())) != 1 or not next(iter(lengths.values())):
            raise ValueError(f"optimizer arrays have inconsistent lengths: {lengths}")
        count = next(iter(lengths.values()))
        shapes = {
            "input_joint_trajectory_rad": (count, 200, 5),
            "next_joint_trajectory_rad": (count, 200, 5),
            "transported_momentum": (count, 200, 5),
            "first_moment_tangent": (count, 200, 5),
            "block_scalar_second_moment": (count, 200),
            "unfiltered_tangent_step": (count, 200, 5),
            "q_filtered_tangent_step": (count, 200, 5),
            "q_filter_correction_norm": (count, 200),
            "error_relative_step_scale": (count, 200),
            "effective_tangent_step": (count, 200, 5),
            "effective_tangent_step_norm": (count, 200),
            "primary_retraction_iterations_per_knot": (count, 200),
            "endpoint_closure_retraction_iterations_per_knot": (count, 200),
            "retraction_iterations_per_knot": (count, 200),
            "retraction_correction_norm_rad": (count, 200),
            "retraction_implicit_residual": (count, 200),
        }
        for key, shape in shapes.items():
            if converted[key].shape != shape:
                raise ValueError(f"{key} must have shape {shape}")
        primary_iterations = np.asarray(
            converted["primary_retraction_iterations_per_knot"], dtype=int
        )
        closure_iterations = np.asarray(
            converted["endpoint_closure_retraction_iterations_per_knot"], dtype=int
        )
        total_iterations = np.asarray(
            converted["retraction_iterations_per_knot"], dtype=int
        )
        if np.any(primary_iterations < 0) or np.any(closure_iterations < 0):
            raise ValueError("retraction iteration counts must be non-negative")
        if not np.array_equal(
            total_iterations, primary_iterations + closure_iterations
        ):
            raise ValueError(
                "total retraction iterations must equal primary plus endpoint closure"
            )
        correction_norm = np.asarray(
            converted["retraction_correction_norm_rad"], dtype=float
        )
        if not np.all(np.isfinite(correction_norm)) or np.any(correction_norm < 0.0):
            raise ValueError(
                "retraction correction norms must be finite and non-negative"
            )
        q_filter_correction = np.asarray(
            converted["q_filter_correction_norm"], dtype=float
        )
        error_scale = np.asarray(converted["error_relative_step_scale"], dtype=float)
        limited_count = np.asarray(converted["error_limited_knot_count"], dtype=int)
        if not np.all(np.isfinite(q_filter_correction)) or np.any(
            q_filter_correction < 0.0
        ):
            raise ValueError(
                "Q-filter correction norms must be finite and non-negative"
            )
        if (
            not np.all(np.isfinite(error_scale))
            or np.any(error_scale < 0.0)
            or np.any(error_scale > 1.0 + 1.0e-12)
        ):
            raise ValueError("error-relative step scales must lie in [0, 1]")
        expected_limited = np.count_nonzero(error_scale < 1.0 - 1.0e-12, axis=1)
        if not np.array_equal(limited_count, expected_limited):
            raise ValueError(
                "error_limited_knot_count must match error-relative step scales"
            )
        path = self.output_directory / "optimizer_state_arrays.npz"
        if path.exists() and not overwrite:
            raise FileExistsError(f"refusing to overwrite optimizer arrays: {path}")
        np.savez_compressed(path, **converted)
        return path

    def append_trial_metrics(self, metrics: Mapping[str, Any]) -> Path:
        unknown = sorted(set(metrics) - set(JOINT_MANIFOLD_TRIAL_COLUMNS))
        if unknown:
            raise ValueError(f"unknown joint-manifold metrics: {unknown}")
        row = {key: metrics.get(key) for key in JOINT_MANIFOLD_TRIAL_COLUMNS}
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
            raise ValueError(f"unsupported trial_status: {status!r}")
        if status != "completed" and not str(row["failure_reason"] or "").strip():
            raise ValueError("failed/invalid trials require a reason")
        if status == "completed":
            numeric = set(JOINT_MANIFOLD_TRIAL_COLUMNS) - {
                "experiment_id",
                "run_id",
                "method",
                "seed",
                "initialization_case",
                "trial_index",
                "trial_status",
                "failure_reason",
                "joint_limit_violation",
                "retraction_success",
                "momentum_restarted",
                "all_values_finite",
            }
            for key in numeric:
                _finite(row[key], key)
            if int(row["sample_count"]) != 200:
                raise ValueError("completed trials require exactly 200 knots")
            if bool(row["joint_limit_violation"]):
                raise ValueError("completed trial violates a joint limit")
            if not bool(row["retraction_success"]):
                raise ValueError("completed trial requires successful retraction")
            if not bool(row["all_values_finite"]):
                raise ValueError("completed trial requires finite values")
            if int(row["retraction_failure_count"]) != 0:
                raise ValueError("retraction failure must mark the trial invalid")
            primary_max = int(row["maximum_primary_retraction_iterations"])
            closure_max = int(row["maximum_endpoint_closure_retraction_iterations"])
            total_max = int(row["maximum_retraction_iterations"])
            if min(primary_max, closure_max, total_max) < 0:
                raise ValueError("maximum retraction iterations must be non-negative")
            if total_max < max(primary_max, closure_max):
                raise ValueError(
                    "total maximum retraction iterations cannot be smaller than a phase"
                )
            if float(row["maximum_retraction_correction_norm_rad"]) < 0.0:
                raise ValueError(
                    "maximum retraction correction norm must be non-negative"
                )
            if not np.isclose(float(row["manifold_membership_ratio"]), 1.0):
                raise ValueError(
                    "RAdam raw FK output must have 100% manifold membership"
                )
            if not np.isclose(float(row["geometric_contact_ratio"]), 1.0):
                raise ValueError("RAdam must have 100% geometric contact ratio")
            if not np.isclose(
                float(row["geometric_contact_ratio"]),
                float(row["manifold_membership_ratio"]),
            ):
                raise ValueError("geometric contact and manifold ratios must agree")
            if float(row["implicit_constraint_residual_max_abs"]) > (
                self.membership_tolerance
            ):
                raise ValueError("raw FK output violates the strict manifold tolerance")

        path = self.output_directory / "trial_metrics.csv"
        exists = path.exists()
        if exists:
            with path.open("r", encoding="utf-8", newline="") as stream:
                for existing in csv.DictReader(stream):
                    if int(existing["trial_index"]) == trial_index:
                        raise ValueError(f"trial {trial_index} is already recorded")
        with path.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=JOINT_MANIFOLD_TRIAL_COLUMNS)
            if not exists:
                writer.writeheader()
            writer.writerow({key: _csv_value(value) for key, value in row.items()})
        return path

    def write_seed_summary(
        self, summary: Mapping[str, Any], *, overwrite=False
    ) -> Path:
        path = self.output_directory / "seed_summary.yaml"
        if path.exists() and not overwrite:
            raise FileExistsError(f"refusing to overwrite seed summary: {path}")
        path.write_text(
            yaml.safe_dump(dict(summary), sort_keys=False), encoding="utf-8"
        )
        return path


def read_joint_manifold_trials(path) -> list[dict[str, str]]:
    source = Path(path)
    with source.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != JOINT_MANIFOLD_TRIAL_COLUMNS:
            raise ValueError(f"unexpected joint-manifold trial schema: {source}")
        return list(reader)


def aggregate_joint_manifold_seed(
    rows: list[Mapping[str, Any]], *, expected_trial_count: int = 10
) -> dict[str, Any]:
    """Aggregate trial -> seed without treating 200 knots as observations."""
    if not rows:
        raise ValueError("cannot aggregate an empty joint-manifold run")
    ordered = sorted(rows, key=lambda row: int(row["trial_index"]))
    expected = list(range(1, int(expected_trial_count) + 1))
    indices = [int(row["trial_index"]) for row in ordered]
    complete = indices == expected and all(
        row["trial_status"] == "completed" for row in ordered
    )
    base = {
        "experiment_id": ordered[0]["experiment_id"],
        "run_id": ordered[0]["run_id"],
        "method": ordered[0]["method"],
        "seed": int(ordered[0]["seed"]),
        "initialization_case": ordered[0]["initialization_case"],
        "seed_status": "complete" if complete else "failed_or_incomplete",
        "valid_trial_count": sum(row["trial_status"] == "completed" for row in ordered),
        "failed_trial_count": sum(row["trial_status"] == "failed" for row in ordered),
        "invalid_trial_count": sum(row["trial_status"] == "invalid" for row in ordered),
    }
    if not complete:
        return base

    def values(key: str) -> np.ndarray:
        return np.asarray([float(row[key]) for row in ordered], dtype=float)

    tracking = values("tracking_rmse_m")
    half = 0.5 * tracking[0]
    reached = np.flatnonzero(tracking <= half)
    tail = slice(-10, None)
    base.update(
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
            "final_loss_f_qk": float(values("loss_f_qk")[-1]),
            "final_riemannian_gradient_norm": float(
                values("global_riemannian_gradient_norm")[-1]
            ),
            "final_trajectory_increment_error_rmse_m": float(
                values("trajectory_increment_error_rmse_m")[-1]
            ),
            "final_trajectory_second_difference_error_max_m": float(
                values("trajectory_second_difference_error_max_m")[-1]
            ),
            "maximum_trajectory_second_difference_error_m": float(
                np.max(values("trajectory_second_difference_error_max_m"))
            ),
            "total_run_wall_time_s": float(np.sum(values("trial_wall_time_s"))),
        }
    )
    return base
