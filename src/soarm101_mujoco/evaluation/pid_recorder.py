"""Recording contract for the single-execution PID baseline."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml


PID_SAMPLE_ARRAY_KEYS = (
    "trial_index",
    "knot_index",
    "desired_chart_uv",
    "desired_surface_xyz_m",
    "nominal_joint_position_rad",
    "nominal_joint_increment_rad",
    "pre_feedback_joint_position_rad",
    "measured_pre_feedback_mujoco_fk_xyz_m",
    "feedback_error_xyz_m",
    "proportional_term_xyz_m",
    "integral_state_xyz_m_knot",
    "integral_term_xyz_m",
    "derivative_state_xyz_m_per_knot",
    "derivative_term_xyz_m",
    "unsaturated_feedback_xyz_m",
    "feedback_correction_xyz_m",
    "feedback_saturated",
    "joint_correction_rad",
    "joint_correction_saturated",
    "commanded_joint_position_rad",
    "measured_post_feedback_mujoco_fk_xyz_m",
    "pre_feedback_joint_limit_clipped",
    "joint_limit_clipped",
    "analytical_fk_output_xyz_m",
    "mujoco_fk_output_xyz_m",
    "online_measurement_replay_difference_m",
    "fk_backend_difference_m",
    "tracking_error_xyz_m",
    "tracking_error_norm_m",
    "implicit_constraint_residual",
    "surface_conformity_distance_m",
    "paper_inward_surface_distance_m",
    "output_is_on_manifold",
    "geometric_contact_active",
)


PID_TRIAL_COLUMNS = (
    "experiment_id",
    "run_id",
    "method",
    "seed",
    "initialization_case",
    "trial_index",
    "trial_status",
    "failure_reason",
    "sample_count",
    "trial_domain_learning_enabled",
    "pid_state_initialized_before_execution",
    "pre_feedback_measurement_count",
    "post_feedback_measurement_count",
    "prefeedback_tracking_rmse_m",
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
    "minimum_joint_limit_margin_rad",
    "pre_feedback_joint_limit_clipping_ratio",
    "joint_limit_clipping_ratio",
    "maximum_online_measurement_replay_difference_m",
    "maximum_fk_backend_difference_m",
    "mean_feedback_correction_m",
    "maximum_feedback_correction_m",
    "feedback_saturation_ratio",
    "mean_joint_correction_rad",
    "maximum_joint_correction_rad",
    "joint_correction_saturation_ratio",
    "executed_endpoint_gap_m",
    "kp",
    "ki",
    "kd",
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
            f"{label} schema mismatch; "
            f"missing={sorted(expected_set - actual)}, "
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


class PIDRunRecorder:
    """Write one PID method/seed run without optimizer or learning fields."""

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
        self.method = "pid"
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
            raise ValueError(f"PID manifest missing keys: {missing}")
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
        _require_exact_keys(arrays, expected, "PID initial joint trajectory")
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
            raise ValueError("all offline PID Q1 initialization solves must succeed")
        if np.max(np.abs(converted["post_retraction_constraint_residual"])) > (
            self.membership_tolerance
        ):
            raise ValueError("PID frozen Q1 does not satisfy the implicit manifold")
        path = self.output_directory / "initial_joint_trajectory.npz"
        if path.exists() and not overwrite:
            raise FileExistsError(f"refusing to overwrite Q1 artifact: {path}")
        np.savez_compressed(path, **converted)
        return path

    def write_sample_arrays(self, arrays: Mapping[str, Any], *, overwrite=False) -> Path:
        _require_exact_keys(arrays, PID_SAMPLE_ARRAY_KEYS, "PID sample arrays")
        converted = {key: np.asarray(value) for key, value in arrays.items()}
        lengths = {key: len(value) for key, value in converted.items()}
        if len(set(lengths.values())) != 1 or not next(iter(lengths.values())):
            raise ValueError(f"PID sample arrays have inconsistent lengths: {lengths}")
        count = next(iter(lengths.values()))
        shapes = {
            "desired_chart_uv": (count, 2),
            "desired_surface_xyz_m": (count, 3),
            "nominal_joint_position_rad": (count, 5),
            "nominal_joint_increment_rad": (count, 5),
            "pre_feedback_joint_position_rad": (count, 5),
            "measured_pre_feedback_mujoco_fk_xyz_m": (count, 3),
            "feedback_error_xyz_m": (count, 3),
            "proportional_term_xyz_m": (count, 3),
            "integral_state_xyz_m_knot": (count, 3),
            "integral_term_xyz_m": (count, 3),
            "derivative_state_xyz_m_per_knot": (count, 3),
            "derivative_term_xyz_m": (count, 3),
            "unsaturated_feedback_xyz_m": (count, 3),
            "feedback_correction_xyz_m": (count, 3),
            "joint_correction_rad": (count, 5),
            "commanded_joint_position_rad": (count, 5),
            "measured_post_feedback_mujoco_fk_xyz_m": (count, 3),
            "analytical_fk_output_xyz_m": (count, 3),
            "mujoco_fk_output_xyz_m": (count, 3),
            "tracking_error_xyz_m": (count, 3),
        }
        for key, shape in shapes.items():
            if converted[key].shape != shape:
                raise ValueError(f"{key} must have shape {shape}")
        if not np.allclose(
            converted["feedback_error_xyz_m"],
            converted["desired_surface_xyz_m"]
            - converted["measured_pre_feedback_mujoco_fk_xyz_m"],
            rtol=0.0,
            atol=1.0e-12,
        ):
            raise ValueError("PID feedback error must use the online pre-feedback output")
        if not np.allclose(
            converted["mujoco_fk_output_xyz_m"],
            converted["measured_post_feedback_mujoco_fk_xyz_m"],
            rtol=0.0,
            atol=2.0e-9,
        ):
            raise ValueError("PID saved output must reproduce its online measurement")
        nominal = converted["nominal_joint_position_rad"]
        expected_increment = np.zeros_like(nominal)
        expected_increment[1:] = nominal[1:] - nominal[:-1]
        if not np.allclose(
            converted["nominal_joint_increment_rad"],
            expected_increment,
            rtol=0.0,
            atol=1.0e-12,
        ):
            raise ValueError("PID nominal joint increments are inconsistent")
        unclipped = ~np.asarray(
            converted["pre_feedback_joint_limit_clipped"], dtype=bool
        )
        propagated = (
            converted["commanded_joint_position_rad"][:-1]
            + converted["nominal_joint_increment_rad"][1:]
        )
        if not np.allclose(
            converted["pre_feedback_joint_position_rad"][1:][unclipped[1:]],
            propagated[unclipped[1:]],
            rtol=0.0,
            atol=1.0e-12,
        ):
            raise ValueError("PID corrected joint state was not propagated knot to knot")
        if not np.array_equal(
            np.asarray(converted["geometric_contact_active"], dtype=bool),
            np.asarray(converted["output_is_on_manifold"], dtype=bool),
        ):
            raise ValueError("PID geometric contact must equal manifold membership")
        path = self.output_directory / "sample_arrays.npz"
        if path.exists() and not overwrite:
            raise FileExistsError(f"refusing to overwrite PID samples: {path}")
        np.savez_compressed(path, **converted)
        return path

    def append_trial_metrics(self, metrics: Mapping[str, Any]) -> Path:
        unknown = sorted(set(metrics) - set(PID_TRIAL_COLUMNS))
        if unknown:
            raise ValueError(f"unknown PID metrics: {unknown}")
        row = {key: metrics.get(key) for key in PID_TRIAL_COLUMNS}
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
        if trial_index != 1:
            raise ValueError("single-execution PID trial_index must be 1")
        status = str(row["trial_status"])
        if status not in {"completed", "failed", "invalid"}:
            raise ValueError(f"unsupported PID trial_status: {status!r}")
        if status != "completed" and not str(row["failure_reason"] or "").strip():
            raise ValueError("failed/invalid PID execution rows require a reason")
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
                "trial_domain_learning_enabled",
                "pid_state_initialized_before_execution",
                "all_values_finite",
            }
            for key in set(PID_TRIAL_COLUMNS) - non_numeric:
                try:
                    number = float(row[key])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{key} must be finite") from exc
                if not np.isfinite(number):
                    raise ValueError(f"{key} must be finite")
            if int(row["sample_count"]) != 200:
                raise ValueError("a completed PID execution requires 200 knots")
            if int(row["pre_feedback_measurement_count"]) != 200:
                raise ValueError("PID requires one pre-feedback measurement per knot")
            if int(row["post_feedback_measurement_count"]) != 200:
                raise ValueError("PID requires one post-feedback measurement per knot")
            if bool(row["trial_domain_learning_enabled"]):
                raise ValueError("PID must not perform trial-domain learning")
            if not bool(row["pid_state_initialized_before_execution"]):
                raise ValueError("PID state must initialize before execution")
            if not bool(row["all_values_finite"]):
                raise ValueError("completed PID trial requires finite values")
            if not 0.0 <= float(row["geometric_contact_ratio"]) <= 1.0:
                raise ValueError("PID geometric contact ratio must lie in [0, 1]")
            if not np.isclose(
                float(row["geometric_contact_ratio"]),
                float(row["manifold_membership_ratio"]),
            ):
                raise ValueError("PID geometric contact and manifold ratios must agree")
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
            writer = csv.DictWriter(stream, fieldnames=PID_TRIAL_COLUMNS)
            if not exists:
                writer.writeheader()
            writer.writerow({key: _csv_value(value) for key, value in row.items()})
        return path

    def write_seed_summary(self, summary: Mapping[str, Any], *, overwrite=False) -> Path:
        path = self.output_directory / "seed_summary.yaml"
        if path.exists() and not overwrite:
            raise FileExistsError(f"refusing to overwrite PID seed summary: {path}")
        path.write_text(
            yaml.safe_dump(dict(summary), sort_keys=False), encoding="utf-8"
        )
        return path


def read_pid_trials(path) -> list[dict[str, str]]:
    source = Path(path)
    with source.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != PID_TRIAL_COLUMNS:
            raise ValueError(f"unexpected PID trial schema: {source}")
        return list(reader)


def aggregate_pid_seed(
    rows: list[Mapping[str, Any]], *, expected_execution_count: int = 1
) -> dict[str, Any]:
    """Summarize the one fixed-controller PID execution."""
    if not rows:
        raise ValueError("cannot aggregate an empty PID run")
    if int(expected_execution_count) != 1:
        raise ValueError("PID expected_execution_count must be exactly 1")
    ordered = sorted(rows, key=lambda row: int(row["trial_index"]))
    expected = [1]
    indices = [int(row["trial_index"]) for row in ordered]
    complete = indices == expected and all(
        row["trial_status"] == "completed" for row in ordered
    )
    result = {
        "experiment_id": ordered[0]["experiment_id"],
        "run_id": ordered[0]["run_id"],
        "method": "pid",
        "initialization_case": ordered[0]["initialization_case"],
        "seed": int(ordered[0]["seed"]),
        "method_semantics": (
            "single_sequential_closed_loop_path_execution_"
            "no_trial_domain_learning"
        ),
        "seed_status": "complete" if complete else "failed_or_incomplete",
        "valid_execution_count": sum(
            row["trial_status"] == "completed" for row in ordered
        ),
        "failed_execution_count": sum(
            row["trial_status"] == "failed" for row in ordered
        ),
        "invalid_execution_count": sum(
            row["trial_status"] == "invalid" for row in ordered
        ),
    }
    if not complete:
        return result

    def values(key: str) -> np.ndarray:
        return np.asarray([float(row[key]) for row in ordered], dtype=float)

    tracking = values("tracking_rmse_m")
    result.update(
        {
            "single_execution_tracking_rmse_m": float(tracking[0]),
            "single_execution_surface_conformity_rmse_m": float(
                values("surface_conformity_rmse_m")[0]
            ),
            "run_max_surface_conformity_m": float(
                np.max(values("surface_conformity_max_m"))
            ),
            "run_max_implicit_constraint_residual": float(
                np.max(values("implicit_constraint_residual_max_abs"))
            ),
            "single_execution_geometric_contact_ratio": float(
                values("geometric_contact_ratio")[0]
            ),
            "final_geometric_contact_ratio": float(
                values("geometric_contact_ratio")[-1]
            ),
            "minimum_geometric_contact_ratio": float(
                np.min(values("geometric_contact_ratio"))
            ),
            "single_execution_paper_inward_surface_distance_mean_m": float(
                values("paper_inward_surface_distance_mean_m")[0]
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
