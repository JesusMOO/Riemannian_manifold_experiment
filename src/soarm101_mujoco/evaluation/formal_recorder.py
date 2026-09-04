"""Contract-driven storage for formal MuJoCo experiment results."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml


FORMAL_METHODS = frozenset(
    {
        "pid",
        "pd_ilc",
        "euclidean_adam_ilc",
        "radam_ilc",
        "radamw_ilc",
        "radam_direct_ilc",
        "radamw_direct_ilc",
    }
)
RIEMANNIAN_METHODS = frozenset(
    {"radam_ilc", "radamw_ilc", "radam_direct_ilc", "radamw_direct_ilc"}
)
PLANT_RIEMANNIAN_METHODS = frozenset({"radam_ilc", "radamw_ilc"})
DIRECT_RIEMANNIAN_METHODS = frozenset(
    {"radam_direct_ilc", "radamw_direct_ilc"}
)
TRIAL_STATUSES = frozenset({"completed", "failed", "invalid"})


TRIAL_METRIC_COLUMNS = (
    "experiment_id",
    "run_id",
    "method",
    "seed",
    "trial_index",
    "trial_status",
    "failure_reason",
    "drawing_sample_count",
    "drawing_duration_s",
    "desired_closure_error",
    "command_closure_error",
    "maximum_chart_norm",
    "all_values_finite",
    "ik_success_ratio",
    "ik_failure_count",
    "joint_limit_violation",
    "maximum_sample_time_error_s",
    "execution_success",
    "execution_tracking_rmse",
    "execution_tracking_mae",
    "execution_tracking_p95",
    "execution_tracking_max",
    "objective_tracking_rmse",
    "objective_tracking_mae",
    "objective_tracking_p95",
    "objective_tracking_max",
    "geodesic_tracking_rmse",
    "geodesic_tracking_mae",
    "geodesic_tracking_p95",
    "geodesic_tracking_max",
    "task_position_rmse_m",
    "controller_tracking_rmse_m",
    "executed_surface_deviation_mean_abs_m",
    "executed_surface_deviation_p95_abs_m",
    "executed_surface_deviation_max_abs_m",
    "paper_inward_surface_distance_mean_m",
    "paper_inward_surface_distance_p95_m",
    "paper_inward_surface_distance_max_m",
    "closest_surface_deviation_mean_m",
    "closest_surface_deviation_p95_m",
    "closest_surface_deviation_max_m",
    "command_implicit_constraint_residual_mean",
    "command_implicit_constraint_residual_max",
    "off_manifold_command_ratio",
    "sampled_contact_ratio",
    "contact_force_mean_active_n",
    "contact_force_p95_active_n",
    "contact_force_max_n",
    "solver_penetration_mean_active_m",
    "solver_penetration_p95_active_m",
    "solver_penetration_max_m",
    "contact_loss_event_count",
    "longest_contact_loss_duration_s",
    "total_contact_duration_s",
    "full_200_sample_contact",
    "loss_f_xk",
    "global_gradient_norm",
    "global_update_norm",
    "eta_k",
    "beta_k",
    "theta_k",
    "epsilon",
    "lambda_k",
    "optimizer_step_success",
    "exp_failure_count",
    "log_failure_count",
    "parallel_transport_failure_count",
    "maximum_parallel_transport_isometry_error",
    "optimizer_update_wall_time_s",
    "trial_wall_time_s",
)


SAMPLE_ARRAY_KEYS = (
    "trial_index",
    "sample_index",
    "drawing_knot_index",
    "phase",
    "target_timestamp_s",
    "actual_sample_timestamp_s",
    "sample_time_error_s",
    "desired_chart_uv",
    "desired_surface_xyz_m",
    "desired_surface_jacobian_J",
    "desired_metric_tensor_G",
    "optimizer_command_pre_contact_xyz_m",
    "optimizer_command_chart_uv",
    "contact_offset_m",
    "tcp_command_after_contact_offset_xyz_m",
    "executed_tcp_xyz_m",
    "executed_surface_projection_xyz_m",
    "executed_chart_uv",
    "command_reference_tracking_error",
    "objective_tracking_error",
    "execution_tracking_error",
    "geodesic_tracking_error",
    "task_position_error_m",
    "controller_tracking_error_m",
    "executed_surface_deviation_signed_m",
    "paper_inward_surface_distance_m",
    "closest_surface_deviation_m",
    "command_implicit_constraint_residual",
    "command_is_on_manifold",
    "contact_active",
    "contact_position_xyz_m",
    "contact_force_n",
    "solver_penetration_m",
    "cumulative_contact_duration_s",
    "ik_success",
    "ik_iterations",
    "ik_position_error_m",
    "target_joint_position_rad",
    "executed_joint_position_rad",
    "executed_joint_velocity_rad_s",
    "actuator_command",
)


PHYSICS_STEP_ARRAY_KEYS = (
    "physics_step_index",
    "physics_timestamp_s",
    "trial_index",
    "phase",
    "contact_active",
    "total_normal_contact_force_n",
    "solver_penetration_m",
)


PHYSICS_CONTACT_ARRAY_KEYS = (
    "contact_trial_index",
    "contact_step_index",
    "contact_pair",
    "contact_position_xyz_m",
    "normal_contact_force_n",
    "solver_contact_distance_m",
    "per_contact_solver_penetration_m",
)


OPTIMIZER_STATE_ARRAY_KEYS = (
    "trial_index",
    "command_chart_uv",
    "plant_output_chart_uv",
    "loss_f_xk",
    "tracking_loss",
    "smoothness_loss",
    "gradient",
    "gradient_norm",
    "output_covector",
    "pullback_covector",
    "plant_sensitivity_block_2x2",
    "eta_k",
    "beta_k",
    "theta_k",
    "epsilon",
    "lambda_k",
    "first_moment_tangent",
    "block_scalar_second_moment",
    "transported_momentum",
    "effective_tangent_step",
    "effective_tangent_step_norm",
    "radamw_reference_point",
    "exp_log_transport_status",
    "cap_step_scale",
    "broyden_updated_knot_count",
    "broyden_skipped_small_secant_count",
    "broyden_clipped_singular_value_count",
    "broyden_ill_conditioned_count",
    "broyden_maximum_condition_number_before_fallback",
    "broyden_maximum_secant_residual_norm",
)


_COMPLETED_TRIAL_REQUIRED_NUMERIC = (
    "drawing_sample_count",
    "drawing_duration_s",
    "desired_closure_error",
    "command_closure_error",
    "execution_tracking_rmse",
    "execution_tracking_mae",
    "execution_tracking_p95",
    "execution_tracking_max",
    "geodesic_tracking_rmse",
    "geodesic_tracking_mae",
    "geodesic_tracking_p95",
    "geodesic_tracking_max",
    "task_position_rmse_m",
    "controller_tracking_rmse_m",
    "executed_surface_deviation_mean_abs_m",
    "executed_surface_deviation_p95_abs_m",
    "executed_surface_deviation_max_abs_m",
    "paper_inward_surface_distance_mean_m",
    "paper_inward_surface_distance_p95_m",
    "paper_inward_surface_distance_max_m",
    "closest_surface_deviation_mean_m",
    "closest_surface_deviation_p95_m",
    "closest_surface_deviation_max_m",
    "command_implicit_constraint_residual_mean",
    "command_implicit_constraint_residual_max",
    "off_manifold_command_ratio",
    "sampled_contact_ratio",
    "contact_force_p95_active_n",
    "contact_force_max_n",
    "solver_penetration_p95_active_m",
    "solver_penetration_max_m",
    "contact_loss_event_count",
    "longest_contact_loss_duration_s",
    "total_contact_duration_s",
    "ik_success_ratio",
    "ik_failure_count",
    "maximum_sample_time_error_s",
    "exp_failure_count",
    "log_failure_count",
    "parallel_transport_failure_count",
    "trial_wall_time_s",
)


_RIEMANNIAN_REQUIRED_NUMERIC = (
    "maximum_chart_norm",
    "objective_tracking_rmse",
    "objective_tracking_mae",
    "objective_tracking_p95",
    "objective_tracking_max",
    "loss_f_xk",
    "global_gradient_norm",
    "global_update_norm",
    "eta_k",
    "beta_k",
    "theta_k",
    "epsilon",
    "lambda_k",
    "maximum_parallel_transport_isometry_error",
    "optimizer_update_wall_time_s",
)


_MANIFEST_KEYS = (
    "experiment_id",
    "run_id",
    "method",
    "seed",
    "paper_run_readiness",
    "resolved_config_sha256",
    "source_revision",
    "mjcf_sha256",
    "mesh_sha256",
    "package_versions",
    "simulation_timestep_s",
    "control_period_s",
)


def _safe_component(value: Any, name: str) -> str:
    text = str(value).strip()
    if not text or text in {".", ".."} or "/" in text or "\\" in text:
        raise ValueError(f"{name} is not a safe path component: {value!r}")
    return text


def _require_keys(mapping: Mapping[str, Any], keys, label: str) -> None:
    missing = [key for key in keys if key not in mapping]
    if missing:
        raise ValueError(f"{label} is missing required keys: {missing}")


def _finite_scalar(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite scalar") from exc
    if not np.isfinite(number):
        raise ValueError(f"{name} must be a finite scalar")
    return number


def _bool_scalar(value: Any, name: str) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
        return value.strip().lower() == "true"
    raise ValueError(f"{name} must be a boolean")


def _numeric_array(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype == object:
        raise ValueError(f"{name} must not use object/pickle storage")
    return array


def _validate_same_leading_length(
    arrays: Mapping[str, np.ndarray], keys, label: str
) -> int:
    lengths = {key: len(arrays[key]) for key in keys}
    unique = set(lengths.values())
    if len(unique) != 1:
        raise ValueError(f"{label} arrays have inconsistent lengths: {lengths}")
    return unique.pop()


def _write_npz(path: Path, arrays: Mapping[str, Any], *, overwrite: bool) -> Path:
    if path.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite formal result: {path}")
    converted = {key: _numeric_array(value, key) for key, value in arrays.items()}
    np.savez_compressed(path, **converted)
    return path


def _csv_value(value: Any) -> Any:
    if value is None:
        return "NaN"
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return "NaN"
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    return value


class FormalRunRecorder:
    """Write one method/seed run using the frozen formal result contract."""

    def __init__(
        self,
        root_directory,
        *,
        experiment_id: str,
        run_id: str,
        method: str,
        seed: int,
    ):
        self.experiment_id = _safe_component(experiment_id, "experiment_id")
        self.run_id = _safe_component(run_id, "run_id")
        self.method = str(method)
        if self.method not in FORMAL_METHODS:
            raise ValueError(f"unsupported formal method: {self.method}")
        self.seed = int(seed)
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        self.experiment_directory = (
            Path(root_directory).expanduser().resolve() / self.experiment_id
        )
        self.output_directory = (
            self.experiment_directory
            / self.method
            / f"seed_{self.seed:02d}"
        )
        self.output_directory.mkdir(parents=True, exist_ok=True)

    def write_run_manifest(
        self, manifest: Mapping[str, Any], *, overwrite: bool = False
    ) -> Path:
        """Write provenance metadata and enforce the paper readiness gate."""
        _require_keys(manifest, _MANIFEST_KEYS, "run manifest")
        expected = {
            "experiment_id": self.experiment_id,
            "run_id": self.run_id,
            "method": self.method,
            "seed": self.seed,
        }
        for key, value in expected.items():
            if manifest[key] != value:
                raise ValueError(
                    f"manifest {key}={manifest[key]!r} does not match {value!r}"
                )
        readiness = manifest["paper_run_readiness"]
        if readiness != "ready":
            raise ValueError("paper_run_readiness must be ready")
        path = self.output_directory / "run_manifest.yaml"
        if path.exists() and not overwrite:
            raise FileExistsError(f"refusing to overwrite formal result: {path}")
        path.write_text(
            yaml.safe_dump(dict(manifest), sort_keys=False),
            encoding="utf-8",
        )
        return path

    def write_sample_arrays(
        self, arrays: Mapping[str, Any], *, overwrite: bool = False
    ) -> Path:
        """Save canonical trajectory samples; one leading row per sample."""
        _require_keys(arrays, SAMPLE_ARRAY_KEYS, "sample arrays")
        converted = {
            key: _numeric_array(value, key) for key, value in arrays.items()
        }
        count = _validate_same_leading_length(
            converted, SAMPLE_ARRAY_KEYS, "sample"
        )
        if count == 0:
            raise ValueError("sample arrays must not be empty")
        allowed_phases = {"staging", "approach", "landing", "drawing", "lift"}
        phases = set(np.asarray(converted["phase"]).astype(str).tolist())
        if not phases <= allowed_phases:
            raise ValueError(f"sample arrays contain unsupported phases: {phases}")
        shapes = {
            "desired_chart_uv": (count, 2),
            "desired_surface_xyz_m": (count, 3),
            "desired_surface_jacobian_J": (count, 3, 2),
            "desired_metric_tensor_G": (count, 2, 2),
            "executed_chart_uv": (count, 2),
            "target_joint_position_rad": (count, 5),
            "executed_joint_position_rad": (count, 5),
            "executed_joint_velocity_rad_s": (count, 5),
            "actuator_command": (count, 5),
        }
        for key, expected in shapes.items():
            if converted[key].shape != expected:
                raise ValueError(
                    f"{key} must have shape {expected}, got {converted[key].shape}"
                )
        return _write_npz(
            self.output_directory / "sample_arrays.npz",
            converted,
            overwrite=overwrite,
        )

    def write_physics_contact_arrays(
        self, arrays: Mapping[str, Any], *, overwrite: bool = False
    ) -> Path:
        """Save physics-step and flattened per-contact arrays without pickle."""
        required = PHYSICS_STEP_ARRAY_KEYS + PHYSICS_CONTACT_ARRAY_KEYS
        _require_keys(arrays, required, "physics contact arrays")
        converted = {
            key: _numeric_array(value, key) for key, value in arrays.items()
        }
        step_count = _validate_same_leading_length(
            converted, PHYSICS_STEP_ARRAY_KEYS, "physics-step"
        )
        contact_count = _validate_same_leading_length(
            converted, PHYSICS_CONTACT_ARRAY_KEYS, "per-contact"
        )
        if step_count == 0:
            raise ValueError("physics-step arrays must not be empty")
        allowed_phases = {"staging", "approach", "landing", "drawing", "lift"}
        phases = set(np.asarray(converted["phase"]).astype(str).tolist())
        if not phases <= allowed_phases:
            raise ValueError(f"physics stream contains unsupported phases: {phases}")
        if converted["contact_pair"].shape != (contact_count, 2):
            raise ValueError("contact_pair must have shape (C, 2)")
        if converted["contact_position_xyz_m"].shape != (contact_count, 3):
            raise ValueError("contact_position_xyz_m must have shape (C, 3)")

        step_ids = np.asarray(converted["physics_step_index"], dtype=np.int64)
        step_trials = np.asarray(converted["trial_index"], dtype=np.int64)
        contact_trials = np.asarray(converted["contact_trial_index"], dtype=np.int64)
        contact_step = np.asarray(converted["contact_step_index"], dtype=np.int64)
        if (
            np.any(step_ids < 0)
            or np.any(step_trials < 1)
            or np.any(contact_step < 0)
            or np.any(contact_trials < 1)
        ):
            raise ValueError("trial and physics-step indices must be non-negative")
        if np.any(step_ids >= 2**32) or np.any(contact_step >= 2**32):
            raise ValueError("physics_step_index must fit in uint32")
        step_keys = (step_trials.astype(np.uint64) << np.uint64(32)) | step_ids.astype(
            np.uint64
        )
        contact_keys = (
            contact_trials.astype(np.uint64) << np.uint64(32)
        ) | contact_step.astype(np.uint64)
        if len(np.unique(step_keys)) != step_count:
            raise ValueError(
                "(trial_index, physics_step_index) must be unique within one run"
            )
        order = np.argsort(step_keys)
        sorted_ids = step_keys[order]
        positions = np.searchsorted(sorted_ids, contact_keys)
        if contact_count:
            in_bounds = positions < step_count
            matches = np.zeros(contact_count, dtype=bool)
            matches[in_bounds] = sorted_ids[positions[in_bounds]] == contact_keys[in_bounds]
            if not np.all(matches):
                raise ValueError(
                    "contact trial/step index references an unknown physics step"
                )
        step_positions = order[positions] if contact_count else positions

        forces = np.asarray(converted["normal_contact_force_n"], dtype=float)
        distances = np.asarray(converted["solver_contact_distance_m"], dtype=float)
        per_penetration = np.asarray(
            converted["per_contact_solver_penetration_m"], dtype=float
        )
        if np.any(forces < 0.0):
            raise ValueError("normal_contact_force_n must be non-negative")
        expected_per_penetration = np.maximum(0.0, -distances)
        if not np.allclose(per_penetration, expected_per_penetration, atol=1e-12):
            raise ValueError(
                "per_contact_solver_penetration_m must equal max(0, -distance)"
            )

        expected_force = np.bincount(
            step_positions,
            weights=forces,
            minlength=step_count,
        )
        expected_penetration = np.zeros(step_count, dtype=float)
        if contact_count:
            np.maximum.at(expected_penetration, step_positions, per_penetration)
        expected_active = np.bincount(
            step_positions,
            minlength=step_count,
        ) > 0
        if not np.allclose(
            converted["total_normal_contact_force_n"], expected_force, atol=1e-12
        ):
            raise ValueError(
                "total_normal_contact_force_n violates the multi-contact sum rule"
            )
        if not np.allclose(
            converted["solver_penetration_m"], expected_penetration, atol=1e-12
        ):
            raise ValueError(
                "solver_penetration_m violates the multi-contact maximum rule"
            )
        if not np.array_equal(
            np.asarray(converted["contact_active"], dtype=bool), expected_active
        ):
            raise ValueError("contact_active does not match canonical contacts")

        return _write_npz(
            self.output_directory / "physics_contact_arrays.npz",
            converted,
            overwrite=overwrite,
        )

    def write_optimizer_state_arrays(
        self, arrays: Mapping[str, Any], *, overwrite: bool = False
    ) -> Path:
        """Save complete per-trial RAdam and plant-sensitivity snapshots."""
        if self.method not in PLANT_RIEMANNIAN_METHODS:
            raise ValueError(
                "optimizer state array schema currently targets plant-aware RAdam"
            )
        _require_keys(arrays, OPTIMIZER_STATE_ARRAY_KEYS, "optimizer state arrays")
        converted = {
            key: _numeric_array(value, key) for key, value in arrays.items()
        }
        count = _validate_same_leading_length(
            converted, OPTIMIZER_STATE_ARRAY_KEYS, "optimizer-state"
        )
        if count == 0:
            raise ValueError("optimizer state arrays must not be empty")
        knot_count = converted["command_chart_uv"].shape[1]
        expected_shapes = {
            "command_chart_uv": (count, knot_count, 2),
            "plant_output_chart_uv": (count, knot_count, 2),
            "gradient": (count, knot_count, 2),
            "gradient_norm": (count, knot_count),
            "output_covector": (count, knot_count, 2),
            "pullback_covector": (count, knot_count, 2),
            "plant_sensitivity_block_2x2": (count, knot_count, 2, 2),
            "first_moment_tangent": (count, knot_count, 2),
            "block_scalar_second_moment": (count, knot_count),
            "transported_momentum": (count, knot_count, 2),
            "effective_tangent_step": (count, knot_count, 2),
            "effective_tangent_step_norm": (count, knot_count),
            "radamw_reference_point": (count, knot_count, 2),
        }
        for key, shape in expected_shapes.items():
            if converted[key].shape != shape:
                raise ValueError(f"{key} must have shape {shape}")
        numeric_keys = set(OPTIMIZER_STATE_ARRAY_KEYS) - {
            "exp_log_transport_status"
        }
        for key in numeric_keys:
            values = np.asarray(converted[key], dtype=float)
            if key == "radamw_reference_point" and self.method == "radam_ilc":
                if not np.all(np.isnan(values)):
                    raise ValueError("RAdam radamw_reference_point must be NaN")
            elif not np.all(np.isfinite(values)):
                raise ValueError(f"{key} must be finite")
        return _write_npz(
            self.output_directory / "optimizer_state_arrays.npz",
            converted,
            overwrite=overwrite,
        )

    def append_trial_metrics(self, metrics: Mapping[str, Any]) -> Path:
        """Append one validated trial summary to ``trial_metrics.csv``."""
        unknown = sorted(set(metrics) - set(TRIAL_METRIC_COLUMNS))
        if unknown:
            raise ValueError(f"unknown trial metric columns: {unknown}")
        row = {key: metrics.get(key) for key in TRIAL_METRIC_COLUMNS}
        row.update(
            {
                "experiment_id": self.experiment_id,
                "run_id": self.run_id,
                "method": self.method,
                "seed": self.seed,
            }
        )
        trial_index = int(row["trial_index"])
        if not 1 <= trial_index <= 10:
            raise ValueError("trial_index must be in [1, 10]")
        status = row["trial_status"]
        if status not in TRIAL_STATUSES:
            raise ValueError(f"unsupported trial_status: {status!r}")
        if status != "completed" and not str(row["failure_reason"] or "").strip():
            raise ValueError("failed/invalid trials require failure_reason")
        if status == "completed":
            required = list(_COMPLETED_TRIAL_REQUIRED_NUMERIC)
            if self.method in RIEMANNIAN_METHODS:
                required.extend(_RIEMANNIAN_REQUIRED_NUMERIC)
            for key in required:
                _finite_scalar(row[key], key)
            sampled_contact_ratio = float(row["sampled_contact_ratio"])
            if not 0.0 <= sampled_contact_ratio <= 1.0:
                raise ValueError("sampled_contact_ratio must lie in [0, 1]")
            if int(float(row["drawing_sample_count"])) != 200:
                raise ValueError("completed formal trials require 200 drawing samples")
            if not np.isclose(float(row["drawing_duration_s"]), 20.0):
                raise ValueError("completed formal trials require 20.0 s drawing")
            if not _bool_scalar(row["all_values_finite"], "all_values_finite"):
                raise ValueError("completed trials require all_values_finite=true")
            if not _bool_scalar(row["execution_success"], "execution_success"):
                raise ValueError("completed trials require execution_success=true")
            if _bool_scalar(row["joint_limit_violation"], "joint_limit_violation"):
                raise ValueError("completed trials cannot violate joint limits")
            if int(float(row["ik_failure_count"])) != 0:
                raise ValueError("IK failure must follow the frozen abort_trial policy")
            if self.method in RIEMANNIAN_METHODS:
                if float(row["maximum_chart_norm"]) > 0.66 + 1e-12:
                    raise ValueError("RAdam/RAdamW command left compact chart cap K")
                geometry_failures = sum(
                    int(float(row[key]))
                    for key in (
                        "exp_failure_count",
                        "log_failure_count",
                        "parallel_transport_failure_count",
                    )
                )
                if geometry_failures:
                    raise ValueError(
                        "geometry failure must mark the trial invalid, not completed"
                    )

        path = self.output_directory / "trial_metrics.csv"
        exists = path.exists()
        if exists:
            with path.open("r", encoding="utf-8", newline="") as stream:
                for existing in csv.DictReader(stream):
                    if int(existing["trial_index"]) == trial_index:
                        raise ValueError(
                            f"trial {trial_index} already exists in {path}"
                        )
        with path.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=TRIAL_METRIC_COLUMNS)
            if not exists:
                writer.writeheader()
            writer.writerow({key: _csv_value(value) for key, value in row.items()})
        return path

    def append_completed_trial_from_arrays(
        self,
        sample_arrays: Mapping[str, Any],
        physics_arrays: Mapping[str, Any],
        *,
        trial_index: int,
        simulation_timestep_s: float,
        surface_axes_m,
        surface_position_m,
        surface_quaternion_wxyz,
        optimizer_summary: Mapping[str, Any] | None = None,
        execution_summary: Mapping[str, Any] | None = None,
    ) -> Path:
        """Recompute a completed trial row from raw arrays, then append it."""
        from .formal_metrics import build_completed_trial_metrics

        metrics = build_completed_trial_metrics(
            sample_arrays,
            physics_arrays,
            experiment_id=self.experiment_id,
            run_id=self.run_id,
            method=self.method,
            seed=self.seed,
            trial_index=trial_index,
            simulation_timestep_s=simulation_timestep_s,
            surface_axes_m=surface_axes_m,
            surface_position_m=surface_position_m,
            surface_quaternion_wxyz=surface_quaternion_wxyz,
            optimizer_summary=optimizer_summary,
            execution_summary=execution_summary,
        )
        return self.append_trial_metrics(metrics)

    def write_seed_summary(
        self, summary: Mapping[str, Any], *, overwrite: bool = False
    ) -> Path:
        """Write the method/seed aggregate next to its raw data."""
        path = self.output_directory / "seed_summary.yaml"
        if path.exists() and not overwrite:
            raise FileExistsError(f"refusing to overwrite formal result: {path}")
        path.write_text(
            yaml.safe_dump(dict(summary), sort_keys=False),
            encoding="utf-8",
        )
        return path
