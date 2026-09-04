"""Recompute one formal trial summary from canonical and physics-step arrays."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from ..optimization.joint_manifold import EllipsoidOutputGeometry
from .formal_recorder import (
    DIRECT_RIEMANNIAN_METHODS,
    PLANT_RIEMANNIAN_METHODS,
    RIEMANNIAN_METHODS,
)


def _stats(values, name: str) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or not len(array) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a non-empty finite vector")
    return {
        "rmse": float(np.sqrt(np.mean(array * array))),
        "mae": float(np.mean(np.abs(array))),
        "p95": float(np.quantile(array, 0.95)),
        "max": float(np.max(array)),
    }


def _paper_metric_error(command_uv, desired_uv, metric_tensor) -> np.ndarray:
    command = np.asarray(command_uv, dtype=float)
    desired = np.asarray(desired_uv, dtype=float)
    metric = np.asarray(metric_tensor, dtype=float)
    if command.shape != desired.shape or command.ndim != 2 or command.shape[1] != 2:
        raise ValueError("chart coordinates must both have shape (N, 2)")
    if metric.shape != (len(command), 2, 2):
        raise ValueError("desired metric tensor must have shape (N, 2, 2)")
    delta = command - desired
    squared = np.einsum("ni,nij,nj->n", delta, metric, delta)
    if np.any(squared < -1e-12):
        raise ValueError("paper metric tensor produced a negative squared norm")
    return np.sqrt(np.maximum(0.0, squared))


def _validate_paper_inward_surface_distance_m(
    world_commands,
    recorded,
    *,
    axes_m,
    position_m,
    quaternion_wxyz,
) -> None:
    commands = np.asarray(world_commands, dtype=float)
    axes = np.asarray(axes_m, dtype=float)
    position = np.asarray(position_m, dtype=float)
    if commands.ndim != 2 or commands.shape[1] != 3:
        raise ValueError("world commands must have shape (N, 3)")
    if axes.shape != (3,) or np.any(axes <= 0.0):
        raise ValueError("ellipsoid axes must be three positive values")
    if position.shape != (3,):
        raise ValueError("ellipsoid position must have shape (3,)")
    geometry = EllipsoidOutputGeometry(axes, position, quaternion_wxyz)
    expected = geometry.inward_surface_distance_m(commands)
    if not np.allclose(recorded, expected, atol=1e-12, rtol=1e-10):
        raise ValueError(
            "paper_inward_surface_distance_m does not match the pre-contact command"
        )


def _longest_false_run(active: np.ndarray) -> tuple[int, int]:
    inactive = ~np.asarray(active, dtype=bool)
    if not np.any(inactive):
        return 0, 0
    starts = inactive & np.concatenate(([True], ~inactive[:-1]))
    event_count = int(np.sum(starts))
    padded = np.concatenate(([False], inactive, [False])).astype(np.int8)
    changes = np.flatnonzero(np.diff(padded))
    lengths = changes[1::2] - changes[::2]
    return event_count, int(np.max(lengths))


def build_completed_trial_metrics(
    sample_arrays: Mapping[str, Any],
    physics_arrays: Mapping[str, Any],
    *,
    experiment_id: str,
    run_id: str,
    method: str,
    seed: int,
    trial_index: int,
    simulation_timestep_s: float,
    surface_axes_m,
    surface_position_m,
    surface_quaternion_wxyz,
    optimizer_summary: Mapping[str, Any] | None = None,
    execution_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a completed-trial CSV row and verify the two paper metric forms."""
    trial_index = int(trial_index)
    timestep = float(simulation_timestep_s)
    if not np.isfinite(timestep) or timestep <= 0.0:
        raise ValueError("simulation_timestep_s must be positive and finite")
    optimizer_summary = dict(optimizer_summary or {})
    execution_summary = dict(execution_summary or {})

    sample_trial = np.asarray(sample_arrays["trial_index"], dtype=int) == trial_index
    sample_phase = np.asarray(sample_arrays["phase"]).astype(str)
    draw = sample_trial & (sample_phase == "drawing")
    if int(np.sum(draw)) != 200:
        raise ValueError("formal completed trials require 200 canonical drawing knots")

    desired_uv = np.asarray(sample_arrays["desired_chart_uv"], dtype=float)[draw]
    executed_uv = np.asarray(sample_arrays["executed_chart_uv"], dtype=float)[draw]
    metric_tensor = np.asarray(sample_arrays["desired_metric_tensor_G"], dtype=float)[
        draw
    ]
    execution_error = _paper_metric_error(executed_uv, desired_uv, metric_tensor)
    recorded_execution = np.asarray(
        sample_arrays["execution_tracking_error"], dtype=float
    )[draw]
    if not np.allclose(
        recorded_execution, execution_error, atol=1e-12, rtol=1e-10
    ):
        raise ValueError(
            "execution_tracking_error does not match executed_chart_uv"
        )

    command_uv = np.asarray(
        sample_arrays["optimizer_command_chart_uv"], dtype=float
    )[draw]
    command_error = _paper_metric_error(command_uv, desired_uv, metric_tensor)
    recorded_command = np.asarray(
        sample_arrays["command_reference_tracking_error"], dtype=float
    )[draw]
    if not np.allclose(recorded_command, command_error, atol=1e-12, rtol=1e-10):
        raise ValueError(
            "command_reference_tracking_error does not match optimizer command"
        )

    objective_error = None
    if method in RIEMANNIAN_METHODS:
        if method in PLANT_RIEMANNIAN_METHODS:
            objective_error = execution_error
        elif method in DIRECT_RIEMANNIAN_METHODS:
            objective_error = command_error
        else:  # defensive guard for future method registration
            raise ValueError(f"Riemannian objective semantics missing for {method}")
        recorded_objective = np.asarray(
            sample_arrays["objective_tracking_error"], dtype=float
        )[draw]
        if not np.allclose(
            recorded_objective, objective_error, atol=1e-12, rtol=1e-10
        ):
            raise ValueError(
                "objective_tracking_error does not match the method objective source"
            )

    pre_contact = np.asarray(
        sample_arrays["optimizer_command_pre_contact_xyz_m"], dtype=float
    )[draw]
    paper_inward_distance = np.asarray(
        sample_arrays["paper_inward_surface_distance_m"], dtype=float
    )[draw]
    _validate_paper_inward_surface_distance_m(
        pre_contact,
        paper_inward_distance,
        axes_m=surface_axes_m,
        position_m=surface_position_m,
        quaternion_wxyz=surface_quaternion_wxyz,
    )

    physics_trial = np.asarray(physics_arrays["trial_index"], dtype=int) == trial_index
    physics_phase = np.asarray(physics_arrays["phase"]).astype(str)
    physics_draw = physics_trial & (physics_phase == "drawing")
    if not np.any(physics_draw):
        raise ValueError("physics stream has no drawing steps for this trial")
    physics_active = np.asarray(
        physics_arrays["contact_active"], dtype=bool
    )[physics_draw]
    total_force = np.asarray(
        physics_arrays["total_normal_contact_force_n"], dtype=float
    )[physics_draw]
    penetration = np.asarray(
        physics_arrays["solver_penetration_m"], dtype=float
    )[physics_draw]
    if not (
        np.all(np.isfinite(total_force))
        and np.all(total_force >= 0.0)
        and np.all(np.isfinite(penetration))
        and np.all(penetration >= 0.0)
    ):
        raise ValueError("physics contact force/penetration must be finite and non-negative")
    active_force = total_force[physics_active]
    active_penetration = penetration[physics_active]
    if len(active_force):
        force_mean = float(np.mean(active_force))
        force_p95 = float(np.quantile(active_force, 0.95))
        force_max = float(np.max(active_force))
        penetration_mean = float(np.mean(active_penetration))
        penetration_p95 = float(np.quantile(active_penetration, 0.95))
        penetration_max = float(np.max(active_penetration))
    else:
        force_mean = force_p95 = force_max = 0.0
        penetration_mean = penetration_p95 = penetration_max = 0.0
    loss_events, longest_loss_steps = _longest_false_run(physics_active)

    def values(key, *, dtype=float):
        return np.asarray(sample_arrays[key], dtype=dtype)[draw]

    execution_stats = _stats(execution_error, "execution_tracking_error")
    geodesic_stats = _stats(
        values("geodesic_tracking_error"), "geodesic_tracking_error"
    )
    task_error = values("task_position_error_m")
    controller_error = values("controller_tracking_error_m")
    surface_deviation = np.abs(values("executed_surface_deviation_signed_m"))
    closest_deviation = values("closest_surface_deviation_m")
    implicit_residual = values("command_implicit_constraint_residual")
    target_times = values("target_timestamp_s")
    sample_time_error = values("sample_time_error_s")
    desired_closure = float(np.linalg.norm(desired_uv[-1] - desired_uv[0]))
    command_closure = float(np.linalg.norm(pre_contact[-1] - pre_contact[0]))
    command_uv_all = command_uv
    maximum_chart_norm = (
        float(np.max(np.linalg.norm(command_uv_all, axis=1)))
        if np.all(np.isfinite(command_uv_all))
        else float("nan")
    )
    canonical_contact = values("contact_active", dtype=bool)
    if canonical_contact.shape != (200,):
        raise ValueError("contact ratio requires exactly 200 canonical samples")
    ik_success = values("ik_success", dtype=bool)

    row = {
        "experiment_id": experiment_id,
        "run_id": run_id,
        "method": method,
        "seed": int(seed),
        "trial_index": trial_index,
        "trial_status": "completed",
        "failure_reason": "",
        "drawing_sample_count": 200,
        "drawing_duration_s": float(target_times[-1] - target_times[0]),
        "desired_closure_error": desired_closure,
        "command_closure_error": command_closure,
        "maximum_chart_norm": maximum_chart_norm,
        "all_values_finite": bool(
            np.all(np.isfinite(execution_error))
            and np.all(np.isfinite(geodesic_stats["rmse"]))
            and np.all(np.isfinite(paper_inward_distance))
            and np.all(np.isfinite(closest_deviation))
        ),
        "ik_success_ratio": float(np.mean(ik_success)),
        "ik_failure_count": int(np.sum(~ik_success)),
        "joint_limit_violation": bool(
            execution_summary.get("joint_limit_violation", False)
        ),
        "maximum_sample_time_error_s": float(
            np.max(np.abs(sample_time_error))
        ),
        "execution_success": bool(execution_summary.get("execution_success", True)),
        "execution_tracking_rmse": execution_stats["rmse"],
        "execution_tracking_mae": execution_stats["mae"],
        "execution_tracking_p95": execution_stats["p95"],
        "execution_tracking_max": execution_stats["max"],
        "objective_tracking_rmse": float("nan"),
        "objective_tracking_mae": float("nan"),
        "objective_tracking_p95": float("nan"),
        "objective_tracking_max": float("nan"),
        "geodesic_tracking_rmse": geodesic_stats["rmse"],
        "geodesic_tracking_mae": geodesic_stats["mae"],
        "geodesic_tracking_p95": geodesic_stats["p95"],
        "geodesic_tracking_max": geodesic_stats["max"],
        "task_position_rmse_m": float(np.sqrt(np.mean(task_error**2))),
        "controller_tracking_rmse_m": float(
            np.sqrt(np.mean(controller_error**2))
        ),
        "executed_surface_deviation_mean_abs_m": float(
            np.mean(surface_deviation)
        ),
        "executed_surface_deviation_p95_abs_m": float(
            np.quantile(surface_deviation, 0.95)
        ),
        "executed_surface_deviation_max_abs_m": float(
            np.max(surface_deviation)
        ),
        "paper_inward_surface_distance_mean_m": float(
            np.mean(paper_inward_distance)
        ),
        "paper_inward_surface_distance_p95_m": float(
            np.quantile(paper_inward_distance, 0.95)
        ),
        "paper_inward_surface_distance_max_m": float(
            np.max(paper_inward_distance)
        ),
        "closest_surface_deviation_mean_m": float(np.mean(closest_deviation)),
        "closest_surface_deviation_p95_m": float(
            np.quantile(closest_deviation, 0.95)
        ),
        "closest_surface_deviation_max_m": float(np.max(closest_deviation)),
        "command_implicit_constraint_residual_mean": float(
            np.mean(implicit_residual)
        ),
        "command_implicit_constraint_residual_max": float(
            np.max(implicit_residual)
        ),
        "off_manifold_command_ratio": float(
            np.mean(~values("command_is_on_manifold", dtype=bool))
        ),
        "sampled_contact_ratio": float(np.count_nonzero(canonical_contact) / 200),
        "contact_force_mean_active_n": force_mean,
        "contact_force_p95_active_n": force_p95,
        "contact_force_max_n": force_max,
        "solver_penetration_mean_active_m": penetration_mean,
        "solver_penetration_p95_active_m": penetration_p95,
        "solver_penetration_max_m": penetration_max,
        "contact_loss_event_count": loss_events,
        "longest_contact_loss_duration_s": longest_loss_steps * timestep,
        "total_contact_duration_s": float(np.sum(physics_active) * timestep),
        "full_200_sample_contact": bool(np.all(canonical_contact)),
        "trial_wall_time_s": float(execution_summary.get("trial_wall_time_s", 0.0)),
    }
    if objective_error is not None:
        objective_stats = _stats(objective_error, "objective_tracking_error")
        row.update(
            {
                "objective_tracking_rmse": objective_stats["rmse"],
                "objective_tracking_mae": objective_stats["mae"],
                "objective_tracking_p95": objective_stats["p95"],
                "objective_tracking_max": objective_stats["max"],
            }
        )
    row.update(optimizer_summary)
    return row
