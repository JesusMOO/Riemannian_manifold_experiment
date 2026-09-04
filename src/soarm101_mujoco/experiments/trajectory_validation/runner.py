"""Run, summarize, and record the no-optimizer trajectory validation."""

from collections import Counter
from pathlib import Path
import json
from typing import Any, Mapping

import numpy as np
import yaml

from ...control.joint_controller import JointController
from ...control.trajectory_executor import TrajectoryExecutor
from ...core.simulator import SoArm101Simulator
from .preflight import IKPreflightResult, run_ik_preflight
from .protocol import build_cartesian_plan, build_joint_execution_plan


def _maximum(values) -> float | None:
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    return float(np.max(finite)) if finite.size else None


def _preflight_summary(result: IKPreflightResult) -> dict[str, Any]:
    failure_indices = np.flatnonzero(~result.success).astype(int)
    return {
        "mode": result.mode,
        "target_count": int(len(result.success)),
        "success_count": int(np.sum(result.success)),
        "success_ratio": result.success_ratio,
        "failure_count": int(len(failure_indices)),
        "failure_indices_preview": failure_indices[:20].tolist(),
        "failure_indices_truncated": bool(len(failure_indices) > 20),
        "maximum_position_error_m": _maximum(result.position_error_m),
        "mean_normal_error_rad": float(np.mean(result.normal_error_rad)),
        "p95_normal_error_rad": float(
            np.quantile(result.normal_error_rad, 0.95)
        ),
        "maximum_normal_error_rad": _maximum(result.normal_error_rad),
        "maximum_iterations": int(np.max(result.iterations)),
    }


def _execution_summary(execution, joint_plan, cartesian) -> dict[str, Any]:
    draw_indices = joint_plan.draw_indices
    if len(draw_indices) != 200:
        raise ValueError("draw contact ratio requires exactly 200 canonical samples")
    executed_draw = execution.executed_tcp[draw_indices]
    target_draw = cartesian.target_tcp[cartesian.draw_indices]
    error = executed_draw - target_draw
    draw_rmse = float(np.sqrt(np.mean(np.sum(error * error, axis=1))))
    executed_axis = execution.executed_tcp_rotation[draw_indices, :, 2]
    target_normal = cartesian.target_normals[cartesian.draw_indices]
    cosine = np.clip(np.sum(executed_axis * target_normal, axis=1), -1.0, 1.0)
    normal_error = np.arccos(cosine)
    return {
        "duration_s": float(joint_plan.timestamps_s[-1]),
        "sample_count": int(len(joint_plan.timestamps_s)),
        "phase_sample_counts": {
            key: int(value)
            for key, value in sorted(Counter(joint_plan.phases).items())
        },
        "draw_tcp_rmse_m": draw_rmse,
        "draw_contact_ratio": float(
            np.count_nonzero(execution.contact_active[draw_indices]) / 200
        ),
        "maximum_solver_penetration_m": _maximum(
            execution.solver_penetration
        ),
        "maximum_contact_force": _maximum(execution.contact_force),
        "maximum_sample_time_error_s": float(
            np.max(
                np.abs(execution.sample_times - joint_plan.timestamps_s)
            )
        ),
        "mean_draw_normal_error_rad": float(np.mean(normal_error)),
        "maximum_draw_normal_error_rad": float(np.max(normal_error)),
    }


def _thresholds(config: Mapping[str, Any]) -> Mapping[str, Any]:
    validation = config["trajectory_validation"]
    acceptance = validation.get("acceptance")
    if not isinstance(acceptance, Mapping):
        raise ValueError("trajectory_validation.acceptance must be a mapping")
    return acceptance


def run_validation(
    config: Mapping[str, Any],
    *,
    render: bool = False,
    execute_mode: str = "position_only",
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run both IK preflights and optionally execute one accepted IK path."""
    if execute_mode not in ("none", "position_only", "position_normal"):
        raise ValueError(f"unsupported execute_mode: {execute_mode}")
    cartesian = build_cartesian_plan(config)
    validation = config["trajectory_validation"]
    staging = validation.get("staging")
    if not isinstance(staging, Mapping):
        raise ValueError("trajectory_validation.staging must be a mapping")
    acceptance = _thresholds(config)

    with SoArm101Simulator(config, render=render) as simulator:
        reset_qpos = simulator.reset().qpos
        position_only = run_ik_preflight(
            simulator,
            cartesian,
            "position_only",
        )
        position_normal = run_ik_preflight(
            simulator,
            cartesian,
            "position_normal",
        )
        preflights = {
            "position_only": position_only,
            "position_normal": position_normal,
        }

        execution = None
        joint_plan = None
        execution_blocker = None
        if execute_mode != "none":
            selected = preflights[execute_mode]
            if not selected.all_success:
                execution_blocker = (
                    f"{execute_mode} IK failed at "
                    f"{int(np.sum(~selected.success))} target(s)"
                )
            else:
                joint_plan = build_joint_execution_plan(
                    cartesian,
                    selected.joints,
                    reset_qpos,
                    staging,
                )
                controller = JointController(
                    simulator.model,
                    simulator.data,
                    joint_names=config["robot"]["controlled_joint_names"],
                )
                executor = TrajectoryExecutor(
                    simulator,
                    controller,
                    control_period=float(config["control"]["period_s"]),
                )
                execution = executor.execute(
                    joint_plan.target_joints,
                    joint_plan.timestamps_s,
                    reset=True,
                    phases=joint_plan.phases,
                    trial_index=1,
                )

    trajectory_summary = {
        "draw_point_count": int(len(cartesian.surface_uv)),
        "draw_duration_s": float(cartesian.draw_timestamps_s[-1]),
        "phase_duration_s": float(cartesian.timestamps_s[-1]),
        "uv_closure_error": float(
            np.linalg.norm(cartesian.surface_uv[-1] - cartesian.surface_uv[0])
        ),
        "maximum_uv_norm": float(
            np.max(np.linalg.norm(cartesian.surface_uv, axis=1))
        ),
    }
    execution_summary = (
        None
        if execution is None
        else _execution_summary(execution, joint_plan, cartesian)
    )

    closure_ok = trajectory_summary["uv_closure_error"] <= float(
        acceptance["closure_tolerance"]
    )
    cap_ok = trajectory_summary["maximum_uv_norm"] <= float(
        validation["heart"]["cap_radius"]
    )
    position_only_ok = position_only.success_ratio >= float(
        acceptance["minimum_position_only_ik_ratio"]
    )
    position_normal_ok = position_normal.success_ratio >= float(
        acceptance["minimum_position_normal_ik_ratio"]
    )
    execution_ok = None
    if execution_summary is not None:
        execution_ok = bool(
            execution_summary["draw_contact_ratio"]
            >= float(acceptance["minimum_draw_contact_ratio"])
            and execution_summary["draw_tcp_rmse_m"]
            <= float(acceptance["maximum_draw_tcp_rmse_m"])
            and execution_summary["maximum_solver_penetration_m"]
            <= float(acceptance["maximum_solver_penetration_m"])
            and execution_summary["maximum_sample_time_error_s"]
            <= float(acceptance["maximum_sample_time_error_s"])
        )

    engineering_debug_pass = bool(
        closure_ok
        and cap_ok
        and position_only_ok
        and (
            execute_mode == "none"
            or (
                execute_mode == "position_only"
                and execution_ok is True
            )
        )
    )
    position_normal_diagnostic_pass = bool(
        closure_ok
        and cap_ok
        and position_normal_ok
        and execute_mode == "position_normal"
        and execution_ok is True
    )
    # This no-optimizer development command can never certify a paper run.
    # In particular, pen-axis/surface-normal alignment is not a formal metric.
    paper_ready = False
    run_passed = (
        position_normal_diagnostic_pass
        if execute_mode == "position_normal"
        else engineering_debug_pass
    )
    summary = {
        "protocol_label": validation.get("protocol_label"),
        "execute_mode": execute_mode,
        "trajectory": trajectory_summary,
        "ik_preflight": {
            key: _preflight_summary(value)
            for key, value in preflights.items()
        },
        "execution_blocker": execution_blocker,
        "execution": execution_summary,
        "acceptance": {
            "closure_ok": closure_ok,
            "cap_ok": cap_ok,
            "position_only_ik_ok": position_only_ok,
            "position_normal_ik_ok": position_normal_ok,
            "execution_ok": execution_ok,
            "engineering_debug_pass": engineering_debug_pass,
            "position_normal_diagnostic_pass": position_normal_diagnostic_pass,
            "paper_ready": paper_ready,
            "paper_ready_reason": (
                "no-algorithm validation does not satisfy the formal "
                "paper-run contract"
            ),
            "run_passed": bool(run_passed),
        },
    }

    arrays = {
        "surface_uv": cartesian.surface_uv,
        "draw_timestamps_s": cartesian.draw_timestamps_s,
        "cartesian_timestamps_s": cartesian.timestamps_s,
        "cartesian_target_tcp": cartesian.target_tcp,
        "cartesian_target_normals": cartesian.target_normals,
        "cartesian_phases": cartesian.phases,
        "cartesian_draw_indices": cartesian.draw_indices,
        "position_only_joints": position_only.joints,
        "position_only_success": position_only.success,
        "position_only_position_error_m": position_only.position_error_m,
        "position_only_normal_error_rad": position_only.normal_error_rad,
        "position_normal_joints": position_normal.joints,
        "position_normal_success": position_normal.success,
        "position_normal_position_error_m": position_normal.position_error_m,
        "position_normal_normal_error_rad": position_normal.normal_error_rad,
    }
    if execution is not None and joint_plan is not None:
        arrays.update(
            {
                "execution_timestamps_s": joint_plan.timestamps_s,
                "execution_target_joints": joint_plan.target_joints,
                "execution_phases": joint_plan.phases,
                "execution_draw_indices": joint_plan.draw_indices,
                "sample_times_s": execution.sample_times,
                "executed_tcp": execution.executed_tcp,
                "executed_tcp_rotation": execution.executed_tcp_rotation,
                "executed_joints": execution.executed_joints,
                "executed_joint_velocities": (
                    execution.executed_joint_velocities
                ),
                "actuator_commands": execution.actuator_commands,
                "contact_active": execution.contact_active,
                "contact_position": execution.contact_position,
                "solver_penetration": execution.solver_penetration,
                "contact_force": execution.contact_force,
                "contact_duration": execution.contact_duration,
                "ink_trace_xyz": execution.ink_trace_xyz,
                "physics_step_index": execution.physics_step_index,
                "physics_timestamps_s": execution.physics_timestamps,
                "physics_trial_index": execution.physics_trial_index,
                "physics_phases": execution.physics_phases,
                "physics_contact_active": execution.physics_contact_active,
                "physics_total_normal_contact_force_n": (
                    execution.physics_total_normal_contact_force
                ),
                "physics_solver_penetration_m": (
                    execution.physics_solver_penetration
                ),
                "physics_contact_trial_index": (
                    execution.contact_trial_index
                ),
                "physics_contact_step_index": execution.contact_step_index,
                "physics_contact_pairs": execution.contact_pairs,
                "physics_contact_positions_m": (
                    execution.physics_contact_positions
                ),
                "physics_normal_contact_forces_n": (
                    execution.physics_normal_contact_forces
                ),
                "physics_solver_contact_distances_m": (
                    execution.physics_solver_contact_distances
                ),
                "physics_per_contact_penetrations_m": (
                    execution.physics_per_contact_penetrations
                ),
            }
        )
    return summary, arrays


def save_validation_output(
    directory,
    config: Mapping[str, Any],
    summary: Mapping[str, Any],
    arrays: Mapping[str, np.ndarray],
) -> Path:
    """Save the resolved config, JSON summary, and all validation arrays."""
    output = Path(directory).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "validation_arrays.npz", **arrays)
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output / "resolved_config.yaml").write_text(
        yaml.safe_dump(dict(config), sort_keys=False),
        encoding="utf-8",
    )
    return output
