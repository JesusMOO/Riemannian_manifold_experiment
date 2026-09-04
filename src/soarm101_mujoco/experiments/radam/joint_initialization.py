"""Offline-only construction of frozen feasible joint trajectories."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from ...drawing.surface import (
    surface_normal_xyz,
    surface_uv_to_xyz,
    transform_surface_to_world,
)
from ...kinematics.ik import solve_ik
from ...optimization.joint_manifold import ImplicitJointManifold
from .initialization import InitialTrajectory


@dataclass(frozen=True)
class InitialJointTrajectory:
    """One frozen ``Q1`` and its initialization-only inverse-solve diagnostics."""

    joint_positions_rad: np.ndarray
    intended_surface_xyz_m: np.ndarray
    fk_output_xyz_m: np.ndarray
    ik_success: np.ndarray
    ik_position_error_m: np.ndarray
    ik_iterations: np.ndarray
    post_retraction_constraint_residual: np.ndarray
    maximum_intended_shape_error_m: float


def _solver_settings(config: Mapping[str, Any]) -> Mapping[str, Any]:
    experiment = config.get("radam_experiment")
    if not isinstance(experiment, Mapping):
        raise ValueError("config requires radam_experiment mapping")
    settings = experiment.get("initialization_solver")
    if not isinstance(settings, Mapping):
        raise ValueError("radam_experiment requires initialization_solver mapping")
    if settings.get("role") != "offline_q1_generation_only":
        raise ValueError("initialization solver must be labelled offline_q1_generation_only")
    return settings


def build_initial_joint_trajectory(
    config: Mapping[str, Any],
    simulator,
    initial_surface: InitialTrajectory,
    manifold: ImplicitJointManifold,
) -> InitialJointTrajectory:
    """Create and retract ``Q1`` before the formal trial loop starts.

    Sequential position IK is intentionally confined to this function.  The
    returned joint trajectory is frozen and the 10 formal trials use FK only.
    """
    settings = _solver_settings(config)
    surface = config["surface"]
    axes = np.asarray(surface["axes_m"], dtype=float)
    pose = surface["chart_pose"]
    local = surface_uv_to_xyz(initial_surface.chart_uv, axes)
    local_normals = surface_normal_xyz(local, axes)
    intended_world, _ = transform_surface_to_world(
        local,
        local_normals,
        pose["position_m"],
        pose["quaternion_wxyz"],
    )
    if intended_world.shape != (200, 3):
        raise ValueError("initial joint trajectory requires 200 surface targets")

    seed = simulator.data.qpos.copy()
    joints = []
    success = []
    position_error = []
    iterations = []
    joint_names = tuple(config["robot"]["arm_joint_names"])
    for target in intended_world:
        result = solve_ik(
            simulator.model,
            simulator.data,
            target,
            seed=seed,
            joint_names=joint_names,
            tcp=simulator.tcp,
            max_iterations=int(settings["max_iterations"]),
            position_tolerance=float(settings["position_tolerance_m"]),
            damping=float(settings["damping"]),
            step_scale=float(settings["step_scale"]),
            max_step=float(settings["max_step_rad"]),
        )
        joints.append(result.q.copy())
        success.append(result.success)
        position_error.append(result.position_error)
        iterations.append(result.iterations)
        if not result.success:
            raise RuntimeError(
                "offline Q1 generation failed before formal trials: "
                f"sample={len(joints) - 1}, error={result.position_error:.6g} m"
            )
        seed = result.q.copy()

    joints = np.asarray(joints, dtype=float)
    joints[-1] = joints[0]
    projected = manifold.retract(joints, np.zeros_like(joints))
    if not projected.success:
        raise RuntimeError("offline Q1 joint-manifold projection failed")
    frozen = projected.joint_positions.copy()
    frozen[-1] = frozen[0]
    projected = manifold.retract(frozen, np.zeros_like(frozen))
    if not projected.success:
        raise RuntimeError("endpoint-closed Q1 failed the strict manifold constraint")
    output = manifold.kinematics.positions(projected.joint_positions)
    shape_error = np.linalg.norm(output - intended_world, axis=1)
    return InitialJointTrajectory(
        joint_positions_rad=projected.joint_positions.copy(),
        intended_surface_xyz_m=intended_world,
        fk_output_xyz_m=output,
        ik_success=np.asarray(success, dtype=bool),
        ik_position_error_m=np.asarray(position_error, dtype=float),
        ik_iterations=np.asarray(iterations, dtype=int),
        post_retraction_constraint_residual=projected.implicit_residual.copy(),
        maximum_intended_shape_error_m=float(np.max(shape_error)),
    )
