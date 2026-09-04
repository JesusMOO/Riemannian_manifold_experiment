"""Public surface trajectory to MuJoCo physical rollout pipeline."""

from dataclasses import dataclass

import numpy as np

from ..control.joint_controller import JointController
from ..control.trajectory_executor import (
    TrajectoryExecutionResult,
    TrajectoryExecutor,
)
from ..evaluation.metrics import SimulationMetrics, build_metrics
from ..kinematics.ik import IKResult, solve_ik
from .surface import (
    surface_normal_xyz,
    surface_uv_to_xyz,
    transform_surface_to_world,
)


@dataclass(frozen=True)
class RolloutResult:
    """Structured output from one surface trajectory attempt."""

    surface_uv: np.ndarray
    timestamps: np.ndarray
    target_tcp: np.ndarray
    target_normals: np.ndarray
    target_joints: np.ndarray
    ik_results: tuple[IKResult, ...]
    execution: TrajectoryExecutionResult | None
    metrics: SimulationMetrics

    @property
    def executed_tcp(self):
        return None if self.execution is None else self.execution.executed_tcp

    @property
    def executed_joints(self):
        return None if self.execution is None else self.execution.executed_joints

    @property
    def ink_trace_xyz(self):
        return None if self.execution is None else self.execution.ink_trace_xyz


def ik_options_from_config(config: dict) -> dict:
    """Return the centralized numerical IK options from one resolved config."""
    ik = config.get("ik", {})
    return {
        "max_iterations": int(ik.get("max_iterations", 120)),
        "position_tolerance": float(ik.get("position_tolerance_m", 8e-4)),
        "normal_tolerance": float(ik.get("normal_tolerance_rad", 0.08)),
        "damping": float(ik.get("damping", 0.002)),
        "step_scale": float(ik.get("step_scale", 0.7)),
        "max_step": float(ik.get("max_step_rad", 0.16)),
        "normal_weight": float(ik.get("normal_weight_m", 0.035)),
    }


def rollout(simulator, surface_uv, timestamps) -> RolloutResult:
    """Map ``surface_uv[T,2]`` through IK and the centralized physics executor."""
    uv = np.asarray(surface_uv, dtype=float)
    times = np.asarray(timestamps, dtype=float)
    if times.ndim != 1 or uv.ndim != 2 or len(times) != len(uv):
        raise ValueError("surface_uv[T,2] and timestamps[T] must have matching T")
    if len(times) < 1 or np.any(np.diff(times) <= 0.0):
        raise ValueError("timestamps must be non-empty and strictly increasing")

    surface = simulator.config["surface"]
    axes = np.asarray(surface["axes_m"], dtype=float)
    local_points = surface_uv_to_xyz(uv, axes)
    local_normals = surface_normal_xyz(local_points, axes)
    pose = surface.get("chart_pose", surface.get("pose"))
    if not isinstance(pose, dict):
        raise ValueError("surface.chart_pose must be calibrated before rollout")
    target_tcp, target_normals = transform_surface_to_world(
        local_points,
        local_normals,
        pose["position_m"],
        pose["quaternion_wxyz"],
    )
    normal_offset = float(
        simulator.config.get("trajectory", {}).get("normal_offset_m", 0.0)
    )
    if not np.isfinite(normal_offset):
        raise ValueError("trajectory.normal_offset_m must be finite")
    target_tcp = target_tcp + normal_offset * target_normals

    simulator.reset()
    seed = simulator.data.qpos.copy()
    ik_results = []
    target_joints = []
    joint_names = tuple(simulator.config["robot"]["arm_joint_names"])
    for position, normal in zip(target_tcp, target_normals):
        result = solve_ik(
            simulator.model,
            simulator.data,
            position,
            target_normal=normal,
            seed=seed,
            joint_names=joint_names,
            tcp=simulator.tcp,
            **ik_options_from_config(simulator.config),
        )
        ik_results.append(result)
        target_joints.append(result.q)
        if result.success:
            seed = result.q

    target_joints_array = np.asarray(target_joints, dtype=float)
    if not all(result.success for result in ik_results):
        execution = None
    else:
        controller = JointController(
            simulator.model,
            simulator.data,
            joint_names=simulator.config["robot"]["controlled_joint_names"],
        )
        executor = TrajectoryExecutor(
            simulator,
            controller,
            control_period=float(simulator.config["control"]["period_s"]),
        )
        execution = executor.execute(target_joints_array, times, reset=True)

    metrics = build_metrics(
        simulator.model,
        target_tcp,
        tuple(ik_results),
        execution,
    )
    return RolloutResult(
        surface_uv=uv.copy(),
        timestamps=times.copy(),
        target_tcp=target_tcp,
        target_normals=target_normals,
        target_joints=target_joints_array,
        ik_results=tuple(ik_results),
        execution=execution,
        metrics=metrics,
    )
