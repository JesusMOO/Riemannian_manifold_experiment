"""Sequential IK preflight for the no-algorithm Cartesian plan."""

from dataclasses import dataclass
from typing import Literal

import mujoco
import numpy as np

from ...drawing.rollout import ik_options_from_config
from ...kinematics.ik import IKResult, solve_ik
from .protocol import CartesianPlan


IKMode = Literal["position_only", "position_normal"]


@dataclass(frozen=True)
class IKPreflightResult:
    """One sequential local-IK attempt for every Cartesian target."""

    mode: str
    joints: np.ndarray
    success: np.ndarray
    position_error_m: np.ndarray
    normal_error_rad: np.ndarray
    iterations: np.ndarray
    messages: tuple[str, ...]

    @property
    def success_ratio(self) -> float:
        return float(np.mean(self.success)) if self.success.size else 0.0

    @property
    def all_success(self) -> bool:
        return bool(self.success.size and np.all(self.success))


def run_ik_preflight(
    simulator,
    plan: CartesianPlan,
    mode: IKMode,
) -> IKPreflightResult:
    """Solve the plan sequentially and measure achieved pen-axis alignment."""
    if mode not in ("position_only", "position_normal"):
        raise ValueError(f"unsupported IK preflight mode: {mode}")
    joint_names = tuple(simulator.config["robot"]["arm_joint_names"])
    options = ik_options_from_config(simulator.config)
    seed = simulator.data.qpos.copy()
    original_qpos = simulator.data.qpos.copy()
    original_qvel = simulator.data.qvel.copy()
    original_ctrl = simulator.data.ctrl.copy()
    original_time = float(simulator.data.time)

    results: list[IKResult] = []
    joints = []
    achieved_normal_error = []
    try:
        for target_position, target_normal in zip(
            plan.target_tcp,
            plan.target_normals,
        ):
            result = solve_ik(
                simulator.model,
                simulator.data,
                target_position,
                target_normal=(
                    target_normal if mode == "position_normal" else None
                ),
                seed=seed,
                joint_names=joint_names,
                tcp=simulator.tcp,
                **options,
            )
            results.append(result)
            joints.append(result.q)
            if np.all(np.isfinite(result.q)):
                seed = result.q
            simulator.data.qpos[:] = result.q
            simulator.data.qvel[:] = 0.0
            mujoco.mj_forward(simulator.model, simulator.data)
            axis = simulator.tcp.get_pen_axis(simulator.data)
            cosine = float(np.clip(np.dot(axis, target_normal), -1.0, 1.0))
            achieved_normal_error.append(float(np.arccos(cosine)))
    finally:
        simulator.data.qpos[:] = original_qpos
        simulator.data.qvel[:] = original_qvel
        simulator.data.ctrl[:] = original_ctrl
        simulator.data.time = original_time
        mujoco.mj_forward(simulator.model, simulator.data)

    return IKPreflightResult(
        mode=mode,
        joints=np.asarray(joints, dtype=float),
        success=np.asarray([result.success for result in results], dtype=bool),
        position_error_m=np.asarray(
            [result.position_error for result in results],
            dtype=float,
        ),
        normal_error_rad=np.asarray(achieved_normal_error, dtype=float),
        iterations=np.asarray(
            [result.iterations for result in results],
            dtype=int,
        ),
        messages=tuple(result.message for result in results),
    )
