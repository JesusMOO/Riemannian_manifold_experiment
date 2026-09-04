"""Damped-least-squares IK for position and pen-axis alignment."""

from collections.abc import Sequence
from dataclasses import dataclass

import mujoco
import numpy as np

from .tcp import TcpKinematics


@dataclass(frozen=True)
class IKResult:
    """Numerical IK result with an explicit success flag."""

    q: np.ndarray
    success: bool
    position_error: float
    normal_error: float | None
    iterations: int
    message: str


def _normalize(vector: np.ndarray, name: str) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError(f"{name} must be a finite non-zero vector")
    return vector / norm


def _skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def _joint_addresses(
    model: mujoco.MjModel,
    joint_names: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    joint_ids = []
    qpos_addresses = []
    dof_addresses = []
    for name in joint_names:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint_id < 0:
            raise ValueError(f"IK joint does not exist: {name}")
        joint_type = model.jnt_type[joint_id]
        if joint_type not in (
            mujoco.mjtJoint.mjJNT_HINGE,
            mujoco.mjtJoint.mjJNT_SLIDE,
        ):
            raise ValueError(f"IK joint must be one-DoF: {name}")
        joint_ids.append(joint_id)
        qpos_addresses.append(model.jnt_qposadr[joint_id])
        dof_addresses.append(model.jnt_dofadr[joint_id])
    return (
        np.asarray(joint_ids, dtype=int),
        np.asarray(qpos_addresses, dtype=int),
        np.asarray(dof_addresses, dtype=int),
    )


def _clamp_joint_limits(
    model: mujoco.MjModel,
    qpos: np.ndarray,
    joint_ids: np.ndarray,
    qpos_addresses: np.ndarray,
) -> None:
    for joint_id, qpos_address in zip(joint_ids, qpos_addresses):
        if model.jnt_limited[joint_id]:
            low, high = model.jnt_range[joint_id]
            qpos[qpos_address] = np.clip(qpos[qpos_address], low, high)


def solve_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    target_position,
    target_normal=None,
    seed=None,
    *,
    joint_names: Sequence[str] | None = None,
    tcp: TcpKinematics | None = None,
    max_iterations: int = 120,
    position_tolerance: float = 8e-4,
    normal_tolerance: float = 0.08,
    damping: float = 0.002,
    step_scale: float = 0.7,
    max_step: float = 0.16,
    normal_weight: float = 0.035,
) -> IKResult:
    """Solve local IK while restoring the caller's MuJoCo state afterward.

    Position is always constrained. If ``target_normal`` is supplied, the
    canonical pen +Z axis is aligned with it while leaving roll about that axis
    unconstrained. The returned ``q`` has shape ``[nq]``.
    """
    target_position = np.asarray(target_position, dtype=float)
    if target_position.shape != (3,) or not np.all(np.isfinite(target_position)):
        raise ValueError("target_position must have shape (3,) and be finite")
    normal = None
    if target_normal is not None:
        normal = _normalize(np.asarray(target_normal, dtype=float), "target_normal")

    if joint_names is None:
        joint_names = tuple(
            name
            for name in (
                "shoulder_pan",
                "shoulder_lift",
                "elbow_flex",
                "wrist_flex",
                "wrist_roll",
            )
            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) >= 0
        )
    if not joint_names:
        raise ValueError("joint_names must contain at least one joint")

    if max_iterations <= 0:
        raise ValueError("max_iterations must be greater than zero")
    for value, name in (
        (position_tolerance, "position_tolerance"),
        (normal_tolerance, "normal_tolerance"),
        (damping, "damping"),
        (step_scale, "step_scale"),
        (max_step, "max_step"),
        (normal_weight, "normal_weight"),
    ):
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and greater than zero")

    tcp = TcpKinematics(model) if tcp is None else tcp
    joint_ids, qpos_addresses, dof_addresses = _joint_addresses(
        model,
        joint_names,
    )

    original_qpos = data.qpos.copy()
    original_qvel = data.qvel.copy()
    original_ctrl = data.ctrl.copy()
    original_time = float(data.time)
    if seed is None:
        q = original_qpos.copy()
    else:
        q = np.asarray(seed, dtype=float).copy()
        if q.shape != (model.nq,) or not np.all(np.isfinite(q)):
            raise ValueError(f"seed must have shape ({model.nq},) and be finite")
    _clamp_joint_limits(model, q, joint_ids, qpos_addresses)

    jac_pos = np.zeros((3, model.nv), dtype=float)
    jac_rot = np.zeros((3, model.nv), dtype=float)
    position_error = float("inf")
    normal_error: float | None = None
    success = False
    iterations = 0

    try:
        for iterations in range(1, max_iterations + 1):
            data.qpos[:] = q
            data.qvel[:] = 0.0
            mujoco.mj_forward(model, data)

            position = tcp.get_tcp_position(data)
            axis = tcp.get_pen_axis(data)
            position_residual = target_position - position
            position_error = float(np.linalg.norm(position_residual))

            mujoco.mj_jacSite(
                model,
                data,
                jac_pos,
                jac_rot,
                tcp.site_id,
            )
            selected_pos_jac = jac_pos[:, dof_addresses]

            if normal is None:
                normal_error = None
                residual = position_residual
                jacobian = selected_pos_jac
                converged = position_error <= position_tolerance
            else:
                cosine = float(np.clip(np.dot(axis, normal), -1.0, 1.0))
                normal_error = float(np.arccos(cosine))
                axis_jac = -_skew(axis) @ jac_rot[:, dof_addresses]
                residual = np.concatenate(
                    (position_residual, normal_weight * (normal - axis))
                )
                jacobian = np.vstack(
                    (selected_pos_jac, normal_weight * axis_jac)
                )
                converged = (
                    position_error <= position_tolerance
                    and normal_error <= normal_tolerance
                )

            if converged:
                success = True
                break

            system = jacobian @ jacobian.T
            system.flat[:: system.shape[0] + 1] += damping * damping
            delta = jacobian.T @ np.linalg.solve(system, residual)
            delta *= step_scale
            delta = np.clip(delta, -max_step, max_step)
            if not np.all(np.isfinite(delta)):
                break
            q[qpos_addresses] += delta
            _clamp_joint_limits(model, q, joint_ids, qpos_addresses)
    finally:
        data.qpos[:] = original_qpos
        data.qvel[:] = original_qvel
        data.ctrl[:] = original_ctrl
        data.time = original_time
        mujoco.mj_forward(model, data)

    message = "converged" if success else "maximum iterations or stalled"
    return IKResult(
        q=q.copy(),
        success=success,
        position_error=position_error,
        normal_error=normal_error,
        iterations=iterations,
        message=message,
    )
