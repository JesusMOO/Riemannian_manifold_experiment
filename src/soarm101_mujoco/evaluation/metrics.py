"""Physical simulation metrics; no paper optimizer loss is defined here."""

from dataclasses import asdict, dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class SimulationMetrics:
    """Summary of one attempted surface-trajectory execution."""

    tcp_rmse_m: float | None
    contact_ratio: float | None
    max_solver_penetration_m: float | None
    mean_solver_penetration_m: float | None
    ik_success_ratio: float
    joint_limit_violation: bool | None
    execution_success: bool

    def as_dict(self) -> dict:
        return asdict(self)


def tcp_rmse(target, executed) -> float:
    """Return point-wise 3D TCP RMSE in metres."""
    target = np.asarray(target, dtype=float)
    executed = np.asarray(executed, dtype=float)
    if target.shape != executed.shape or target.ndim != 2 or target.shape[1] != 3:
        raise ValueError("target and executed TCP must both have shape (T, 3)")
    if len(target) == 0:
        raise ValueError("TCP arrays must not be empty")
    return float(np.sqrt(np.mean(np.sum((target - executed) ** 2, axis=1))))


def joint_limit_violation(model: mujoco.MjModel, qpos, tolerance=1e-9) -> bool:
    """Report whether recorded one-DoF joints exceed model limits."""
    qpos = np.asarray(qpos, dtype=float)
    if qpos.ndim != 2 or qpos.shape[1] != model.nq:
        raise ValueError(f"qpos must have shape (T, {model.nq})")
    for joint_id in range(model.njnt):
        if not model.jnt_limited[joint_id]:
            continue
        if model.jnt_type[joint_id] not in (
            mujoco.mjtJoint.mjJNT_HINGE,
            mujoco.mjtJoint.mjJNT_SLIDE,
        ):
            continue
        address = model.jnt_qposadr[joint_id]
        low, high = model.jnt_range[joint_id]
        values = qpos[:, address]
        if np.any(values < low - tolerance) or np.any(values > high + tolerance):
            return True
    return False


def build_metrics(model, target_tcp, ik_results, execution=None) -> SimulationMetrics:
    """Build metrics from real solver/physics output without inventing fields."""
    successes = np.asarray([result.success for result in ik_results], dtype=float)
    ik_ratio = float(np.mean(successes)) if successes.size else 0.0
    if execution is None:
        return SimulationMetrics(
            tcp_rmse_m=None,
            contact_ratio=None,
            max_solver_penetration_m=None,
            mean_solver_penetration_m=None,
            ik_success_ratio=ik_ratio,
            joint_limit_violation=None,
            execution_success=False,
        )

    contact_active = np.asarray(execution.contact_active, dtype=bool)
    if contact_active.shape != (200,):
        raise ValueError("contact ratio requires exactly 200 canonical samples")
    penetration = np.asarray(execution.solver_penetration, dtype=float)
    return SimulationMetrics(
        tcp_rmse_m=tcp_rmse(target_tcp, execution.executed_tcp),
        contact_ratio=float(np.count_nonzero(contact_active) / 200),
        max_solver_penetration_m=(
            float(np.max(penetration)) if penetration.size else 0.0
        ),
        mean_solver_penetration_m=(
            float(np.mean(penetration)) if penetration.size else 0.0
        ),
        ik_success_ratio=ik_ratio,
        joint_limit_violation=joint_limit_violation(
            model,
            execution.executed_joints,
        ),
        execution_success=bool(
            ik_ratio == 1.0
            and np.all(np.isfinite(execution.executed_joints))
            and np.all(np.isfinite(execution.executed_tcp))
            and not joint_limit_violation(model, execution.executed_joints)
        ),
    )
