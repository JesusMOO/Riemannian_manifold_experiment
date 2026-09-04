"""PD-type ILC driven by ambient chordal pen-tip tracking errors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..kinematics.dh import StandardDHPenKinematics


def _finite(value, shape, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must have finite shape {shape}")
    return array


def _limit_rows(vectors: np.ndarray, maximum: float) -> tuple[np.ndarray, np.ndarray]:
    result = np.asarray(vectors, dtype=float).copy()
    norms = np.linalg.norm(result, axis=1)
    saturated = norms > maximum
    if np.any(saturated):
        result[saturated] *= (maximum / norms[saturated])[:, None]
    return result, saturated


def _periodic_central_derivative(values: np.ndarray, step: float) -> np.ndarray:
    """Differentiate an endpoint-duplicated closed 200-knot trajectory."""
    derivative = np.empty_like(values)
    derivative[1:-1] = (values[2:] - values[:-2]) / (2.0 * step)
    derivative[0] = (values[1] - values[-2]) / (2.0 * step)
    derivative[-1] = derivative[0]
    return derivative


@dataclass(frozen=True)
class PDILCStepResult:
    """One across-trial update from ``Q_k`` to ``Q_{k+1}``."""

    chordal_error_xyz_m: np.ndarray
    chordal_error_derivative_xyz_m_per_knot: np.ndarray
    proportional_learning_term_xyz_m: np.ndarray
    derivative_learning_term_xyz_m: np.ndarray
    unsaturated_ambient_learning_signal_xyz_m: np.ndarray
    ambient_learning_signal_xyz_m: np.ndarray
    ambient_learning_signal_saturated: np.ndarray
    joint_update_rad: np.ndarray
    joint_update_saturated: np.ndarray
    next_joint_positions_rad: np.ndarray
    joint_limit_clipped: np.ndarray


class AmbientChordalPDILC:
    """Robot-adapted PD-ILC with no manifold projection or retraction.

    The paper-level learning signal lives in ambient XYZ.  The current robot
    accepts joint configurations, so a damped position-Jacobian inverse maps
    that signal to the actual across-trial joint-command update.
    """

    def __init__(
        self,
        kinematics: StandardDHPenKinematics,
        *,
        learning_gain_p: float,
        learning_gain_d: float,
        canonical_step: float,
        maximum_ambient_update_m: float,
        jacobian_damping: float,
        maximum_joint_update_rad: float,
        endpoint_closure: bool = True,
    ):
        self.kinematics = kinematics
        self.learning_gain_p = float(learning_gain_p)
        self.learning_gain_d = float(learning_gain_d)
        self.canonical_step = float(canonical_step)
        self.maximum_ambient_update_m = float(maximum_ambient_update_m)
        self.jacobian_damping = float(jacobian_damping)
        self.maximum_joint_update_rad = float(maximum_joint_update_rad)
        self.endpoint_closure = bool(endpoint_closure)
        parameters = np.asarray(
            [
                self.learning_gain_p,
                self.learning_gain_d,
                self.canonical_step,
                self.maximum_ambient_update_m,
                self.jacobian_damping,
                self.maximum_joint_update_rad,
            ]
        )
        if not np.all(np.isfinite(parameters)):
            raise ValueError("PD-ILC parameters must be finite")
        if min(self.learning_gain_p, self.learning_gain_d) < 0.0:
            raise ValueError("PD-ILC gains must be non-negative")
        if self.learning_gain_p + self.learning_gain_d <= 0.0:
            raise ValueError("at least one PD-ILC gain must be positive")
        if min(parameters[2:]) <= 0.0:
            raise ValueError("PD-ILC step, limits, and damping must be positive")

    def step(
        self,
        joint_positions_rad,
        measured_output_xyz_m,
        desired_output_xyz_m,
    ) -> PDILCStepResult:
        joints = _finite(joint_positions_rad, (200, 5), "joint_positions_rad")
        measured = _finite(
            measured_output_xyz_m, (200, 3), "measured_output_xyz_m"
        )
        desired = _finite(
            desired_output_xyz_m, (200, 3), "desired_output_xyz_m"
        )
        error = desired - measured
        derivative = _periodic_central_derivative(error, self.canonical_step)
        proportional = self.learning_gain_p * error
        derivative_term = self.learning_gain_d * derivative
        raw_signal = proportional + derivative_term
        signal, signal_saturated = _limit_rows(
            raw_signal, self.maximum_ambient_update_m
        )

        jacobians = self.kinematics.position_jacobians(joints)
        identity = np.eye(3)
        joint_update = np.empty((200, 5), dtype=float)
        for index, jacobian in enumerate(jacobians):
            joint_update[index] = jacobian.T @ np.linalg.solve(
                jacobian @ jacobian.T + self.jacobian_damping**2 * identity,
                signal[index],
            )
        joint_update, joint_update_saturated = _limit_rows(
            joint_update, self.maximum_joint_update_rad
        )
        lower = self.kinematics.joint_limits[:, 0]
        upper = self.kinematics.joint_limits[:, 1]
        unconstrained = joints + joint_update
        next_joints = np.clip(unconstrained, lower, upper)
        joint_limit_clipped = np.any(next_joints != unconstrained, axis=1)
        if self.endpoint_closure:
            next_joints[-1] = next_joints[0]
            joint_update[-1] = next_joints[-1] - joints[-1]
            joint_update_saturated[-1] = joint_update_saturated[0]
            joint_limit_clipped[-1] = joint_limit_clipped[0]

        return PDILCStepResult(
            chordal_error_xyz_m=error,
            chordal_error_derivative_xyz_m_per_knot=derivative,
            proportional_learning_term_xyz_m=proportional,
            derivative_learning_term_xyz_m=derivative_term,
            unsaturated_ambient_learning_signal_xyz_m=raw_signal,
            ambient_learning_signal_xyz_m=signal,
            ambient_learning_signal_saturated=signal_saturated,
            joint_update_rad=joint_update,
            joint_update_saturated=joint_update_saturated,
            next_joint_positions_rad=next_joints,
            joint_limit_clipped=joint_limit_clipped,
        )
