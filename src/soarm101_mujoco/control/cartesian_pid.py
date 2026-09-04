"""Discrete Cartesian PID feedback for the kinematic FK comparison baseline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..kinematics.dh import StandardDHPenKinematics


def _finite_trajectory(value, shape, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must have finite shape {shape}")
    return array


def _limit_vector_norm(vector: np.ndarray, maximum: float) -> tuple[np.ndarray, bool]:
    norm = float(np.linalg.norm(vector))
    if norm <= maximum:
        return vector.copy(), False
    return vector * (maximum / norm), True


@dataclass(frozen=True)
class CartesianPIDTrajectoryResult:
    """One complete 200-knot within-trajectory PID execution command."""

    nominal_joint_positions_rad: np.ndarray
    nominal_joint_increment_rad: np.ndarray
    pre_feedback_joint_positions_rad: np.ndarray
    measured_pre_feedback_output_xyz_m: np.ndarray
    feedback_error_xyz_m: np.ndarray
    proportional_term_xyz_m: np.ndarray
    integral_state_xyz_m_knot: np.ndarray
    integral_term_xyz_m: np.ndarray
    derivative_state_xyz_m_per_knot: np.ndarray
    derivative_term_xyz_m: np.ndarray
    unsaturated_feedback_xyz_m: np.ndarray
    feedback_correction_xyz_m: np.ndarray
    feedback_saturated: np.ndarray
    joint_correction_rad: np.ndarray
    joint_correction_saturated: np.ndarray
    commanded_joint_positions_rad: np.ndarray
    measured_post_feedback_output_xyz_m: np.ndarray
    pre_feedback_joint_limit_clipped: np.ndarray
    joint_limit_clipped: np.ndarray


class ResolvedRateCartesianPID:
    """PID in pen-tip XYZ with a damped-Jacobian joint correction.

    The canonical knot index is the discrete controller clock.  This is a
    kinematic path-feedback baseline rather than an actuator-time controller.
    It is executed once and has no trial-domain learning state.
    """

    def __init__(
        self,
        kinematics: StandardDHPenKinematics,
        *,
        kp: float,
        ki: float,
        kd: float,
        canonical_step: float,
        integral_state_limit_m_knot: float,
        maximum_cartesian_correction_m: float,
        jacobian_damping: float,
        maximum_joint_correction_rad: float,
    ):
        self.kinematics = kinematics
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.canonical_step = float(canonical_step)
        self.integral_state_limit = float(integral_state_limit_m_knot)
        self.maximum_cartesian_correction = float(maximum_cartesian_correction_m)
        self.jacobian_damping = float(jacobian_damping)
        self.maximum_joint_correction = float(maximum_joint_correction_rad)
        parameters = np.asarray(
            [
                self.kp,
                self.ki,
                self.kd,
                self.canonical_step,
                self.integral_state_limit,
                self.maximum_cartesian_correction,
                self.jacobian_damping,
                self.maximum_joint_correction,
            ]
        )
        if not np.all(np.isfinite(parameters)):
            raise ValueError("PID parameters must be finite")
        if min(self.kp, self.ki, self.kd) < 0.0:
            raise ValueError("PID gains must be non-negative")
        if self.kp + self.ki + self.kd <= 0.0:
            raise ValueError("at least one PID gain must be positive")
        if min(parameters[3:]) <= 0.0:
            raise ValueError("PID step, limits, and damping must be positive")

    def execute(
        self,
        nominal_joint_positions_rad,
        desired_output_xyz_m,
        output_evaluator: Callable[[np.ndarray], np.ndarray],
    ) -> CartesianPIDTrajectoryResult:
        """Execute one sequential path-feedback pass with zeroed PID state.

        ``output_evaluator`` is called before and after the feedback correction
        at every canonical knot.  The corrected joint state is propagated to
        the next knot together with the next nominal joint increment.  This is
        one within-trajectory closed-loop execution, not trial-domain ILC.
        """
        nominal = _finite_trajectory(
            nominal_joint_positions_rad, (200, 5), "nominal_joint_positions_rad"
        )
        desired = _finite_trajectory(
            desired_output_xyz_m, (200, 3), "desired_output_xyz_m"
        )
        if not callable(output_evaluator):
            raise TypeError("output_evaluator must be callable")

        nominal_increment = np.zeros_like(nominal)
        nominal_increment[1:] = nominal[1:] - nominal[:-1]
        pre_feedback = np.empty((200, 5), dtype=float)
        measured_pre_feedback = np.empty((200, 3), dtype=float)
        measured_post_feedback = np.empty((200, 3), dtype=float)
        error = np.empty((200, 3), dtype=float)
        proportional = np.empty((200, 3), dtype=float)
        integral_state = np.empty((200, 3), dtype=float)
        integral_term = np.empty((200, 3), dtype=float)
        derivative_state = np.empty((200, 3), dtype=float)
        derivative_term = np.empty((200, 3), dtype=float)
        unsaturated = np.empty((200, 3), dtype=float)
        feedback = np.empty((200, 3), dtype=float)
        feedback_saturated = np.zeros(200, dtype=bool)
        joint_correction = np.empty((200, 5), dtype=float)
        joint_correction_saturated = np.zeros(200, dtype=bool)
        commanded = np.empty((200, 5), dtype=float)
        pre_feedback_joint_limit_clipped = np.zeros(200, dtype=bool)
        joint_limit_clipped = np.zeros(200, dtype=bool)

        accumulated = np.zeros(3, dtype=float)
        previous_error = None
        identity = np.eye(3)
        lower = self.kinematics.joint_limits[:, 0]
        upper = self.kinematics.joint_limits[:, 1]
        for index in range(200):
            if index == 0:
                unconstrained_pre_feedback = nominal[index]
            else:
                unconstrained_pre_feedback = (
                    commanded[index - 1] + nominal_increment[index]
                )
            pre_feedback[index] = np.clip(
                unconstrained_pre_feedback, lower, upper
            )
            pre_feedback_joint_limit_clipped[index] = not np.array_equal(
                pre_feedback[index], unconstrained_pre_feedback
            )
            measured_pre_feedback[index] = _finite_trajectory(
                output_evaluator(pre_feedback[index].copy()),
                (3,),
                f"output_evaluator pre-feedback result at knot {index + 1}",
            )
            error[index] = desired[index] - measured_pre_feedback[index]
            proportional[index] = self.kp * error[index]

            accumulated += error[index] * self.canonical_step
            accumulated, _ = _limit_vector_norm(
                accumulated, self.integral_state_limit
            )
            integral_state[index] = accumulated
            integral_term[index] = self.ki * accumulated
            if previous_error is None:
                derivative = np.zeros(3, dtype=float)
            else:
                derivative = (
                    error[index] - previous_error
                ) / self.canonical_step
            derivative_state[index] = derivative
            derivative_term[index] = self.kd * derivative
            previous_error = error[index].copy()

            raw_feedback = (
                proportional[index]
                + integral_term[index]
                + derivative_term[index]
            )
            unsaturated[index] = raw_feedback
            limited_feedback, feedback_saturated[index] = _limit_vector_norm(
                raw_feedback, self.maximum_cartesian_correction
            )
            feedback[index] = limited_feedback

            jacobian = self.kinematics.position_jacobians(
                pre_feedback[index : index + 1]
            )[0]
            gram = jacobian @ jacobian.T
            delta = jacobian.T @ np.linalg.solve(
                gram + self.jacobian_damping**2 * identity,
                limited_feedback,
            )
            delta, joint_correction_saturated[index] = _limit_vector_norm(
                delta, self.maximum_joint_correction
            )
            unconstrained = pre_feedback[index] + delta
            commanded[index] = np.clip(unconstrained, lower, upper)
            joint_limit_clipped[index] = not np.array_equal(
                commanded[index], unconstrained
            )
            joint_correction[index] = commanded[index] - pre_feedback[index]
            measured_post_feedback[index] = _finite_trajectory(
                output_evaluator(commanded[index].copy()),
                (3,),
                f"output_evaluator post-feedback result at knot {index + 1}",
            )

        return CartesianPIDTrajectoryResult(
            nominal_joint_positions_rad=nominal.copy(),
            nominal_joint_increment_rad=nominal_increment,
            pre_feedback_joint_positions_rad=pre_feedback,
            measured_pre_feedback_output_xyz_m=measured_pre_feedback,
            feedback_error_xyz_m=error,
            proportional_term_xyz_m=proportional,
            integral_state_xyz_m_knot=integral_state,
            integral_term_xyz_m=integral_term,
            derivative_state_xyz_m_per_knot=derivative_state,
            derivative_term_xyz_m=derivative_term,
            unsaturated_feedback_xyz_m=unsaturated,
            feedback_correction_xyz_m=feedback,
            feedback_saturated=feedback_saturated,
            joint_correction_rad=joint_correction,
            joint_correction_saturated=joint_correction_saturated,
            commanded_joint_positions_rad=commanded,
            measured_post_feedback_output_xyz_m=measured_post_feedback,
            pre_feedback_joint_limit_clipped=pre_feedback_joint_limit_clipped,
            joint_limit_clipped=joint_limit_clipped,
        )
