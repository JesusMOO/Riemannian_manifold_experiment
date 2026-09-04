"""Euclidean Adam-ILC driven by ambient chordal tracking error."""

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


@dataclass(frozen=True)
class EuclideanAdamILCStepResult:
    """One Adam update from trial command ``Q_k`` to ``Q_{k+1}``."""

    optimizer_iteration: int
    learning_rate_m: float
    chordal_error_xyz_m: np.ndarray
    euclidean_gradient_xyz_m: np.ndarray
    previous_first_moment_xyz_m: np.ndarray
    previous_second_moment_xyz_m2: np.ndarray
    first_moment_xyz_m: np.ndarray
    second_moment_xyz_m2: np.ndarray
    bias_corrected_first_moment_xyz_m: np.ndarray
    bias_corrected_second_moment_xyz_m2: np.ndarray
    unsaturated_ambient_adam_step_xyz_m: np.ndarray
    ambient_adam_step_xyz_m: np.ndarray
    ambient_adam_step_saturated: np.ndarray
    joint_update_rad: np.ndarray
    joint_update_saturated: np.ndarray
    next_joint_positions_rad: np.ndarray
    joint_limit_clipped: np.ndarray


class AmbientChordalEuclideanAdamILC:
    """Paper-semantic Euclidean Adam baseline adapted to a joint-input FK plant.

    Adam is applied coordinate-wise to the ambient Cartesian chordal-error
    gradient.  The resulting R3 command step is mapped once through the
    damped pen-position Jacobian inverse because the shared SO-ARM101 plant
    accepts R5 joint configurations.  No manifold projection or retraction is
    performed.
    """

    def __init__(
        self,
        kinematics: StandardDHPenKinematics,
        *,
        learning_rate_m: float,
        beta1: float,
        beta2: float,
        epsilon_m: float,
        maximum_ambient_update_m: float,
        jacobian_damping: float,
        maximum_joint_update_rad: float,
        endpoint_closure: bool = True,
    ):
        self.kinematics = kinematics
        self.learning_rate_m = float(learning_rate_m)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.epsilon_m = float(epsilon_m)
        self.maximum_ambient_update_m = float(maximum_ambient_update_m)
        self.jacobian_damping = float(jacobian_damping)
        self.maximum_joint_update_rad = float(maximum_joint_update_rad)
        self.endpoint_closure = bool(endpoint_closure)
        parameters = np.asarray(
            [
                self.learning_rate_m,
                self.beta1,
                self.beta2,
                self.epsilon_m,
                self.maximum_ambient_update_m,
                self.jacobian_damping,
                self.maximum_joint_update_rad,
            ],
            dtype=float,
        )
        if not np.all(np.isfinite(parameters)):
            raise ValueError("Euclidean Adam-ILC parameters must be finite")
        if min(
            self.learning_rate_m,
            self.epsilon_m,
            self.maximum_ambient_update_m,
            self.jacobian_damping,
            self.maximum_joint_update_rad,
        ) <= 0.0:
            raise ValueError("Euclidean Adam-ILC scales must be positive")
        if not 0.0 <= self.beta1 < 1.0 or not 0.0 <= self.beta2 < 1.0:
            raise ValueError("beta1 and beta2 must lie in [0, 1)")
        self._iteration = 0
        self._first_moment = np.zeros((200, 3), dtype=float)
        self._second_moment = np.zeros((200, 3), dtype=float)

    @property
    def iteration(self) -> int:
        return self._iteration

    def step(
        self,
        joint_positions_rad,
        measured_output_xyz_m,
        desired_output_xyz_m,
    ) -> EuclideanAdamILCStepResult:
        joints = _finite(joint_positions_rad, (200, 5), "joint_positions_rad")
        measured = _finite(
            measured_output_xyz_m, (200, 3), "measured_output_xyz_m"
        )
        desired = _finite(
            desired_output_xyz_m, (200, 3), "desired_output_xyz_m"
        )

        # Conventional Adam minimizes 1/2 ||y-y_des||^2.  Therefore the
        # gradient sign is measured-desired and the command step is negative.
        chordal_error = desired - measured
        gradient = measured - desired
        previous_first = self._first_moment.copy()
        previous_second = self._second_moment.copy()
        self._iteration += 1
        self._first_moment = (
            self.beta1 * previous_first + (1.0 - self.beta1) * gradient
        )
        self._second_moment = (
            self.beta2 * previous_second + (1.0 - self.beta2) * gradient**2
        )
        first_hat = self._first_moment / (1.0 - self.beta1**self._iteration)
        second_hat = self._second_moment / (1.0 - self.beta2**self._iteration)
        raw_ambient_step = -self.learning_rate_m * first_hat / (
            np.sqrt(second_hat) + self.epsilon_m
        )
        ambient_step, ambient_saturated = _limit_rows(
            raw_ambient_step, self.maximum_ambient_update_m
        )

        jacobians = self.kinematics.position_jacobians(joints)
        identity = np.eye(3)
        joint_update = np.empty((200, 5), dtype=float)
        for index, jacobian in enumerate(jacobians):
            joint_update[index] = jacobian.T @ np.linalg.solve(
                jacobian @ jacobian.T + self.jacobian_damping**2 * identity,
                ambient_step[index],
            )
        joint_update, joint_saturated = _limit_rows(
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
            joint_saturated[-1] = joint_saturated[0]
            joint_limit_clipped[-1] = joint_limit_clipped[0]

        return EuclideanAdamILCStepResult(
            optimizer_iteration=self._iteration,
            learning_rate_m=self.learning_rate_m,
            chordal_error_xyz_m=chordal_error,
            euclidean_gradient_xyz_m=gradient,
            previous_first_moment_xyz_m=previous_first,
            previous_second_moment_xyz_m2=previous_second,
            first_moment_xyz_m=self._first_moment.copy(),
            second_moment_xyz_m2=self._second_moment.copy(),
            bias_corrected_first_moment_xyz_m=first_hat,
            bias_corrected_second_moment_xyz_m2=second_hat,
            unsaturated_ambient_adam_step_xyz_m=raw_ambient_step,
            ambient_adam_step_xyz_m=ambient_step,
            ambient_adam_step_saturated=ambient_saturated,
            joint_update_rad=joint_update,
            joint_update_saturated=joint_saturated,
            next_joint_positions_rad=next_joints,
            joint_limit_clipped=joint_limit_clipped,
        )
