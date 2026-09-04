"""RAdam on the implicit joint manifold induced by pen-tip forward kinematics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..drawing.surface import quaternion_wxyz_to_rotation, surface_metric_tensor
from ..kinematics.dh import StandardDHPenKinematics


def _joint_trajectory(value, knot_count: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != (knot_count, 5) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must have finite shape ({knot_count}, 5)")
    return array


def _tie_endpoint(array: np.ndarray) -> np.ndarray:
    """Tie the duplicate endpoint used by the frozen 200-knot heart."""
    result = np.asarray(array, dtype=float).copy()
    average = 0.5 * (result[0] + result[-1])
    result[0] = average
    result[-1] = average
    return result


def _periodic_zero_phase_filter(
    vectors: np.ndarray, kernel: np.ndarray, passes: int
) -> np.ndarray:
    """Apply a symmetric non-causal ILC Q-filter to a closed trajectory."""
    result = np.asarray(vectors, dtype=float).copy()
    if passes == 0 or len(kernel) == 1:
        return result
    unique = result[:-1].copy()
    radius = len(kernel) // 2
    for _ in range(passes):
        filtered = np.zeros_like(unique)
        for index, weight in enumerate(kernel):
            filtered += weight * np.roll(unique, index - radius, axis=0)
        unique = filtered
    result[:-1] = unique
    result[-1] = unique[0]
    return result


class EllipsoidOutputGeometry:
    """Configured ellipsoid equation in the MuJoCo world frame."""

    def __init__(self, axes_m, position_m, quaternion_wxyz):
        self.axes = np.asarray(axes_m, dtype=float)
        self.position = np.asarray(position_m, dtype=float)
        if self.axes.shape != (3,) or np.any(self.axes <= 0.0):
            raise ValueError("ellipsoid axes_m must contain three positive values")
        if not np.all(np.isfinite(self.axes)):
            raise ValueError("ellipsoid axes_m must be finite")
        if self.position.shape != (3,) or not np.all(np.isfinite(self.position)):
            raise ValueError("ellipsoid position_m must contain three finite values")
        self.rotation = quaternion_wxyz_to_rotation(quaternion_wxyz)

    def local_points(self, world_points) -> np.ndarray:
        points = np.asarray(world_points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or not np.all(np.isfinite(points)):
            raise ValueError("world points must have finite shape (T, 3)")
        return (points - self.position) @ self.rotation

    def chart_coordinates(self, world_points) -> np.ndarray:
        """Return upper-chart ``(u, v)`` coordinates without projecting output."""
        local = self.local_points(world_points)
        uv = local[:, :2] / self.axes[:2]
        if np.any(np.sum(uv * uv, axis=1) >= 1.0):
            raise ValueError("output left the valid upper ellipsoid chart")
        if np.any(local[:, 2] <= 0.0):
            raise ValueError("output left the upper ellipsoid hemisphere")
        return uv

    def chart_world_jacobian(self) -> np.ndarray:
        """Return the constant Jacobian ``d(u,v)/d(world_xyz)``."""
        return np.diag(1.0 / self.axes[:2]) @ self.rotation.T[:2]

    def metric_tensors(self, chart_uv) -> np.ndarray:
        """Return the ellipsoid metric tensor at upper-chart coordinates."""
        return surface_metric_tensor(chart_uv, self.axes)

    def implicit_residual(self, world_points) -> np.ndarray:
        local = self.local_points(world_points)
        return np.sum((local / self.axes) ** 2, axis=1) - 1.0

    def world_gradients(self, world_points) -> np.ndarray:
        local = self.local_points(world_points)
        local_gradient = 2.0 * local / (self.axes * self.axes)
        return local_gradient @ self.rotation.T

    def signed_surface_distance_m(self, world_points) -> np.ndarray:
        """Return the first-order normal distance ``h / ||grad h||`` in metres."""
        residual = self.implicit_residual(world_points)
        gradient_norm = np.linalg.norm(self.world_gradients(world_points), axis=1)
        if np.any(gradient_norm <= np.finfo(float).tiny):
            raise ValueError("ellipsoid surface distance is undefined at its centre")
        return residual / gradient_norm

    def conformity_distance_m(self, world_points) -> np.ndarray:
        """Return ``|h| / ||grad h||``, a first-order surface distance in metres."""
        return np.abs(self.signed_surface_distance_m(world_points))

    def inward_surface_distance_m(self, world_points) -> np.ndarray:
        """Return first-order inward distance for the convention ``h < 0`` inside."""
        return np.maximum(0.0, -self.signed_surface_distance_m(world_points))


@dataclass(frozen=True)
class RetractionResult:
    """One joint-space Newton projection/retraction result."""

    joint_positions: np.ndarray
    success: bool
    iterations_per_knot: np.ndarray
    implicit_residual: np.ndarray
    minimum_joint_limit_margin_rad: float
    minimum_normal_norm: float


class ImplicitJointManifold:
    """The regular level set ``h(FK_pen(q)) = 0`` with a pullback joint metric."""

    def __init__(
        self,
        kinematics: StandardDHPenKinematics,
        output_geometry: EllipsoidOutputGeometry,
        *,
        projection_damping: float = 1.0e-12,
        regularity_tolerance: float = 1.0e-10,
        membership_tolerance: float = 1.0e-10,
        retraction_max_iterations: int = 20,
        metric_regularization: float = 1.0e-4,
    ):
        self.kinematics = kinematics
        self.output_geometry = output_geometry
        self.projection_damping = float(projection_damping)
        self.regularity_tolerance = float(regularity_tolerance)
        self.membership_tolerance = float(membership_tolerance)
        self.retraction_max_iterations = int(retraction_max_iterations)
        self.metric_regularization = float(metric_regularization)
        if not np.isfinite(self.projection_damping) or self.projection_damping < 0.0:
            raise ValueError("projection_damping must be finite and non-negative")
        if self.regularity_tolerance <= 0.0 or not np.isfinite(
            self.regularity_tolerance
        ):
            raise ValueError("regularity_tolerance must be positive and finite")
        if self.membership_tolerance <= 0.0 or not np.isfinite(
            self.membership_tolerance
        ):
            raise ValueError("membership_tolerance must be positive and finite")
        if self.retraction_max_iterations < 1:
            raise ValueError("retraction_max_iterations must be positive")
        if self.metric_regularization <= 0.0 or not np.isfinite(
            self.metric_regularization
        ):
            raise ValueError("metric_regularization must be positive and finite")

    def constraint(self, joint_positions) -> np.ndarray:
        return self.output_geometry.implicit_residual(
            self.kinematics.positions(joint_positions)
        )

    def normals(self, joint_positions, *, output_positions=None) -> np.ndarray:
        joints = np.asarray(joint_positions, dtype=float)
        outputs = (
            self.kinematics.positions(joints)
            if output_positions is None
            else np.asarray(output_positions, dtype=float)
        )
        jacobians = self.kinematics.position_jacobians(joints)
        gradients = self.output_geometry.world_gradients(outputs)
        return np.einsum("tji,tj->ti", jacobians, gradients)

    def chart_to_joint_jacobians(
        self, joint_positions, *, position_jacobians=None
    ) -> np.ndarray:
        """Return ``d(u,v)/dq`` for every joint-trajectory knot."""
        joints = np.asarray(joint_positions, dtype=float)
        jacobians = (
            self.kinematics.position_jacobians(joints)
            if position_jacobians is None
            else np.asarray(position_jacobians, dtype=float)
        )
        if jacobians.shape != (len(joints), 3, 5):
            raise ValueError("position jacobians must have shape (T, 3, 5)")
        return np.einsum(
            "ij,tjk->tik", self.output_geometry.chart_world_jacobian(), jacobians
        )

    def metric_matrices(
        self,
        joint_positions,
        *,
        output_positions=None,
        position_jacobians=None,
    ) -> np.ndarray:
        """Return regularized pullback metrics ``B^T G B + gamma I``."""
        joints = np.asarray(joint_positions, dtype=float)
        outputs = (
            self.kinematics.positions(joints)
            if output_positions is None
            else np.asarray(output_positions, dtype=float)
        )
        uv = self.output_geometry.chart_coordinates(outputs)
        chart_metric = self.output_geometry.metric_tensors(uv)
        chart_jacobian = self.chart_to_joint_jacobians(
            joints, position_jacobians=position_jacobians
        )
        metric = np.einsum(
            "tui,tuv,tvj->tij", chart_jacobian, chart_metric, chart_jacobian
        )
        metric += self.metric_regularization * np.eye(5)[None, :, :]
        return metric

    def inner_products(self, joint_positions, left, right) -> np.ndarray:
        """Return one pullback-metric inner product per trajectory knot."""
        joints = np.asarray(joint_positions, dtype=float)
        left_array = np.asarray(left, dtype=float)
        right_array = np.asarray(right, dtype=float)
        if (
            joints.shape != left_array.shape
            or joints.shape != right_array.shape
            or joints.ndim != 2
            or joints.shape[1] != 5
        ):
            raise ValueError("joint positions and vectors must have shape (T, 5)")
        metric = self.metric_matrices(joints)
        return np.einsum("ti,tij,tj->t", left_array, metric, right_array)

    def squared_norms(self, joint_positions, vectors) -> np.ndarray:
        squared = self.inner_products(joint_positions, vectors, vectors)
        return np.maximum(squared, 0.0)

    def tangent_norms(self, joint_positions, vectors) -> np.ndarray:
        return np.sqrt(self.squared_norms(joint_positions, vectors))

    def tangent_project(self, joint_positions, vectors) -> np.ndarray:
        joints = np.asarray(joint_positions, dtype=float)
        vectors = np.asarray(vectors, dtype=float)
        if joints.shape != vectors.shape or joints.ndim != 2 or joints.shape[1] != 5:
            raise ValueError("joint positions and vectors must both have shape (T, 5)")
        normals = self.normals(joints)
        normal_norm = np.linalg.norm(normals, axis=1)
        if np.any(normal_norm <= self.regularity_tolerance):
            raise RuntimeError(
                "implicit joint manifold lost the regular-level-set condition"
            )
        metric = self.metric_matrices(joints)
        metric_normal = np.linalg.solve(metric, normals[..., None])[..., 0]
        denominator = np.einsum("ti,ti->t", normals, metric_normal)
        coefficient = np.einsum("ti,ti->t", normals, vectors) / (
            denominator + self.projection_damping
        )
        return vectors - coefficient[:, None] * metric_normal

    def riemannian_gradient(self, joint_positions, coordinate_covectors) -> np.ndarray:
        """Raise joint covector indices with the metric, then project tangentially."""
        joints = np.asarray(joint_positions, dtype=float)
        covectors = np.asarray(coordinate_covectors, dtype=float)
        if joints.shape != covectors.shape or joints.ndim != 2 or joints.shape[1] != 5:
            raise ValueError("joint positions and covectors must have shape (T, 5)")
        metric = self.metric_matrices(joints)
        unconstrained = np.linalg.solve(metric, covectors[..., None])[..., 0]
        return self.tangent_project(joints, unconstrained)

    def projection_matrices(self, joint_positions) -> np.ndarray:
        joints = np.asarray(joint_positions, dtype=float)
        normals = self.normals(joints)
        normal_norm = np.linalg.norm(normals, axis=1)
        if np.any(normal_norm <= self.regularity_tolerance):
            raise RuntimeError("implicit joint manifold normal is numerically singular")
        metric = self.metric_matrices(joints)
        metric_normal = np.linalg.solve(metric, normals[..., None])[..., 0]
        denominator = np.einsum("ti,ti->t", normals, metric_normal)
        identity = np.repeat(np.eye(5)[None, :, :], len(joints), axis=0)
        return (
            identity
            - np.einsum("ti,tj->tij", metric_normal, normals)
            / (denominator + self.projection_damping)[:, None, None]
        )

    def retract(self, joint_positions, tangent_step) -> RetractionResult:
        """Correct ``q + step`` along the current level-set normal in joint space."""
        joints = np.asarray(joint_positions, dtype=float)
        step = np.asarray(tangent_step, dtype=float)
        if joints.shape != step.shape or joints.ndim != 2 or joints.shape[1] != 5:
            raise ValueError("joint positions and tangent step must have shape (T, 5)")
        if not np.all(np.isfinite(joints)) or not np.all(np.isfinite(step)):
            raise ValueError("joint positions and tangent step must be finite")
        candidate = joints + step
        iterations = np.zeros(len(candidate), dtype=int)
        regular = np.ones(len(candidate), dtype=bool)
        for _ in range(self.retraction_max_iterations):
            output = self.kinematics.positions(candidate)
            residual = self.output_geometry.implicit_residual(output)
            active = np.abs(residual) > self.membership_tolerance
            if not np.any(active):
                break
            normals = self.normals(candidate, output_positions=output)
            squared_norm = np.einsum("ti,ti->t", normals, normals)
            regular &= np.sqrt(squared_norm) > self.regularity_tolerance
            safe = active & regular
            if not np.any(safe):
                break
            correction = residual[safe] / (squared_norm[safe] + self.projection_damping)
            candidate[safe] -= correction[:, None] * normals[safe]
            iterations[safe] += 1

        output = self.kinematics.positions(candidate)
        residual = self.output_geometry.implicit_residual(output)
        normals = self.normals(candidate, output_positions=output)
        normal_norm = np.linalg.norm(normals, axis=1)
        limit_margin = self.kinematics.joint_limit_margin(candidate)
        success = bool(
            np.all(np.isfinite(candidate))
            and np.all(np.abs(residual) <= self.membership_tolerance)
            and np.all(normal_norm > self.regularity_tolerance)
            and np.all(limit_margin >= 0.0)
        )
        return RetractionResult(
            joint_positions=candidate,
            success=success,
            iterations_per_knot=iterations,
            implicit_residual=residual,
            minimum_joint_limit_margin_rad=float(np.min(limit_margin)),
            minimum_normal_norm=float(np.min(normal_norm)),
        )


@dataclass(frozen=True)
class JointObjectiveEvaluation:
    """Paper-inspired chart loss and its pullback to joint coordinates."""

    loss: float
    tracking_loss: float
    smoothness_loss: float
    output_positions: np.ndarray
    position_jacobians: np.ndarray
    output_chart_uv: np.ndarray
    desired_metric_tensor: np.ndarray
    chart_tracking_error: np.ndarray
    chart_tracking_distance_m: np.ndarray
    chart_gradient_covector: np.ndarray
    chart_to_joint_jacobian: np.ndarray
    pullback_metric: np.ndarray
    tracking_error_xyz_m: np.ndarray
    tracking_error_norm_m: np.ndarray
    euclidean_gradient: np.ndarray
    riemannian_gradient: np.ndarray
    joint_manifold_normal: np.ndarray
    implicit_constraint_residual: np.ndarray
    surface_conformity_distance_m: np.ndarray
    inward_surface_distance_m: np.ndarray
    global_euclidean_gradient_norm: float
    global_riemannian_gradient_norm: float


class JointTrackingObjective:
    """Ellipsoid-chart quadratic+cubic loss pulled back to joint angles.

    The optimization variable is always the joint trajectory.  Chart
    coordinates only define the intrinsic tracking and relative-increment
    smoothness terms; no output point is projected or used as a command.
    """

    def __init__(
        self,
        manifold: ImplicitJointManifold,
        desired_output_xyz_m,
        *,
        desired_chart_uv=None,
        cubic_weight_per_m: float = 0.0,
        smoothness_weight: float = 0.0,
    ):
        self.manifold = manifold
        self.desired = np.asarray(desired_output_xyz_m, dtype=float)
        if self.desired.ndim != 2 or self.desired.shape[1] != 3:
            raise ValueError("desired output must have shape (T, 3)")
        if len(self.desired) != 200:
            raise ValueError("the frozen joint-manifold experiment requires 200 knots")
        if not np.all(np.isfinite(self.desired)):
            raise ValueError("desired output must be finite")
        self.desired_uv = (
            self.manifold.output_geometry.chart_coordinates(self.desired)
            if desired_chart_uv is None
            else np.asarray(desired_chart_uv, dtype=float)
        )
        if self.desired_uv.shape != (200, 2) or not np.all(
            np.isfinite(self.desired_uv)
        ):
            raise ValueError("desired chart coordinates must have shape (200, 2)")
        if np.any(np.sum(self.desired_uv * self.desired_uv, axis=1) >= 1.0):
            raise ValueError(
                "desired chart coordinates must lie inside the upper chart"
            )
        self.cubic_weight_per_m = float(cubic_weight_per_m)
        self.smoothness_weight = float(smoothness_weight)
        if self.cubic_weight_per_m < 0.0 or not np.isfinite(self.cubic_weight_per_m):
            raise ValueError("cubic_weight_per_m must be finite and non-negative")
        if self.smoothness_weight < 0.0 or not np.isfinite(self.smoothness_weight):
            raise ValueError("smoothness_weight must be finite and non-negative")
        self.desired_metric = self.manifold.output_geometry.metric_tensors(
            self.desired_uv
        )
        desired_midpoints = 0.5 * (self.desired_uv[1:] + self.desired_uv[:-1])
        self.smoothness_metric = self.manifold.output_geometry.metric_tensors(
            desired_midpoints
        )
        self.desired_increments = np.diff(self.desired_uv, axis=0)

    def evaluate(
        self, joint_positions, *, raw_output_positions=None
    ) -> JointObjectiveEvaluation:
        joints = _joint_trajectory(
            joint_positions, len(self.desired), "joint_positions"
        )
        output = (
            self.manifold.kinematics.positions(joints)
            if raw_output_positions is None
            else np.asarray(raw_output_positions, dtype=float)
        )
        if output.shape != self.desired.shape or not np.all(np.isfinite(output)):
            raise ValueError("raw output positions must have finite shape (200, 3)")
        jacobians = self.manifold.kinematics.position_jacobians(joints)
        error = output - self.desired
        error_norm = np.linalg.norm(error, axis=1)
        knot_count = len(joints)
        output_uv = self.manifold.output_geometry.chart_coordinates(output)
        chart_error = output_uv - self.desired_uv
        metric_error = np.einsum("tij,tj->ti", self.desired_metric, chart_error)
        chart_distance_squared = np.einsum("ti,ti->t", chart_error, metric_error)
        chart_distance = np.sqrt(np.maximum(chart_distance_squared, 0.0))
        tracking_loss = float(
            np.mean(
                0.5 * chart_distance_squared
                + (self.cubic_weight_per_m / 3.0) * chart_distance**3
            )
        )
        chart_covector = (
            (1.0 + self.cubic_weight_per_m * chart_distance)[:, None]
            * metric_error
            / knot_count
        )

        increment_error = np.diff(output_uv, axis=0) - self.desired_increments
        smooth_metric_error = np.einsum(
            "tij,tj->ti", self.smoothness_metric, increment_error
        )
        smoothness_loss = float(
            self.smoothness_weight
            * 0.5
            * np.sum(increment_error * smooth_metric_error)
            / (knot_count - 1)
        )
        smooth_covector = (
            self.smoothness_weight * smooth_metric_error / (knot_count - 1)
        )
        chart_covector[:-1] -= smooth_covector
        chart_covector[1:] += smooth_covector
        loss = tracking_loss + smoothness_loss

        chart_jacobian = self.manifold.chart_to_joint_jacobians(
            joints, position_jacobians=jacobians
        )
        euclidean = np.einsum("tui,tu->ti", chart_jacobian, chart_covector)
        riemannian = self.manifold.riemannian_gradient(joints, euclidean)
        normals = self.manifold.normals(joints, output_positions=output)
        residual = self.manifold.output_geometry.implicit_residual(output)
        return JointObjectiveEvaluation(
            loss=loss,
            tracking_loss=tracking_loss,
            smoothness_loss=smoothness_loss,
            output_positions=output.copy(),
            position_jacobians=jacobians,
            output_chart_uv=output_uv,
            desired_metric_tensor=self.desired_metric.copy(),
            chart_tracking_error=chart_error,
            chart_tracking_distance_m=chart_distance,
            chart_gradient_covector=chart_covector,
            chart_to_joint_jacobian=chart_jacobian,
            pullback_metric=self.manifold.metric_matrices(
                joints,
                output_positions=output,
                position_jacobians=jacobians,
            ),
            tracking_error_xyz_m=error,
            tracking_error_norm_m=error_norm,
            euclidean_gradient=euclidean,
            riemannian_gradient=riemannian,
            joint_manifold_normal=normals,
            implicit_constraint_residual=residual,
            surface_conformity_distance_m=(
                self.manifold.output_geometry.conformity_distance_m(output)
            ),
            inward_surface_distance_m=(
                self.manifold.output_geometry.inward_surface_distance_m(output)
            ),
            global_euclidean_gradient_norm=float(np.linalg.norm(euclidean)),
            global_riemannian_gradient_norm=float(
                np.sqrt(np.sum(self.manifold.squared_norms(joints, riemannian)))
            ),
        )


@dataclass(frozen=True)
class JointRAdamState:
    """Persistent product-manifold optimizer state."""

    iteration: int
    base_joint_positions: np.ndarray | None
    first_moment_tangent: np.ndarray
    block_scalar_second_moment: np.ndarray


@dataclass(frozen=True)
class JointRAdamStepResult:
    """One accepted RAdam update on ``M_q^200``."""

    next_joint_positions: np.ndarray
    eta_k: float
    beta_k: float
    theta_k: float
    transported_momentum: np.ndarray
    first_moment_tangent: np.ndarray
    block_scalar_second_moment: np.ndarray
    unfiltered_tangent_step: np.ndarray
    q_filtered_tangent_step: np.ndarray
    q_filter_correction_norm: np.ndarray
    error_relative_step_scale: np.ndarray
    error_limited_knot_count: int
    effective_tangent_step: np.ndarray
    effective_tangent_step_norm: np.ndarray
    primary_retraction_iterations_per_knot: np.ndarray
    endpoint_closure_retraction_iterations_per_knot: np.ndarray
    retraction_correction_norm_rad: np.ndarray
    global_update_norm: float
    maximum_transport_norm_error: float
    retraction: RetractionResult
    retraction_step_scale: float
    accepted_loss: float
    accepted_tracking_loss: float
    accepted_smoothness_loss: float
    loss_decrease: float
    line_search_steps: int
    directional_derivative: float
    descent_cosine: float
    momentum_restarted: bool
    state: JointRAdamState


class JointManifoldRAdam:
    """Safeguarded RAdam on the implicit joint manifold.

    Candidate joint trajectories are Newton-retracted and then accepted only
    when their raw-output objective satisfies an Armijo decrease condition.
    """

    def __init__(
        self,
        manifold: ImplicitJointManifold,
        knot_count: int,
        objective: JointTrackingObjective,
        *,
        eta_0: float,
        beta: float,
        theta_0: float,
        epsilon: float,
        eta_decay_power: float = 0.6,
        theta_approach_power: float = 0.6,
        maximum_backtracking_steps: int = 12,
        armijo_coefficient: float = 1.0e-4,
        loss_acceptance_atol: float = 1.0e-15,
        minimum_descent_cosine: float = 0.05,
        q_filter_kernel=(1.0,),
        q_filter_passes: int = 0,
        maximum_step_to_error_ratio: float | None = None,
        step_error_floor_m: float = 0.0,
        endpoint_closure: bool = True,
    ):
        self.manifold = manifold
        self.knot_count = int(knot_count)
        self.objective = objective
        self.eta_0 = float(eta_0)
        self.beta = float(beta)
        self.theta_0 = float(theta_0)
        self.epsilon = float(epsilon)
        self.eta_decay_power = float(eta_decay_power)
        self.theta_approach_power = float(theta_approach_power)
        self.maximum_backtracking_steps = int(maximum_backtracking_steps)
        self.armijo_coefficient = float(armijo_coefficient)
        self.loss_acceptance_atol = float(loss_acceptance_atol)
        self.minimum_descent_cosine = float(minimum_descent_cosine)
        self.q_filter_kernel = np.asarray(q_filter_kernel, dtype=float)
        self.q_filter_passes = int(q_filter_passes)
        self.maximum_step_to_error_ratio = (
            None
            if maximum_step_to_error_ratio is None
            else float(maximum_step_to_error_ratio)
        )
        self.step_error_floor_m = float(step_error_floor_m)
        self.endpoint_closure = bool(endpoint_closure)
        if self.knot_count != 200:
            raise ValueError("the frozen joint-manifold experiment requires 200 knots")
        if self.eta_0 <= 0.0 or not np.isfinite(self.eta_0):
            raise ValueError("eta_0 must be positive and finite")
        if not 0.0 <= self.beta < 1.0:
            raise ValueError("beta must lie in [0, 1)")
        if not 0.0 <= self.theta_0 < 1.0:
            raise ValueError("theta_0 must lie in [0, 1)")
        if self.epsilon <= 0.0 or not np.isfinite(self.epsilon):
            raise ValueError("epsilon must be positive and finite")
        if not 0.5 < self.eta_decay_power <= 1.0:
            raise ValueError("eta_decay_power must lie in (0.5, 1]")
        if self.theta_approach_power <= 0.0:
            raise ValueError("theta_approach_power must be positive")
        if self.maximum_backtracking_steps < 1:
            raise ValueError("maximum_backtracking_steps must be positive")
        if not 0.0 < self.armijo_coefficient < 1.0:
            raise ValueError("armijo_coefficient must lie in (0, 1)")
        if self.loss_acceptance_atol < 0.0 or not np.isfinite(
            self.loss_acceptance_atol
        ):
            raise ValueError("loss_acceptance_atol must be finite and non-negative")
        if not 0.0 <= self.minimum_descent_cosine < 1.0:
            raise ValueError("minimum_descent_cosine must lie in [0, 1)")
        if (
            self.q_filter_kernel.ndim != 1
            or len(self.q_filter_kernel) % 2 != 1
            or not len(self.q_filter_kernel)
            or not np.all(np.isfinite(self.q_filter_kernel))
            or np.any(self.q_filter_kernel < 0.0)
        ):
            raise ValueError(
                "q_filter_kernel must be a finite non-negative odd-length vector"
            )
        if not np.allclose(
            self.q_filter_kernel,
            self.q_filter_kernel[::-1],
            atol=1.0e-15,
            rtol=0.0,
        ):
            raise ValueError("q_filter_kernel must be symmetric for zero phase")
        kernel_sum = float(np.sum(self.q_filter_kernel))
        if not np.isclose(kernel_sum, 1.0, atol=1.0e-12, rtol=0.0):
            raise ValueError("q_filter_kernel must have unit DC gain")
        if self.q_filter_passes < 0:
            raise ValueError("q_filter_passes must be non-negative")
        if self.q_filter_passes > 0 and not self.endpoint_closure:
            raise ValueError("periodic Q-filter requires endpoint closure")
        if self.maximum_step_to_error_ratio is not None and (
            self.maximum_step_to_error_ratio <= 0.0
            or not np.isfinite(self.maximum_step_to_error_ratio)
        ):
            raise ValueError("maximum_step_to_error_ratio must be positive and finite")
        if self.step_error_floor_m < 0.0 or not np.isfinite(self.step_error_floor_m):
            raise ValueError("step_error_floor_m must be finite and non-negative")
        self.state = JointRAdamState(
            iteration=0,
            base_joint_positions=None,
            first_moment_tangent=np.zeros((self.knot_count, 5), dtype=float),
            block_scalar_second_moment=np.zeros(self.knot_count, dtype=float),
        )

    def _shape_learning_step(
        self,
        joints: np.ndarray,
        unfiltered_step: np.ndarray,
        tracking_distance_m: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """Apply the trajectory-domain Q-filter and local learning-gain limit."""
        filtered = _periodic_zero_phase_filter(
            unfiltered_step,
            self.q_filter_kernel,
            self.q_filter_passes,
        )
        filtered = self.manifold.tangent_project(joints, filtered)
        if self.endpoint_closure:
            filtered = _tie_endpoint(filtered)

        error_scale = np.ones(self.knot_count, dtype=float)
        if self.maximum_step_to_error_ratio is not None:
            pre_limited = filtered.copy()
            distance = np.asarray(tracking_distance_m, dtype=float)
            if distance.shape != (self.knot_count,) or not np.all(
                np.isfinite(distance)
            ):
                raise ValueError(
                    "tracking distance must have one finite value per knot"
                )
            step_norm = self.manifold.tangent_norms(joints, filtered)
            maximum_norm = self.maximum_step_to_error_ratio * np.maximum(
                distance, self.step_error_floor_m
            )
            nonzero = step_norm > np.finfo(float).tiny
            error_scale[nonzero] = np.minimum(
                1.0, maximum_norm[nonzero] / step_norm[nonzero]
            )
            filtered *= error_scale[:, None]
            if self.endpoint_closure:
                endpoint_scale = min(error_scale[0], error_scale[-1])
                error_scale[0] = endpoint_scale
                error_scale[-1] = endpoint_scale
                filtered[0] = filtered[-1] = (
                    endpoint_scale * 0.5 * (pre_limited[0] + pre_limited[-1])
                )
        correction_norm = np.linalg.norm(filtered - unfiltered_step, axis=1)
        limited_count = int(np.count_nonzero(error_scale < 1.0 - 1.0e-12))
        return filtered, correction_norm, error_scale, limited_count

    def step(
        self,
        joint_positions,
        evaluation: JointObjectiveEvaluation,
        *,
        raw_output_evaluator=None,
    ) -> JointRAdamStepResult:
        joints = _joint_trajectory(joint_positions, self.knot_count, "joint_positions")
        gradient = _joint_trajectory(
            evaluation.riemannian_gradient,
            self.knot_count,
            "riemannian_gradient",
        )
        if not np.isfinite(evaluation.loss):
            raise ValueError("current objective loss must be finite")
        current_residual = np.abs(self.manifold.constraint(joints))
        if np.any(current_residual > self.manifold.membership_tolerance):
            raise ValueError(
                "RAdam input joint trajectory is not on the implicit manifold"
            )
        if self.endpoint_closure and not np.allclose(
            joints[0], joints[-1], atol=1.0e-12, rtol=0.0
        ):
            raise ValueError(
                "joint trajectory must preserve duplicate endpoint closure"
            )

        iteration = self.state.iteration + 1
        eta_k = self.eta_0 / iteration**self.eta_decay_power
        theta_k = 1.0 - (1.0 - self.theta_0) / (iteration**self.theta_approach_power)
        beta_k = self.beta

        gradient = self.manifold.tangent_project(joints, gradient)
        if self.endpoint_closure:
            gradient = _tie_endpoint(gradient)
        if self.state.base_joint_positions is None:
            transported = np.zeros_like(gradient)
            transport_error = np.zeros(self.knot_count)
        else:
            old_norm = self.manifold.tangent_norms(
                self.state.base_joint_positions,
                self.state.first_moment_tangent,
            )
            transported = self.manifold.tangent_project(
                joints, self.state.first_moment_tangent
            )
            new_norm = self.manifold.tangent_norms(joints, transported)
            transport_error = np.abs(new_norm - old_norm)
        if self.endpoint_closure:
            transported = _tie_endpoint(transported)

        first_moment = beta_k * transported + (1.0 - beta_k) * gradient
        first_moment = self.manifold.tangent_project(joints, first_moment)
        gradient_norm_squared = self.manifold.squared_norms(joints, gradient)
        second_moment = (
            theta_k * self.state.block_scalar_second_moment
            + (1.0 - theta_k) * gradient_norm_squared
        )
        if self.endpoint_closure:
            first_moment = _tie_endpoint(first_moment)
            endpoint_second = 0.5 * (second_moment[0] + second_moment[-1])
            second_moment[0] = endpoint_second
            second_moment[-1] = endpoint_second

        unfiltered_step = (
            -eta_k * first_moment / (np.sqrt(second_moment)[:, None] + self.epsilon)
        )
        unfiltered_step = self.manifold.tangent_project(joints, unfiltered_step)
        if self.endpoint_closure:
            unfiltered_step = _tie_endpoint(unfiltered_step)
        (
            tangent_step,
            q_filter_correction_norm,
            error_relative_step_scale,
            error_limited_knot_count,
        ) = self._shape_learning_step(
            joints,
            unfiltered_step,
            evaluation.chart_tracking_distance_m,
        )

        gradient_norm = float(np.sqrt(np.sum(gradient_norm_squared)))
        step_norm = float(
            np.sqrt(np.sum(self.manifold.squared_norms(joints, tangent_step)))
        )
        directional_derivative = float(
            np.sum(self.manifold.inner_products(joints, gradient, tangent_step))
        )
        denominator = gradient_norm * step_norm
        descent_cosine = (
            1.0
            if denominator <= np.finfo(float).tiny
            else float(-directional_derivative / denominator)
        )
        momentum_restarted = bool(
            directional_derivative >= 0.0
            or descent_cosine < self.minimum_descent_cosine
        )
        if momentum_restarted:
            first_moment = gradient.copy()
            unfiltered_step = (
                -eta_k * first_moment / (np.sqrt(second_moment)[:, None] + self.epsilon)
            )
            unfiltered_step = self.manifold.tangent_project(joints, unfiltered_step)
            if self.endpoint_closure:
                first_moment = _tie_endpoint(first_moment)
                unfiltered_step = _tie_endpoint(unfiltered_step)
            (
                tangent_step,
                q_filter_correction_norm,
                error_relative_step_scale,
                error_limited_knot_count,
            ) = self._shape_learning_step(
                joints,
                unfiltered_step,
                evaluation.chart_tracking_distance_m,
            )
            step_norm = float(
                np.sqrt(np.sum(self.manifold.squared_norms(joints, tangent_step)))
            )
            directional_derivative = float(
                np.sum(self.manifold.inner_products(joints, gradient, tangent_step))
            )
            denominator = gradient_norm * step_norm
            descent_cosine = (
                1.0
                if denominator <= np.finfo(float).tiny
                else float(-directional_derivative / denominator)
            )
        if directional_derivative > self.loss_acceptance_atol:
            raise RuntimeError(
                "RAdam safeguard could not construct a descent direction"
            )

        accepted = None
        accepted_evaluation = None
        accepted_scale = None
        accepted_primary_iterations = None
        accepted_closure_iterations = None
        accepted_line_search_steps = None
        rejection_reason = "no candidate was evaluated"
        for backtracking_index in range(self.maximum_backtracking_steps):
            scale = 0.5**backtracking_index
            primary = self.manifold.retract(joints, scale * tangent_step)
            if not primary.success:
                rejection_reason = "joint-manifold retraction failed"
                continue
            candidate = primary
            closure_iterations = np.zeros(
                self.knot_count, dtype=primary.iterations_per_knot.dtype
            )
            if self.endpoint_closure:
                candidate_joints = primary.joint_positions.copy()
                candidate_joints[-1] = candidate_joints[0]
                candidate = self.manifold.retract(
                    candidate_joints, np.zeros_like(candidate_joints)
                )
                closure_iterations = candidate.iterations_per_knot.copy()
            if not candidate.success:
                rejection_reason = "endpoint-closed joint trajectory is infeasible"
                continue

            raw_output = (
                None
                if raw_output_evaluator is None
                else raw_output_evaluator(candidate.joint_positions)
            )
            try:
                candidate_evaluation = self.objective.evaluate(
                    candidate.joint_positions,
                    raw_output_positions=raw_output,
                )
            except (RuntimeError, ValueError) as exc:
                rejection_reason = f"candidate objective failed: {exc}"
                continue
            if (
                np.max(np.abs(candidate_evaluation.implicit_constraint_residual))
                > self.manifold.membership_tolerance
            ):
                rejection_reason = "raw candidate FK violates manifold membership"
                continue
            armijo_bound = (
                evaluation.loss
                + self.armijo_coefficient * scale * directional_derivative
                + self.loss_acceptance_atol
            )
            if candidate_evaluation.loss > armijo_bound:
                rejection_reason = (
                    "candidate objective does not satisfy Armijo decrease"
                )
                continue

            total_iterations = primary.iterations_per_knot + closure_iterations
            accepted = RetractionResult(
                joint_positions=candidate.joint_positions.copy(),
                success=True,
                iterations_per_knot=total_iterations,
                implicit_residual=candidate_evaluation.implicit_constraint_residual.copy(),
                minimum_joint_limit_margin_rad=(
                    candidate.minimum_joint_limit_margin_rad
                ),
                minimum_normal_norm=candidate.minimum_normal_norm,
            )
            accepted_evaluation = candidate_evaluation
            accepted_scale = scale
            accepted_primary_iterations = primary.iterations_per_knot.copy()
            accepted_closure_iterations = closure_iterations.copy()
            accepted_line_search_steps = backtracking_index + 1
            break
        if (
            accepted is None
            or accepted_evaluation is None
            or accepted_scale is None
            or accepted_primary_iterations is None
            or accepted_closure_iterations is None
            or accepted_line_search_steps is None
        ):
            raise RuntimeError(
                "joint-manifold safeguarded update failed after backtracking: "
                + rejection_reason
            )

        effective_step = accepted_scale * tangent_step
        effective_norm = np.linalg.norm(effective_step, axis=1)
        retraction_correction_norm = np.linalg.norm(
            accepted.joint_positions - (joints + effective_step), axis=1
        )
        new_state = JointRAdamState(
            iteration=iteration,
            base_joint_positions=joints.copy(),
            first_moment_tangent=first_moment.copy(),
            block_scalar_second_moment=second_moment.copy(),
        )
        self.state = new_state
        return JointRAdamStepResult(
            next_joint_positions=accepted.joint_positions.copy(),
            eta_k=float(eta_k),
            beta_k=float(beta_k),
            theta_k=float(theta_k),
            transported_momentum=transported,
            first_moment_tangent=first_moment,
            block_scalar_second_moment=second_moment,
            unfiltered_tangent_step=unfiltered_step,
            q_filtered_tangent_step=tangent_step,
            q_filter_correction_norm=q_filter_correction_norm,
            error_relative_step_scale=error_relative_step_scale,
            error_limited_knot_count=error_limited_knot_count,
            effective_tangent_step=effective_step,
            effective_tangent_step_norm=effective_norm,
            primary_retraction_iterations_per_knot=(accepted_primary_iterations),
            endpoint_closure_retraction_iterations_per_knot=(
                accepted_closure_iterations
            ),
            retraction_correction_norm_rad=retraction_correction_norm,
            global_update_norm=float(np.linalg.norm(effective_step)),
            maximum_transport_norm_error=float(np.max(transport_error)),
            retraction=accepted,
            retraction_step_scale=float(accepted_scale),
            accepted_loss=float(accepted_evaluation.loss),
            accepted_tracking_loss=float(accepted_evaluation.tracking_loss),
            accepted_smoothness_loss=float(accepted_evaluation.smoothness_loss),
            loss_decrease=float(evaluation.loss - accepted_evaluation.loss),
            line_search_steps=int(accepted_line_search_steps),
            directional_derivative=directional_derivative,
            descent_cosine=descent_cosine,
            momentum_restarted=momentum_restarted,
            state=new_state,
        )
