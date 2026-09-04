"""Numerical geodesics for the upper-chart ellipsoid embedding."""

from __future__ import annotations

import numpy as np

from .surface import surface_metric_tensor


def _christoffel(q: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """Return Christoffel symbols ``Gamma[k,i,j]`` at one chart point."""
    u, v = np.asarray(q, dtype=float)
    radius_squared = u * u + v * v
    if radius_squared >= 1.0 - 1e-12:
        raise ValueError("geodesic integration left the upper chart")
    a, b, c = axes
    height = np.sqrt(1.0 - radius_squared)
    jacobian = np.array(
        [[a, 0.0], [0.0, b], [-c * u / height, -c * v / height]],
        dtype=float,
    )
    metric = jacobian.T @ jacobian
    second_z = np.array(
        [
            [-c * (1.0 - v * v) / height**3, -c * u * v / height**3],
            [-c * u * v / height**3, -c * (1.0 - u * u) / height**3],
        ],
        dtype=float,
    )
    gamma = np.empty((2, 2, 2), dtype=float)
    for i in range(2):
        for j in range(2):
            inner = second_z[i, j] * jacobian[2]
            gamma[:, i, j] = np.linalg.solve(metric, inner)
    return gamma


def _derivative(state: np.ndarray, axes: np.ndarray) -> np.ndarray:
    q = state[:2]
    velocity = state[2:]
    gamma = _christoffel(q, axes)
    acceleration = -np.einsum("kij,i,j->k", gamma, velocity, velocity)
    return np.concatenate((velocity, acceleration))


def _integrate(
    start: np.ndarray,
    initial_velocity: np.ndarray,
    axes: np.ndarray,
    steps: int,
) -> np.ndarray:
    state = np.concatenate((start, initial_velocity)).astype(float)
    history = np.empty((steps + 1, 4), dtype=float)
    history[0] = state
    step_size = 1.0 / steps
    for index in range(steps):
        k1 = _derivative(state, axes)
        k2 = _derivative(state + 0.5 * step_size * k1, axes)
        k3 = _derivative(state + 0.5 * step_size * k2, axes)
        k4 = _derivative(state + step_size * k3, axes)
        state = state + step_size * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        if not np.all(np.isfinite(state)):
            raise RuntimeError("non-finite ellipsoid geodesic state")
        history[index + 1] = state
    return history


def ellipsoid_geodesic_distance(
    start_uv,
    end_uv,
    axes,
    *,
    integration_steps: int = 24,
    shooting_tolerance: float = 1e-10,
    maximum_iterations: int = 10,
) -> float:
    """Return numerical intrinsic distance between two nearby upper-chart points.

    A finite-difference Newton shooting solve finds the initial tangent of the
    connecting geodesic. Drawing tracking errors are local, so the nearby
    solution initialized by the chart-coordinate chord is the relevant branch.
    """
    start = np.asarray(start_uv, dtype=float)
    end = np.asarray(end_uv, dtype=float)
    axes_array = np.asarray(axes, dtype=float)
    if start.shape != (2,) or end.shape != (2,):
        raise ValueError("geodesic endpoints must have shape (2,)")
    if axes_array.shape != (3,) or np.any(axes_array <= 0.0):
        raise ValueError("axes must contain three positive values")
    if not np.all(np.isfinite(np.concatenate((start, end, axes_array)))):
        raise ValueError("geodesic inputs must be finite")
    if np.any(np.sum(np.vstack((start, end)) ** 2, axis=1) >= 1.0):
        raise ValueError("geodesic endpoints must lie inside the upper chart")
    integration_steps = int(integration_steps)
    maximum_iterations = int(maximum_iterations)
    if integration_steps < 4 or maximum_iterations < 1:
        raise ValueError("geodesic solver iteration counts are too small")
    if np.linalg.norm(end - start) <= shooting_tolerance:
        return 0.0

    velocity = end - start
    history = None
    for _ in range(maximum_iterations):
        history = _integrate(start, velocity, axes_array, integration_steps)
        residual = history[-1, :2] - end
        if np.linalg.norm(residual) <= shooting_tolerance:
            break
        derivative = np.empty((2, 2), dtype=float)
        finite_difference = max(1e-8, 1e-6 * float(np.linalg.norm(velocity)))
        for column in range(2):
            perturbed = velocity.copy()
            perturbed[column] += finite_difference
            endpoint = _integrate(
                start,
                perturbed,
                axes_array,
                integration_steps,
            )[-1, :2]
            derivative[:, column] = (
                endpoint - history[-1, :2]
            ) / finite_difference
        correction = np.linalg.solve(derivative, residual)
        velocity -= correction
    else:
        raise RuntimeError("ellipsoid geodesic shooting did not converge")

    if history is None:
        raise RuntimeError("ellipsoid geodesic integration did not run")
    metric = surface_metric_tensor(start[None, :], axes_array)[0]
    squared_speed = float(velocity @ metric @ velocity)
    if squared_speed < -1e-14:
        raise RuntimeError("ellipsoid geodesic produced negative squared speed")
    return float(np.sqrt(max(0.0, squared_speed)))


def ellipsoid_geodesic_distances(start_uv, end_uv, axes, **solver_options) -> np.ndarray:
    """Vectorized wrapper over :func:`ellipsoid_geodesic_distance`."""
    start = np.asarray(start_uv, dtype=float)
    end = np.asarray(end_uv, dtype=float)
    if start.shape != end.shape or start.ndim != 2 or start.shape[1] != 2:
        raise ValueError("geodesic endpoint arrays must have matching shape (N, 2)")
    return np.asarray(
        [
            ellipsoid_geodesic_distance(a, b, axes, **solver_options)
            for a, b in zip(start, end)
        ],
        dtype=float,
    )
