"""Minimal upper-chart mapping for the configured rigid ellipsoid."""

import numpy as np


def _axes_array(axes) -> np.ndarray:
    axes = np.asarray(axes, dtype=float)
    if axes.shape != (3,) or not np.all(np.isfinite(axes)):
        raise ValueError("axes must have shape (3,) and contain finite values")
    if np.any(axes <= 0.0):
        raise ValueError("all ellipsoid axes must be greater than zero")
    return axes


def surface_uv_to_xyz(surface_uv, axes) -> np.ndarray:
    """Map upper-chart coordinates ``[T,2]`` to local ellipsoid points ``[T,3]``."""
    uv = np.asarray(surface_uv, dtype=float)
    axes = _axes_array(axes)
    if uv.ndim != 2 or uv.shape[1] != 2:
        raise ValueError("surface_uv must have shape (T, 2)")
    if not np.all(np.isfinite(uv)):
        raise ValueError("surface_uv must contain finite values")

    radius_squared = np.sum(uv * uv, axis=1)
    invalid = np.flatnonzero(radius_squared >= 1.0)
    if invalid.size:
        raise ValueError(
            "surface_uv requires u^2 + v^2 < 1; invalid row(s): "
            + ", ".join(str(int(index)) for index in invalid)
        )

    points = np.empty((uv.shape[0], 3), dtype=float)
    points[:, 0] = axes[0] * uv[:, 0]
    points[:, 1] = axes[1] * uv[:, 1]
    points[:, 2] = axes[2] * np.sqrt(1.0 - radius_squared)
    return points


def surface_jacobian_uv(surface_uv, axes) -> np.ndarray:
    """Return the local embedding Jacobian ``dX/d[u,v]`` for each row."""
    uv = np.asarray(surface_uv, dtype=float)
    axes = _axes_array(axes)
    if uv.ndim != 2 or uv.shape[1] != 2 or not np.all(np.isfinite(uv)):
        raise ValueError("surface_uv must have finite shape (T, 2)")
    radius_squared = np.sum(uv * uv, axis=1)
    if np.any(radius_squared >= 1.0):
        raise ValueError("surface Jacobian requires u^2 + v^2 < 1")
    height = np.sqrt(1.0 - radius_squared)
    jacobian = np.zeros((len(uv), 3, 2), dtype=float)
    jacobian[:, 0, 0] = axes[0]
    jacobian[:, 1, 1] = axes[1]
    jacobian[:, 2, 0] = -axes[2] * uv[:, 0] / height
    jacobian[:, 2, 1] = -axes[2] * uv[:, 1] / height
    return jacobian


def surface_metric_tensor(surface_uv, axes) -> np.ndarray:
    """Return ``G(q)=J(q)^T J(q)`` for the upper ellipsoid chart."""
    jacobian = surface_jacobian_uv(surface_uv, axes)
    return np.einsum("nki,nkj->nij", jacobian, jacobian)


def surface_normal_xyz(points, axes) -> np.ndarray:
    """Return outward unit normals ``[T,3]`` for local ellipsoid points."""
    points = np.asarray(points, dtype=float)
    axes = _axes_array(axes)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (T, 3)")
    if not np.all(np.isfinite(points)):
        raise ValueError("points must contain finite values")

    gradients = points / (axes * axes)
    norms = np.linalg.norm(gradients, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("surface normal is undefined at one or more points")
    return gradients / norms


def quaternion_wxyz_to_rotation(quaternion) -> np.ndarray:
    """Convert a finite WXYZ quaternion to a ``[3,3]`` rotation matrix."""
    quaternion = np.asarray(quaternion, dtype=float)
    if quaternion.shape != (4,) or not np.all(np.isfinite(quaternion)):
        raise ValueError("quaternion must have shape (4,) and be finite")
    norm = float(np.linalg.norm(quaternion))
    if norm <= 1e-12:
        raise ValueError("quaternion must have non-zero norm")
    w, x, y, z = quaternion / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def transform_world_to_surface(points, position, quaternion_wxyz) -> np.ndarray:
    """Transform world-frame points into the configured ellipsoid frame."""
    points = np.asarray(points, dtype=float)
    position = np.asarray(position, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (T, 3)")
    if position.shape != (3,) or not np.all(np.isfinite(position)):
        raise ValueError("position must have shape (3,) and be finite")
    rotation = quaternion_wxyz_to_rotation(quaternion_wxyz)
    return (points - position) @ rotation


def closest_ellipsoid_projection(points, axes) -> np.ndarray:
    """Return Euclidean closest points on an axis-aligned ellipsoid.

    The Lagrange multiplier equation is solved independently by bisection.
    The routine is intended for the near-surface upper-shell samples produced
    by the drawing experiment, while still handling outside and inside points.
    """
    points = np.asarray(points, dtype=float)
    axes = _axes_array(axes)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (T, 3)")
    if not np.all(np.isfinite(points)):
        raise ValueError("points must contain finite values")

    squared_axes = axes * axes
    projected = np.empty_like(points)
    for row_index, point in enumerate(points):
        normalized_squared = float(np.sum((point / axes) ** 2))
        if abs(normalized_squared - 1.0) <= 1e-14:
            projected[row_index] = point
            continue
        if np.linalg.norm(point) <= 1e-15:
            axis_index = int(np.argmin(axes))
            projected[row_index] = 0.0
            projected[row_index, axis_index] = axes[axis_index]
            continue

        def equation(multiplier: float) -> float:
            denominator = squared_axes + multiplier
            return float(
                np.sum(squared_axes * point * point / (denominator * denominator))
                - 1.0
            )

        if normalized_squared > 1.0:
            low = 0.0
            high = float(np.max(axes) * np.linalg.norm(point))
            high = max(high, float(np.max(squared_axes)))
            while equation(high) > 0.0:
                high *= 2.0
        else:
            nonzero = np.abs(point) > 1e-15
            lower_pole = float(np.min(squared_axes[nonzero]))
            low = -lower_pole + max(1e-18, lower_pole * 1e-14)
            high = 0.0
            if equation(low) < 0.0:
                # Degenerate interior axis cases are resolved by a small,
                # deterministic fallback displacement in the shortest-axis direction.
                adjusted = point.copy()
                adjusted[int(np.argmin(axes))] += 1e-14
                point = adjusted
                lower_pole = float(np.min(squared_axes[np.abs(point) > 1e-15]))
                low = -lower_pole + max(1e-18, lower_pole * 1e-14)

        for _ in range(100):
            middle = 0.5 * (low + high)
            if equation(middle) > 0.0:
                low = middle
            else:
                high = middle
        multiplier = 0.5 * (low + high)
        projected[row_index] = squared_axes * point / (squared_axes + multiplier)
    return projected


def project_world_to_ellipsoid(
    points,
    axes,
    position,
    quaternion_wxyz,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project world points and return ``(world_projection, uv, signed_distance)``."""
    world = np.asarray(points, dtype=float)
    axes_array = _axes_array(axes)
    local = transform_world_to_surface(world, position, quaternion_wxyz)
    projected_local = closest_ellipsoid_projection(local, axes_array)
    rotation = quaternion_wxyz_to_rotation(quaternion_wxyz)
    position_array = np.asarray(position, dtype=float)
    projected_world = projected_local @ rotation.T + position_array
    uv = projected_local[:, :2] / axes_array[:2]
    radial = np.sqrt(np.sum((local / axes_array) ** 2, axis=1))
    signed_distance = np.linalg.norm(world - projected_world, axis=1) * np.sign(
        radial - 1.0
    )
    return projected_world, uv, signed_distance


def transform_surface_to_world(
    points,
    normals,
    position,
    quaternion_wxyz,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform local points and normals into the MuJoCo world frame."""
    points = np.asarray(points, dtype=float)
    normals = np.asarray(normals, dtype=float)
    position = np.asarray(position, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (T, 3)")
    if normals.shape != points.shape:
        raise ValueError("normals must have the same shape as points")
    if position.shape != (3,) or not np.all(np.isfinite(position)):
        raise ValueError("position must have shape (3,) and be finite")
    rotation = quaternion_wxyz_to_rotation(quaternion_wxyz)
    world_points = points @ rotation.T + position
    world_normals = normals @ rotation.T
    world_normals /= np.linalg.norm(world_normals, axis=1, keepdims=True)
    return world_points, world_normals
