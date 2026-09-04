"""Frozen no-algorithm heart and four-phase trajectory construction."""

from dataclasses import dataclass
from math import ceil
from typing import Any, Mapping

import numpy as np

from ...drawing.surface import (
    surface_normal_xyz,
    surface_uv_to_xyz,
    transform_surface_to_world,
)


_HEART_MAX_NORM = 17.0 / 16.0


@dataclass(frozen=True)
class CartesianPlan:
    """Canonical draw samples embedded in the four Cartesian phases."""

    surface_uv: np.ndarray
    draw_timestamps_s: np.ndarray
    timestamps_s: np.ndarray
    target_tcp: np.ndarray
    target_normals: np.ndarray
    phases: np.ndarray
    draw_indices: np.ndarray


@dataclass(frozen=True)
class JointExecutionPlan:
    """Reset-to-precontact staging followed by the Cartesian phase IK path."""

    timestamps_s: np.ndarray
    target_joints: np.ndarray
    phases: np.ndarray
    draw_indices: np.ndarray


def _finite_vector(value: Any, name: str, length: int) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != (length,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain {length} finite values")
    return array


def _positive(value: Any, name: str) -> float:
    number = float(value)
    if not np.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be finite and greater than zero")
    return number


def minimum_jerk(fraction) -> np.ndarray:
    """Return ``10r^3 - 15r^4 + 6r^5`` for fractions in ``[0,1]``."""
    fraction = np.asarray(fraction, dtype=float)
    if not np.all(np.isfinite(fraction)):
        raise ValueError("minimum-jerk fractions must be finite")
    if np.any(fraction < 0.0) or np.any(fraction > 1.0):
        raise ValueError("minimum-jerk fractions must lie in [0, 1]")
    return 10.0 * fraction**3 - 15.0 * fraction**4 + 6.0 * fraction**5


def generate_heart_uv(
    num_points: int,
    radius: float,
    center_uv=(0.0, 0.0),
    cap_radius: float = 0.66,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate the endpoint-included normalized heart in chart coordinates."""
    num_points = int(num_points)
    if num_points < 3:
        raise ValueError("heart.num_points must be at least three")
    radius = _positive(radius, "heart.radius")
    cap_radius = _positive(cap_radius, "heart.cap_radius")
    center = _finite_vector(center_uv, "heart.center_uv", 2)

    parameter = np.linspace(0.0, 2.0 * np.pi, num_points, endpoint=True)
    heart = np.column_stack(
        (
            np.sin(parameter) ** 3,
            (
                13.0 * np.cos(parameter)
                - 5.0 * np.cos(2.0 * parameter)
                - 2.0 * np.cos(3.0 * parameter)
                - np.cos(4.0 * parameter)
            )
            / 16.0,
        )
    )
    surface_uv = center + radius * heart / _HEART_MAX_NORM
    surface_uv[-1] = surface_uv[0]
    maximum_norm = float(np.max(np.linalg.norm(surface_uv, axis=1)))
    if maximum_norm > cap_radius + 1e-12:
        raise ValueError(
            f"heart exceeds chart cap: max norm {maximum_norm:.12g} > "
            f"{cap_radius:.12g}"
        )
    return surface_uv, parameter


def _segment_times(duration: float, sample_period: float) -> np.ndarray:
    duration = _positive(duration, "phase duration")
    sample_period = _positive(sample_period, "phase sample period")
    intervals = max(1, int(ceil(duration / sample_period - 1e-12)))
    return np.linspace(0.0, duration, intervals + 1, endpoint=True)


def _offset_segment(
    surface_point: np.ndarray,
    normal: np.ndarray,
    start_offset: float,
    end_offset: float,
    relative_times: np.ndarray,
) -> np.ndarray:
    fraction = relative_times / relative_times[-1]
    blend = minimum_jerk(fraction)
    offset = start_offset + (end_offset - start_offset) * blend
    return surface_point + offset[:, None] * normal


def build_cartesian_plan(config: Mapping[str, Any]) -> CartesianPlan:
    """Build approach, landing, 200-knot drawing, and lift targets."""
    validation = config.get("trajectory_validation")
    surface = config.get("surface")
    if not isinstance(validation, Mapping) or not isinstance(surface, Mapping):
        raise ValueError("config requires trajectory_validation and surface mappings")
    heart = validation.get("heart")
    phases = validation.get("phases")
    chart_pose = surface.get("chart_pose")
    if not isinstance(heart, Mapping) or not isinstance(phases, Mapping):
        raise ValueError("trajectory_validation requires heart and phases mappings")
    if not isinstance(chart_pose, Mapping):
        raise ValueError("surface.chart_pose must be a calibrated mapping")

    surface_uv, _ = generate_heart_uv(
        heart["num_points"],
        heart["radius"],
        heart.get("center_uv", (0.0, 0.0)),
        heart.get("cap_radius", 0.66),
    )
    return build_cartesian_plan_from_surface_uv(config, surface_uv)


def build_cartesian_plan_from_surface_uv(
    config: Mapping[str, Any],
    surface_uv,
) -> CartesianPlan:
    """Build the frozen four phases around an arbitrary surface command.

    The drawing knots are supplied explicitly so an across-trial learning
    method can change its command while keeping timing and phase semantics
    identical to the no-learning reference protocol.
    """
    validation = config.get("trajectory_validation")
    surface = config.get("surface")
    if not isinstance(validation, Mapping) or not isinstance(surface, Mapping):
        raise ValueError("config requires trajectory_validation and surface mappings")
    heart = validation.get("heart")
    phases = validation.get("phases")
    chart_pose = surface.get("chart_pose")
    if not isinstance(heart, Mapping) or not isinstance(phases, Mapping):
        raise ValueError("trajectory_validation requires heart and phases mappings")
    if not isinstance(chart_pose, Mapping):
        raise ValueError("surface.chart_pose must be a calibrated mapping")

    surface_uv = np.asarray(surface_uv, dtype=float)
    expected_points = int(heart["num_points"])
    if surface_uv.shape != (expected_points, 2):
        raise ValueError(
            f"surface command must have shape ({expected_points}, 2)"
        )
    if not np.all(np.isfinite(surface_uv)):
        raise ValueError("surface command must be finite")
    cap_radius = _positive(heart.get("cap_radius", 0.66), "heart.cap_radius")
    maximum_norm = float(np.max(np.linalg.norm(surface_uv, axis=1)))
    if maximum_norm > cap_radius + 1e-12:
        raise ValueError(
            f"surface command exceeds chart cap: {maximum_norm:.12g} > "
            f"{cap_radius:.12g}"
        )
    if not np.allclose(surface_uv[-1], surface_uv[0], atol=1e-12, rtol=0.0):
        raise ValueError("surface command must preserve endpoint closure")

    draw_duration = _positive(heart["draw_duration_s"], "heart.draw_duration_s")
    draw_timestamps = np.linspace(
        0.0,
        draw_duration,
        len(surface_uv),
        endpoint=True,
    )

    axes = _finite_vector(surface["axes_m"], "surface.axes_m", 3)
    local_points = surface_uv_to_xyz(surface_uv, axes)
    local_normals = surface_normal_xyz(local_points, axes)
    surface_points, normals = transform_surface_to_world(
        local_points,
        local_normals,
        chart_pose["position_m"],
        chart_pose["quaternion_wxyz"],
    )

    sample_period = _positive(phases["sample_period_s"], "phases.sample_period_s")
    approach_times = _segment_times(phases["approach_s"], sample_period)
    landing_times = _segment_times(phases["landing_s"], sample_period)
    lift_times = _segment_times(phases["lift_s"], sample_period)
    pre_clearance = _positive(phases["pre_clearance_m"], "phases.pre_clearance_m")
    near_clearance = _positive(
        phases["near_clearance_m"],
        "phases.near_clearance_m",
    )
    contact_offset = float(phases.get("contact_offset_m", 0.0))
    if not np.isfinite(contact_offset):
        raise ValueError("phases.contact_offset_m must be finite")
    if not 0.0 <= near_clearance < pre_clearance:
        raise ValueError("phase clearances require 0 <= near < pre")

    draw_targets = surface_points + contact_offset * normals
    approach_targets = _offset_segment(
        surface_points[0],
        normals[0],
        pre_clearance,
        near_clearance,
        approach_times,
    )
    landing_targets = _offset_segment(
        surface_points[0],
        normals[0],
        near_clearance,
        contact_offset,
        landing_times,
    )
    lift_targets = _offset_segment(
        surface_points[-1],
        normals[-1],
        contact_offset,
        pre_clearance,
        lift_times,
    )

    approach_duration = float(approach_times[-1])
    landing_duration = float(landing_times[-1])
    drawing_start = approach_duration + landing_duration
    lift_start = drawing_start + draw_duration
    timestamps = np.concatenate(
        (
            approach_times,
            approach_duration + landing_times[1:],
            drawing_start + draw_timestamps[1:],
            lift_start + lift_times[1:],
        )
    )
    target_tcp = np.vstack(
        (
            approach_targets,
            landing_targets[1:],
            draw_targets[1:],
            lift_targets[1:],
        )
    )
    target_normals = np.vstack(
        (
            np.repeat(normals[[0]], len(approach_targets), axis=0),
            np.repeat(normals[[0]], len(landing_targets) - 1, axis=0),
            normals[1:],
            np.repeat(normals[[-1]], len(lift_targets) - 1, axis=0),
        )
    )
    phase_names = np.concatenate(
        (
            np.repeat("approach", len(approach_targets)),
            np.repeat("landing", len(landing_targets) - 1),
            np.repeat("drawing", len(draw_targets) - 1),
            np.repeat("lift", len(lift_targets) - 1),
        )
    )
    draw_start_index = len(approach_targets) + len(landing_targets) - 2
    draw_indices = np.arange(
        draw_start_index,
        draw_start_index + len(draw_targets),
        dtype=int,
    )
    phase_names[draw_indices[0]] = "drawing"

    if np.any(np.diff(timestamps) <= 0.0):
        raise RuntimeError("constructed phase timestamps are not strictly increasing")
    if not np.array_equal(target_tcp[draw_indices], draw_targets):
        raise RuntimeError("canonical drawing indices are inconsistent")
    return CartesianPlan(
        surface_uv=surface_uv,
        draw_timestamps_s=draw_timestamps,
        timestamps_s=timestamps,
        target_tcp=target_tcp,
        target_normals=target_normals,
        phases=phase_names,
        draw_indices=draw_indices,
    )


def build_joint_execution_plan(
    cartesian: CartesianPlan,
    cartesian_joints,
    reset_qpos,
    staging_config: Mapping[str, Any],
) -> JointExecutionPlan:
    """Prepend a minimum-jerk joint-space move to the approach start."""
    cartesian_joints = np.asarray(cartesian_joints, dtype=float)
    reset_qpos = np.asarray(reset_qpos, dtype=float)
    if cartesian_joints.ndim != 2 or cartesian_joints.shape[0] != len(
        cartesian.timestamps_s
    ):
        raise ValueError("cartesian_joints must match the Cartesian plan")
    if reset_qpos.shape != (cartesian_joints.shape[1],):
        raise ValueError("reset_qpos must match the joint dimension")

    duration = _positive(staging_config["duration_s"], "staging.duration_s")
    period = _positive(
        staging_config["sample_period_s"],
        "staging.sample_period_s",
    )
    staging_times = _segment_times(duration, period)
    blend = minimum_jerk(staging_times / duration)
    staging_joints = reset_qpos + blend[:, None] * (
        cartesian_joints[0] - reset_qpos
    )
    timestamps = np.concatenate(
        (staging_times, duration + cartesian.timestamps_s[1:])
    )
    target_joints = np.vstack((staging_joints, cartesian_joints[1:]))
    phases = np.concatenate(
        (
            np.repeat("staging", len(staging_times)),
            cartesian.phases[1:],
        )
    )
    offset = len(staging_times) - 1
    return JointExecutionPlan(
        timestamps_s=timestamps,
        target_joints=target_joints,
        phases=phases,
        draw_indices=cartesian.draw_indices + offset,
    )
