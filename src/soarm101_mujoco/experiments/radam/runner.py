"""Run the 200-knot RAdam experiment on the implicit joint manifold."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import platform
from pathlib import Path
import time
from typing import Any, Callable, Mapping

import mujoco
import numpy as np
import yaml

from ...core.paths import (
    get_config_path,
    get_description_mesh_path,
    get_drawing_scene_path,
    get_robot_mjcf,
)
from ...core.simulator import SoArm101Simulator
from ...drawing.surface import (
    surface_normal_xyz,
    surface_uv_to_xyz,
    transform_surface_to_world,
)
from ...drawing.viewer_trace import TrajectoryLineStyle, ViewerTrajectoryOverlay
from ...evaluation.joint_manifold_recorder import (
    JOINT_MANIFOLD_OPTIMIZER_ARRAY_KEYS,
    JOINT_MANIFOLD_SAMPLE_ARRAY_KEYS,
    JointManifoldRunRecorder,
    aggregate_joint_manifold_run,
    read_joint_manifold_trials,
)
from ...kinematics.dh import StandardDHPenKinematics
from ...optimization.joint_manifold import (
    EllipsoidOutputGeometry,
    ImplicitJointManifold,
    JointManifoldRAdam,
    JointTrackingObjective,
)
from ..trajectory_overlay import rendered_trial_indices, trajectory_overlay_styles
from ..trajectory_validation.protocol import build_cartesian_plan
from .initialization import InitialTrajectory, build_initial_trajectory
from .joint_initialization import (
    InitialJointTrajectory,
    build_initial_joint_trajectory,
)


_SUPPORTED_METHOD = "radam_ilc"
_VIEWER_ALGORITHM_NAME = "Riemannian Adam-ILC"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_mapping(mapping: Mapping[str, Any]) -> str:
    payload = yaml.safe_dump(dict(mapping), sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _sha256_arrays(*arrays) -> str:
    digest = hashlib.sha256()
    for value in arrays:
        array = np.ascontiguousarray(value, dtype="<f8")
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _source_tree_sha256() -> str:
    package = Path(__file__).resolve().parents[2]
    digest = hashlib.sha256()
    files = sorted(
        path
        for path in package.rglob("*.py")
        if path.is_file() and "__pycache__" not in path.parts
    )
    for path in files:
        digest.update(path.relative_to(package).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _contract() -> dict[str, Any]:
    path = get_config_path("key_point.yaml")
    with path.open("r", encoding="utf-8") as stream:
        result = yaml.safe_load(stream)
    if not isinstance(result, dict):
        raise ValueError("key_point.yaml must contain a mapping")
    return result


def _desired_surface(config: Mapping[str, Any]):
    plan = build_cartesian_plan(config)
    if plan.surface_uv.shape != (200, 2):
        raise ValueError(
            "joint-manifold experiment requires the frozen 200-point heart"
        )
    surface = config["surface"]
    axes = np.asarray(surface["axes_m"], dtype=float)
    pose = surface["chart_pose"]
    local = surface_uv_to_xyz(plan.surface_uv, axes)
    local_normals = surface_normal_xyz(local, axes)
    world, normals = transform_surface_to_world(
        local,
        local_normals,
        pose["position_m"],
        pose["quaternion_wxyz"],
    )
    return plan.surface_uv.copy(), world, normals


def _mujoco_joint_addresses(simulator) -> np.ndarray:
    addresses = []
    for name in simulator.config["robot"]["arm_joint_names"]:
        joint_id = mujoco.mj_name2id(simulator.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint_id < 0:
            raise ValueError(f"MuJoCo joint does not exist: {name}")
        addresses.append(simulator.model.jnt_qposadr[joint_id])
    result = np.asarray(addresses, dtype=int)
    if result.shape != (5,) or len(np.unique(result)) != 5:
        raise ValueError(
            "joint-manifold experiment requires five unique qpos addresses"
        )
    return result


def evaluate_raw_mujoco_fk(simulator, joint_trajectory) -> np.ndarray:
    """Evaluate the raw pen-tip site with deterministic kinematic FK."""
    joints = np.asarray(joint_trajectory, dtype=float)
    if joints.shape != (200, 5) or not np.all(np.isfinite(joints)):
        raise ValueError("joint trajectory must have finite shape (200, 5)")
    addresses = _mujoco_joint_addresses(simulator)
    output = np.empty((200, 3), dtype=float)
    for index, configuration in enumerate(joints):
        simulator.data.qpos[addresses] = configuration
        simulator.data.qvel[:] = 0.0
        mujoco.mj_forward(simulator.model, simulator.data)
        output[index] = simulator.tcp.get_tcp_position(simulator.data)
    return output


def _display_points(output_xyz_m, geometry, normal_offset_m: float) -> np.ndarray:
    points = np.asarray(output_xyz_m, dtype=float)
    gradients = geometry.world_gradients(points)
    normals = gradients / np.linalg.norm(gradients, axis=1, keepdims=True)
    return points + float(normal_offset_m) * normals



def _surface_ink_trace(output_xyz_m, geometry, settings):
    """Create display-only surface ink within a metric contact tolerance.

    Raw FK, feasibility metrics and optimizer states are never projected or changed.
    Radial surface anchoring is used only for the visual ink coordinates.
    """
    tolerance = float(settings.get("surface_contact_tolerance_m", 1.0e-4))
    offset = float(settings["display_normal_offset_m"])
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("surface_contact_tolerance_m must be finite and nonnegative")
    if not np.isfinite(offset) or offset < 0:
        raise ValueError("display_normal_offset_m must be finite and nonnegative")
    points = np.asarray(output_xyz_m, dtype=float)
    local = geometry.local_points(points)
    radius = np.sqrt(np.sum((local / geometry.axes) ** 2, axis=1))
    if np.any(radius <= np.finfo(float).tiny):
        raise ValueError("surface ink is undefined at the ellipsoid centre")
    contact = np.abs(geometry.signed_surface_distance_m(points)) <= tolerance
    anchored = (local / radius[:, None]) @ geometry.rotation.T + geometry.position
    return _display_points(anchored, geometry, offset), contact


def _render_joint_trajectory(
    renderer,
    overlay: ViewerTrajectoryOverlay,
    style,
    joint_trajectory,
    display_points,
    *,
    point_delay_s: float,
    contact_mask,
) -> None:
    """Move every sample; deposit ink only between consecutive surface-contact samples."""
    joints = np.asarray(joint_trajectory, dtype=float)
    points = np.asarray(display_points, dtype=float)
    contact = np.asarray(contact_mask, dtype=bool)
    if contact.shape != (len(points),) or len(joints) != len(points):
        raise ValueError("contact mask and joint trajectory must match display samples")
    addresses = _mujoco_joint_addresses(renderer)
    line = overlay.begin_polyline(style)
    for configuration, point, active in zip(joints, points, contact):
        if not renderer.viewer_running:
            break
        renderer.data.qpos[addresses] = configuration
        renderer.data.qvel[:] = 0.0
        mujoco.mj_forward(renderer.model, renderer.data)
        line.append_point(point, connected=bool(active))
        renderer.viewer_handle.sync()
        if point_delay_s > 0.0:
            time.sleep(point_delay_s)


def _radam_initial_overlay_style(
    settings: Mapping[str, Any],
) -> TrajectoryLineStyle:
    """Build the static Initial Q1 style independently from trial colors."""
    initial = settings.get("initial_Q1")
    if not isinstance(initial, Mapping):
        raise ValueError("RAdam trajectory_overlay.initial_Q1 must be a mapping")
    width = float(initial.get("line_width_px"))
    if not np.isfinite(width) or width <= 0.0:
        raise ValueError("RAdam Initial Q1 line width must be positive")
    return TrajectoryLineStyle(
        label=str(initial.get("label", "Initial Q1")),
        color_name=str(initial.get("color_name", "black")),
        rgba=np.asarray(initial["rgba"], dtype=np.float32),
        width_px=width,
    )


def _open_initial_trajectory_viewer(
    config: Mapping[str, Any],
    joint_trajectory,
    desired_display,
    initial_display,
    desired_style: TrajectoryLineStyle,
    initial_style: TrajectoryLineStyle,
    *,
    show_desired: bool,
    algorithm_name: str,
    shape: str,
    trial_count: int,
    progress_label: str = "Trial",
) -> tuple[SoArm101Simulator, ViewerTrajectoryOverlay]:
    """Open one viewer after initial IK and show the configured initial trace."""
    joints = np.asarray(joint_trajectory, dtype=float)
    if joints.shape != (200, 5) or not np.all(np.isfinite(joints)):
        raise ValueError("initial viewer joint trajectory must have shape (200, 5)")

    renderer = SoArm101Simulator(config, render=True, realtime_render=False)
    try:
        addresses = _mujoco_joint_addresses(renderer)
        renderer.data.qpos[addresses] = joints[0]
        renderer.data.qvel[:] = 0.0
        mujoco.mj_forward(renderer.model, renderer.data)
        viewer = renderer.viewer_handle
        if viewer is None:
            raise RuntimeError("MuJoCo viewer closed during initialization")
        viewer.sync()
        overlay = ViewerTrajectoryOverlay(viewer)
        if show_desired:
            overlay.add_polyline(desired_display, desired_style)
        overlay.add_polyline(initial_display, initial_style)
        overlay.set_run_status(
            algorithm=algorithm_name,
            shape=shape,
            trial_index=0,
            trial_count=trial_count,
            status="Initial IK complete",
            progress_label=progress_label,
        )
        return renderer, overlay
    except Exception:
        renderer.close()
        raise


def _concatenate(parts, keys) -> dict[str, np.ndarray]:
    if not parts:
        raise ValueError("cannot concatenate empty result parts")
    return {key: np.concatenate([part[key] for part in parts], axis=0) for key in keys}


def _stats(values) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or not len(array) or not np.all(np.isfinite(array)):
        raise ValueError("metric input must be a finite non-empty vector")
    return {
        "rmse": float(np.sqrt(np.mean(array * array))),
        "mae": float(np.mean(np.abs(array))),
        "max": float(np.max(np.abs(array))),
    }


def _sample_arrays(
    *,
    trial_index: int,
    desired_uv: np.ndarray,
    desired_xyz: np.ndarray,
    joints: np.ndarray,
    analytical_output: np.ndarray,
    mujoco_output: np.ndarray,
    evaluation,
    membership_tolerance: float,
) -> dict[str, np.ndarray]:
    backend_difference = np.linalg.norm(analytical_output - mujoco_output, axis=1)
    geometric_contact = (
        np.abs(evaluation.implicit_constraint_residual) <= membership_tolerance
    )
    values = {
        "trial_index": np.full(200, int(trial_index), dtype=int),
        "knot_index": np.arange(1, 201, dtype=int),
        "desired_chart_uv": desired_uv.copy(),
        "desired_surface_xyz_m": desired_xyz.copy(),
        "input_joint_position_rad": joints.copy(),
        "analytical_fk_output_xyz_m": analytical_output.copy(),
        "mujoco_fk_output_xyz_m": mujoco_output.copy(),
        "fk_backend_difference_m": backend_difference,
        "position_jacobian": evaluation.position_jacobians.copy(),
        "output_chart_uv": evaluation.output_chart_uv.copy(),
        "desired_metric_tensor_G": evaluation.desired_metric_tensor.copy(),
        "chart_tracking_error_uv": evaluation.chart_tracking_error.copy(),
        "chart_tracking_distance_m": evaluation.chart_tracking_distance_m.copy(),
        "chart_gradient_covector": evaluation.chart_gradient_covector.copy(),
        "chart_to_joint_jacobian": evaluation.chart_to_joint_jacobian.copy(),
        "pullback_metric_H": evaluation.pullback_metric.copy(),
        "tracking_error_xyz_m": evaluation.tracking_error_xyz_m.copy(),
        "tracking_error_norm_m": evaluation.tracking_error_norm_m.copy(),
        "implicit_constraint_residual": evaluation.implicit_constraint_residual.copy(),
        "surface_conformity_distance_m": (
            evaluation.surface_conformity_distance_m.copy()
        ),
        "paper_inward_surface_distance_m": (
            evaluation.inward_surface_distance_m.copy()
        ),
        "joint_manifold_normal": evaluation.joint_manifold_normal.copy(),
        "euclidean_gradient": evaluation.euclidean_gradient.copy(),
        "riemannian_gradient": evaluation.riemannian_gradient.copy(),
        "output_is_on_manifold": geometric_contact.copy(),
        "geometric_contact_active": geometric_contact.copy(),
    }
    if set(values) != set(JOINT_MANIFOLD_SAMPLE_ARRAY_KEYS):
        raise RuntimeError("joint-manifold sample adapter does not match its schema")
    return values


def _optimizer_arrays(trial_index: int, joints, evaluation, step, epsilon: float):
    values = {
        "trial_index": np.asarray([trial_index], dtype=int),
        "input_joint_trajectory_rad": joints[None, ...],
        "next_joint_trajectory_rad": step.next_joint_positions[None, ...],
        "loss_f_qk": np.asarray([evaluation.loss]),
        "tracking_loss": np.asarray([evaluation.tracking_loss]),
        "smoothness_loss": np.asarray([evaluation.smoothness_loss]),
        "accepted_loss_f_qk_plus_1": np.asarray([step.accepted_loss]),
        "accepted_tracking_loss": np.asarray([step.accepted_tracking_loss]),
        "accepted_smoothness_loss": np.asarray([step.accepted_smoothness_loss]),
        "loss_decrease": np.asarray([step.loss_decrease]),
        "eta_k": np.asarray([step.eta_k]),
        "beta_k": np.asarray([step.beta_k]),
        "theta_k": np.asarray([step.theta_k]),
        "epsilon": np.asarray([epsilon]),
        "transported_momentum": step.transported_momentum[None, ...],
        "first_moment_tangent": step.first_moment_tangent[None, ...],
        "block_scalar_second_moment": step.block_scalar_second_moment[None, ...],
        "unfiltered_tangent_step": step.unfiltered_tangent_step[None, ...],
        "q_filtered_tangent_step": step.q_filtered_tangent_step[None, ...],
        "q_filter_correction_norm": step.q_filter_correction_norm[None, ...],
        "error_relative_step_scale": step.error_relative_step_scale[None, ...],
        "error_limited_knot_count": np.asarray(
            [step.error_limited_knot_count], dtype=int
        ),
        "effective_tangent_step": step.effective_tangent_step[None, ...],
        "effective_tangent_step_norm": step.effective_tangent_step_norm[None, ...],
        "primary_retraction_iterations_per_knot": (
            step.primary_retraction_iterations_per_knot[None, ...]
        ),
        "endpoint_closure_retraction_iterations_per_knot": (
            step.endpoint_closure_retraction_iterations_per_knot[None, ...]
        ),
        "retraction_iterations_per_knot": (
            step.retraction.iterations_per_knot[None, ...]
        ),
        "retraction_correction_norm_rad": (
            step.retraction_correction_norm_rad[None, ...]
        ),
        "retraction_implicit_residual": step.retraction.implicit_residual[None, ...],
        "retraction_step_scale": np.asarray([step.retraction_step_scale]),
        "line_search_steps": np.asarray([step.line_search_steps], dtype=int),
        "directional_derivative": np.asarray([step.directional_derivative]),
        "descent_cosine": np.asarray([step.descent_cosine]),
        "momentum_restarted": np.asarray([step.momentum_restarted], dtype=bool),
        "maximum_transport_norm_error": np.asarray([step.maximum_transport_norm_error]),
    }
    if set(values) != set(JOINT_MANIFOLD_OPTIMIZER_ARRAY_KEYS):
        raise RuntimeError("joint-manifold optimizer adapter does not match its schema")
    return values


def _trial_metrics(
    *,
    trial_index: int,
    evaluation,
    step,
    kinematics: StandardDHPenKinematics,
    analytical_output: np.ndarray,
    mujoco_output: np.ndarray,
    membership_tolerance: float,
    epsilon: float,
    wall_time_s: float,
) -> dict[str, Any]:
    tracking = _stats(evaluation.tracking_error_norm_m)
    increment_error = np.diff(evaluation.tracking_error_xyz_m, axis=0)
    increment_error_norm = np.linalg.norm(increment_error, axis=1)
    second_difference_error = np.diff(evaluation.tracking_error_xyz_m, n=2, axis=0)
    output_segment_length = np.linalg.norm(
        np.diff(evaluation.output_positions, axis=0), axis=1
    )
    conformity = _stats(evaluation.surface_conformity_distance_m)
    inward_distance = _stats(evaluation.inward_surface_distance_m)
    residual = np.abs(evaluation.implicit_constraint_residual)
    geometric_contact = np.asarray(residual <= membership_tolerance, dtype=bool)
    if geometric_contact.shape != (200,):
        raise ValueError("geometric contact ratio requires exactly 200 canonical knots")
    geometric_contact_ratio = float(np.count_nonzero(geometric_contact) / 200)
    limit_margin = kinematics.joint_limit_margin(step.next_joint_positions)
    finite_arrays = (
        evaluation.output_positions,
        evaluation.position_jacobians,
        evaluation.euclidean_gradient,
        evaluation.riemannian_gradient,
        step.next_joint_positions,
        step.first_moment_tangent,
        step.block_scalar_second_moment,
    )
    return {
        "trial_index": int(trial_index),
        "trial_status": "completed",
        "failure_reason": "",
        "sample_count": 200,
        "loss_f_qk": evaluation.loss,
        "tracking_loss": evaluation.tracking_loss,
        "smoothness_loss": evaluation.smoothness_loss,
        "accepted_loss_f_qk_plus_1": step.accepted_loss,
        "loss_decrease": step.loss_decrease,
        "tracking_rmse_m": tracking["rmse"],
        "tracking_mae_m": tracking["mae"],
        "tracking_max_m": tracking["max"],
        "trajectory_increment_error_rmse_m": float(
            np.sqrt(np.mean(increment_error_norm * increment_error_norm))
        ),
        "trajectory_second_difference_error_max_m": float(
            np.max(np.linalg.norm(second_difference_error, axis=1))
        ),
        "trajectory_segment_length_cv": float(
            np.std(output_segment_length) / np.mean(output_segment_length)
        ),
        "surface_conformity_rmse_m": conformity["rmse"],
        "surface_conformity_max_m": conformity["max"],
        "implicit_constraint_residual_mean_abs": float(np.mean(residual)),
        "implicit_constraint_residual_max_abs": float(np.max(residual)),
        "manifold_membership_ratio": geometric_contact_ratio,
        "geometric_contact_ratio": geometric_contact_ratio,
        "paper_inward_surface_distance_mean_m": float(
            np.mean(evaluation.inward_surface_distance_m)
        ),
        "paper_inward_surface_distance_max_m": inward_distance["max"],
        "minimum_joint_limit_margin_rad": float(np.min(limit_margin)),
        "joint_limit_violation": bool(np.any(limit_margin < 0.0)),
        "maximum_fk_backend_difference_m": float(
            np.max(np.linalg.norm(analytical_output - mujoco_output, axis=1))
        ),
        "global_euclidean_gradient_norm": (evaluation.global_euclidean_gradient_norm),
        "global_riemannian_gradient_norm": (evaluation.global_riemannian_gradient_norm),
        "global_update_norm": step.global_update_norm,
        "eta_k": step.eta_k,
        "beta_k": step.beta_k,
        "theta_k": step.theta_k,
        "epsilon": epsilon,
        "retraction_success": step.retraction.success,
        "retraction_failure_count": 0,
        "maximum_primary_retraction_iterations": int(
            np.max(step.primary_retraction_iterations_per_knot)
        ),
        "maximum_endpoint_closure_retraction_iterations": int(
            np.max(step.endpoint_closure_retraction_iterations_per_knot)
        ),
        "maximum_retraction_iterations": int(
            np.max(step.retraction.iterations_per_knot)
        ),
        "maximum_retraction_correction_norm_rad": float(
            np.max(step.retraction_correction_norm_rad)
        ),
        "retraction_step_scale": step.retraction_step_scale,
        "line_search_steps": step.line_search_steps,
        "directional_derivative": step.directional_derivative,
        "descent_cosine": step.descent_cosine,
        "momentum_restarted": step.momentum_restarted,
        "error_limited_knot_count": step.error_limited_knot_count,
        "maximum_retraction_residual_abs": float(
            np.max(np.abs(step.retraction.implicit_residual))
        ),
        "minimum_joint_manifold_normal_norm": (step.retraction.minimum_normal_norm),
        "maximum_transport_norm_error": step.maximum_transport_norm_error,
        "all_values_finite": bool(
            all(np.all(np.isfinite(array)) for array in finite_arrays)
        ),
        "trial_wall_time_s": float(wall_time_s),
    }


def _initial_arrays(initial: InitialJointTrajectory) -> dict[str, np.ndarray]:
    return {
        "initial_joint_position_rad": initial.joint_positions_rad,
        "intended_initial_surface_xyz_m": initial.intended_surface_xyz_m,
        "initial_fk_output_xyz_m": initial.fk_output_xyz_m,
        "initialization_ik_success": initial.ik_success,
        "initialization_ik_position_error_m": initial.ik_position_error_m,
        "initialization_ik_iterations": initial.ik_iterations,
        "post_retraction_constraint_residual": (
            initial.post_retraction_constraint_residual
        ),
    }


def _manifest(
    config: Mapping[str, Any],
    contract: Mapping[str, Any],
    *,
    experiment_id: str,
    run_id: str,
    trial_count: int,
    initial_surface: InitialTrajectory,
    initial_joint: InitialJointTrajectory,
    desired_uv: np.ndarray,
    desired_xyz: np.ndarray,
    dh_csv: Path,
) -> dict[str, Any]:
    settings = config["radam_experiment"]
    return {
        "experiment_id": experiment_id,
        "run_id": run_id,
        "method": _SUPPORTED_METHOD,
        "initialization_case": initial_surface.selection,
        "run_status": "running",
        "failure_reason": None,
        "paper_run_readiness": contract["paper_run_readiness"],
        "experiment_semantics": (
            "single_layer_joint_configuration_implicit_manifold_fk_only"
        ),
        "optimization_variable": "Q_k with shape (200,5) joint radians",
        "raw_output": "MuJoCo pen_tip position from mj_forward; never projected",
        "formal_trial_ik_call_count": 0,
        "offline_initialization_ik_call_count": 200,
        "experiment_scope": "learning_based_model_error_compensation",
        "model_mismatch_injection": "not_implemented",
        "geometric_contact_definition": dict(contract["geometric_contact_metric"]),
        "trial_count_requested": int(trial_count),
        "canonical_knot_count": 200,
        "resolved_config_snapshot": dict(config),
        "resolved_config_sha256": _sha256_mapping(config),
        "source_revision": _source_tree_sha256(),
        "dh_csv_sha256": _sha256_file(dh_csv),
        "mjcf_sha256": {
            "robot": _sha256_file(get_robot_mjcf()),
            "scene": _sha256_file(get_drawing_scene_path()),
        },
        "mesh_sha256": {
            name: _sha256_file(get_description_mesh_path(name))
            for name in ("pen.STL", "pen_holder.STL", "test_subject.STL")
        },
        "package_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "mujoco": mujoco.__version__,
            "pyyaml": yaml.__version__,
        },
        "surface_geometry": {
            "axes_m": list(config["surface"]["axes_m"]),
            "chart_pose": dict(config["surface"]["chart_pose"]),
            "stl_role": "visualization_only",
        },
        "objective": dict(settings["objective"]),
        "optimizer_parameters": dict(settings["optimizer"]),
        "joint_manifold_geometry": dict(settings["joint_manifold"]),
        "initialization_solver": dict(settings["initialization_solver"]),
        "initialization_generation_rule": initial_surface.generation_rule,
        "initialization_generation_parameters": dict(
            initial_surface.generation_parameters
        ),
        "initial_joint_trajectory_sha256": _sha256_arrays(
            initial_joint.joint_positions_rad,
            initial_joint.fk_output_xyz_m,
        ),
        "desired_trajectory_sha256": _sha256_arrays(desired_uv, desired_xyz),
        "desired_chart_uv": desired_uv.tolist(),
        "desired_surface_xyz_m": desired_xyz.tolist(),
        "randomness": {"stochastic": False},
    }


def run_radam_experiment(
    config: Mapping[str, Any],
    output_root,
    *,
    experiment_id: str,
    trial_count: int | None = None,
    render_every: int | None = None,
    initialization_case: str | None = None,
    keep_final_viewer_open: bool | None = None,
    progress_callback: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    """Run 10 FK-only trials with strict raw-output manifold membership."""
    config = deepcopy(dict(config))
    settings = config.get("radam_experiment")
    if not isinstance(settings, Mapping):
        raise ValueError("config requires radam_experiment mapping")
    if settings.get("method") != _SUPPORTED_METHOD:
        raise ValueError("radam_experiment.method must be radam_ilc")
    if settings.get("mode") != "joint_configuration_implicit_manifold":
        raise ValueError(f"unsupported radam_experiment.mode: {settings.get('mode')!r}")
    trial_count = int(settings["trial_count"] if trial_count is None else trial_count)
    render_every = int(
        settings["render_every_trials"] if render_every is None else render_every
    )
    if not 1 <= trial_count <= 10:
        raise ValueError("trial_count must lie in [1, 10]")
    if render_every < 0:
        raise ValueError("render_every must be non-negative")
    if keep_final_viewer_open is None:
        keep_final_viewer_open = bool(settings["wait_for_final_viewer_close"])

    contract = _contract()
    readiness = contract.get("paper_run_readiness")
    if readiness != "ready":
        raise ValueError("key_point.yaml paper_run_readiness must be ready")
    desired_uv, desired_xyz, desired_normals = _desired_surface(config)
    initialization = settings["initialization"]
    if initialization_case is not None:
        initialization["selected_case"] = str(initialization_case)
    initial_surface = build_initial_trajectory(
        desired_uv,
        initialization,
        selection=initialization.get("selected_case"),
        center_uv=config["trajectory_validation"]["heart"]["center_uv"],
        cap_radius=config["trajectory_validation"]["heart"]["cap_radius"],
    )

    dh_csv = get_config_path("soarm101_pen_standard_dh.csv")
    kinematics = StandardDHPenKinematics(dh_csv)
    pose = config["surface"]["chart_pose"]
    output_geometry = EllipsoidOutputGeometry(
        config["surface"]["axes_m"],
        pose["position_m"],
        pose["quaternion_wxyz"],
    )
    manifold_settings = settings["joint_manifold"]
    manifold = ImplicitJointManifold(
        kinematics,
        output_geometry,
        projection_damping=manifold_settings["projection_damping"],
        regularity_tolerance=manifold_settings["regularity_tolerance"],
        membership_tolerance=manifold_settings["membership_tolerance"],
        retraction_max_iterations=manifold_settings["retraction_max_iterations"],
        metric_regularization=manifold_settings["metric_regularization"],
    )
    membership_tolerance = manifold.membership_tolerance
    backend_tolerance = float(settings["fk_backend_tolerance_m"])

    headless = SoArm101Simulator(config, render=False)
    retained_renderer = None
    try:
        initial_joint = build_initial_joint_trajectory(
            config, headless, initial_surface, manifold
        )
        joints = initial_joint.joint_positions_rad.copy()
        objective_settings = settings["objective"]
        objective = JointTrackingObjective(
            manifold,
            desired_xyz,
            desired_chart_uv=desired_uv,
            cubic_weight_per_m=objective_settings["cubic_weight_per_m"],
            smoothness_weight=objective_settings["smoothness_weight"],
        )
        optimizer_settings = settings["optimizer"]
        q_filter_settings = optimizer_settings["q_filter"]
        optimizer = JointManifoldRAdam(
            manifold,
            200,
            objective,
            eta_0=optimizer_settings["eta_0"],
            beta=optimizer_settings["beta"],
            theta_0=optimizer_settings["theta_0"],
            epsilon=optimizer_settings["epsilon"],
            eta_decay_power=optimizer_settings["eta_decay_power"],
            theta_approach_power=optimizer_settings["theta_approach_power"],
            maximum_backtracking_steps=optimizer_settings["maximum_backtracking_steps"],
            armijo_coefficient=optimizer_settings["armijo_coefficient"],
            loss_acceptance_atol=optimizer_settings["loss_acceptance_atol"],
            minimum_descent_cosine=optimizer_settings["minimum_descent_cosine"],
            q_filter_kernel=q_filter_settings["kernel"],
            q_filter_passes=q_filter_settings["passes"],
            maximum_step_to_error_ratio=optimizer_settings[
                "maximum_step_to_error_ratio"
            ],
            step_error_floor_m=optimizer_settings["step_error_floor_m"],
            endpoint_closure=True,
        )

        def validated_raw_candidate(candidate_joints):
            analytical_candidate = kinematics.positions(candidate_joints)
            raw_candidate = evaluate_raw_mujoco_fk(headless, candidate_joints)
            candidate_backend_difference = np.linalg.norm(
                analytical_candidate - raw_candidate, axis=1
            )
            if np.max(candidate_backend_difference) > backend_tolerance:
                raise RuntimeError(
                    "candidate standard-DH and MuJoCo FK disagree beyond tolerance"
                )
            return raw_candidate

        run_id = f"{_SUPPORTED_METHOD}_{initial_surface.case_id}"
        recorder = JointManifoldRunRecorder(
            output_root,
            experiment_id=experiment_id,
            run_id=run_id,
            method=_SUPPORTED_METHOD,
            initialization_case=initial_surface.selection,
            membership_tolerance=membership_tolerance,
        )
        manifest_path = recorder.output_directory / "run_manifest.yaml"
        if manifest_path.exists():
            raise FileExistsError(
                f"run output already exists; choose another experiment_id: {manifest_path}"
            )
        manifest = _manifest(
            config,
            contract,
            experiment_id=experiment_id,
            run_id=run_id,
            trial_count=trial_count,
            initial_surface=initial_surface,
            initial_joint=initial_joint,
            desired_uv=desired_uv,
            desired_xyz=desired_xyz,
            dh_csv=dh_csv,
        )
        recorder.write_manifest(manifest)
        recorder.write_initial_joint_trajectory(_initial_arrays(initial_joint))

        render_schedule = set(rendered_trial_indices(trial_count, render_every))
        overlay_settings = settings["trajectory_overlay"]
        comparison_trials = sorted(render_schedule)
        desired_style, trial_styles = trajectory_overlay_styles(
            overlay_settings, comparison_trials
        )
        initial_style = _radam_initial_overlay_style(overlay_settings)
        display_offset = float(overlay_settings["display_normal_offset_m"])
        desired_display = desired_xyz + display_offset * desired_normals
        initial_display = _display_points(
            evaluate_raw_mujoco_fk(headless, joints),
            output_geometry,
            display_offset,
        )
        render_delay = float(settings["render_point_delay_s"])
        saved_display_traces: dict[int, np.ndarray] = {}
        saved_contact_masks: dict[int, np.ndarray] = {}
        retained_overlay = None
        sample_parts = []
        optimizer_parts = []
        completed_count = 0
        rendered_trials = []
        checkpoint_every = int(settings["raw_checkpoint_every_trials"])

        if render_every > 0:
            retained_renderer, retained_overlay = _open_initial_trajectory_viewer(
                config,
                joints,
                desired_display,
                initial_display,
                desired_style,
                initial_style,
                show_desired=bool(overlay_settings["desired"].get("visible", True)),
                algorithm_name=_VIEWER_ALGORITHM_NAME,
                shape=initial_surface.selection,
                trial_count=trial_count,
            )

        if progress_callback is not None:
            progress_callback(0, "Running")

        for trial_index in range(1, trial_count + 1):
            trial_start = time.perf_counter()
            try:
                analytical_output = kinematics.positions(joints)
                mujoco_output = evaluate_raw_mujoco_fk(headless, joints)
                backend_difference = np.linalg.norm(
                    analytical_output - mujoco_output, axis=1
                )
                if np.max(backend_difference) > backend_tolerance:
                    raise RuntimeError(
                        "standard-DH and MuJoCo FK disagree beyond the frozen tolerance"
                    )
                evaluation = objective.evaluate(
                    joints, raw_output_positions=mujoco_output
                )
                if np.max(np.abs(evaluation.implicit_constraint_residual)) > (
                    membership_tolerance
                ):
                    raise RuntimeError(
                        "raw MuJoCo FK output left the implicit joint manifold"
                    )
                step = optimizer.step(
                    joints,
                    evaluation,
                    raw_output_evaluator=validated_raw_candidate,
                )
                sample = _sample_arrays(
                    trial_index=trial_index,
                    desired_uv=desired_uv,
                    desired_xyz=desired_xyz,
                    joints=joints,
                    analytical_output=analytical_output,
                    mujoco_output=mujoco_output,
                    evaluation=evaluation,
                    membership_tolerance=membership_tolerance,
                )
                optimizer_sample = _optimizer_arrays(
                    trial_index,
                    joints,
                    evaluation,
                    step,
                    optimizer_settings["epsilon"],
                )
                metrics = _trial_metrics(
                    trial_index=trial_index,
                    evaluation=evaluation,
                    step=step,
                    kinematics=kinematics,
                    analytical_output=analytical_output,
                    mujoco_output=mujoco_output,
                    membership_tolerance=membership_tolerance,
                    epsilon=optimizer_settings["epsilon"],
                    wall_time_s=time.perf_counter() - trial_start,
                )
                recorder.append_trial_metrics(metrics)
                sample_parts.append(sample)
                optimizer_parts.append(optimizer_sample)
                completed_count += 1
                if progress_callback is not None:
                    progress_callback(completed_count, "Running")

                if trial_index in comparison_trials:
                    ink_points, ink_contact = _surface_ink_trace(
                        mujoco_output, output_geometry, overlay_settings
                    )
                    saved_display_traces[trial_index] = ink_points
                    saved_contact_masks[trial_index] = ink_contact
                if trial_index in render_schedule:
                    rendered_trials.append(trial_index)
                    if (
                        retained_renderer is None
                        or not retained_renderer.viewer_running
                    ):
                        if retained_renderer is not None:
                            retained_renderer.close()
                        retained_renderer, retained_overlay = (
                            _open_initial_trajectory_viewer(
                                config,
                                initial_joint.joint_positions_rad,
                                desired_display,
                                initial_display,
                                desired_style,
                                initial_style,
                                show_desired=bool(
                                    overlay_settings["desired"].get("visible", True)
                                ),
                                algorithm_name=_VIEWER_ALGORITHM_NAME,
                                shape=initial_surface.selection,
                                trial_count=trial_count,
                            )
                        )
                        for saved_trial in comparison_trials:
                            if saved_trial >= trial_index:
                                break
                            if saved_trial in saved_display_traces:
                                retained_overlay.add_polyline(
                                    saved_display_traces[saved_trial],
                                    trial_styles[saved_trial],
                                    segment_mask=(saved_contact_masks[saved_trial][:-1]
                                                  & saved_contact_masks[saved_trial][1:]),
                                )
                    if (
                        retained_overlay is not None
                        and retained_renderer.viewer_running
                    ):
                        retained_overlay.set_run_status(
                            algorithm=_VIEWER_ALGORITHM_NAME,
                            shape=initial_surface.selection,
                            trial_index=trial_index,
                            trial_count=trial_count,
                            status="Rendering trajectory",
                        )
                        _render_joint_trajectory(
                            retained_renderer,
                            retained_overlay,
                            trial_styles[trial_index],
                            joints,
                            saved_display_traces[trial_index],
                            point_delay_s=render_delay,
                            contact_mask=saved_contact_masks[trial_index],
                        )
                        if retained_renderer.viewer_running:
                            retained_overlay.set_run_status(
                                algorithm=_VIEWER_ALGORITHM_NAME,
                                shape=initial_surface.selection,
                                trial_index=trial_index,
                                trial_count=trial_count,
                                status=(
                                    "Completed"
                                    if trial_index == trial_count
                                    else "Running in background"
                                ),
                            )
                joints = step.next_joint_positions.copy()
            except Exception as exc:
                recorder.append_trial_metrics(
                    {
                        "trial_index": trial_index,
                        "trial_status": "invalid",
                        "failure_reason": f"{type(exc).__name__}: {exc}",
                    }
                )
                if progress_callback is not None:
                    progress_callback(completed_count, "Failed")
                break

            if sample_parts and (
                trial_index % checkpoint_every == 0 or trial_index == trial_count
            ):
                recorder.write_sample_arrays(
                    _concatenate(sample_parts, JOINT_MANIFOLD_SAMPLE_ARRAY_KEYS),
                    overwrite=True,
                )
                recorder.write_optimizer_arrays(
                    _concatenate(optimizer_parts, JOINT_MANIFOLD_OPTIMIZER_ARRAY_KEYS),
                    overwrite=True,
                )

        # A geometry/recording failure can occur between periodic checkpoints.
        # Preserve every already-completed trial before producing the failed
        # run summary; the formal contract never silently discards those rows.
        if sample_parts:
            recorder.write_sample_arrays(
                _concatenate(sample_parts, JOINT_MANIFOLD_SAMPLE_ARRAY_KEYS),
                overwrite=True,
            )
            recorder.write_optimizer_arrays(
                _concatenate(optimizer_parts, JOINT_MANIFOLD_OPTIMIZER_ARRAY_KEYS),
                overwrite=True,
            )

        trial_csv = recorder.output_directory / "trial_metrics.csv"
        rows = read_joint_manifold_trials(trial_csv)
        run_summary = aggregate_joint_manifold_run(
            rows, expected_trial_count=trial_count
        )
        run_summary["desired_trajectory_sha256"] = manifest[
            "desired_trajectory_sha256"
        ]
        run_summary["initial_joint_trajectory_sha256"] = manifest[
            "initial_joint_trajectory_sha256"
        ]
        recorder.write_run_summary(run_summary)
        manifest["completed_trial_count"] = completed_count
        manifest["rendered_trials"] = rendered_trials
        manifest["run_status"] = (
            "completed" if completed_count == trial_count else "failed"
        )
        manifest["failure_reason"] = (
            None
            if completed_count == trial_count
            else f"only {completed_count}/{trial_count} trials completed"
        )
        recorder.write_manifest(manifest, overwrite=True)
        summary = {
            "experiment_id": experiment_id,
            "run_id": run_id,
            "method": _SUPPORTED_METHOD,
            "mode": settings["mode"],
            "initialization_case": initial_surface.selection,
            "trial_count": trial_count,
            "completed_trial_count": completed_count,
            "rendered_trials": rendered_trials,
            "strict_membership_tolerance": membership_tolerance,
            "formal_trial_ik_call_count": 0,
            "output_directory": str(recorder.output_directory),
            "run_status": manifest["run_status"],
        }
        if completed_count and settings.get("generate_result_plots", True):
            from ...evaluation.comparison_report import generate_experiment_surface_plot

            plot_paths = generate_experiment_surface_plot(recorder.output_directory)
            summary["surface_distance_plots"] = {
                key: str(path) for key, path in plot_paths.items()
            }
        if (
            retained_overlay is not None
            and retained_renderer is not None
            and retained_renderer.viewer_running
        ):
            retained_overlay.set_run_status(
                algorithm=_VIEWER_ALGORITHM_NAME,
                shape=initial_surface.selection,
                trial_index=completed_count,
                trial_count=trial_count,
                status=(
                    "Completed"
                    if completed_count == trial_count
                    else "Experiment failed"
                ),
            )
        if (
            keep_final_viewer_open
            and retained_renderer is not None
            and retained_renderer.viewer_running
        ):
            if progress_callback is not None:
                progress_callback(completed_count, "Waiting for window")
            else:
                print(
                    "Joint-manifold RAdam data saved; close the MuJoCo window to exit the command.",
                    flush=True,
                )
            retained_renderer.wait_for_viewer_close()
        if progress_callback is not None:
            progress_callback(
                completed_count,
                "Completed" if completed_count == trial_count else "Failed",
            )
        return summary
    finally:
        headless.close()
        if retained_renderer is not None:
            retained_renderer.close()
