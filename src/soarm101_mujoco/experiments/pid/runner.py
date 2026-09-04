"""Execute the sequential PID baseline on the shared kinematic MuJoCo plant."""

from __future__ import annotations

from copy import deepcopy
import platform
import time
from typing import Any, Callable, Mapping

import mujoco
import numpy as np
import yaml

from ...control.cartesian_pid import ResolvedRateCartesianPID
from ...core.paths import (
    get_config_path,
    get_description_mesh_path,
    get_drawing_scene_path,
    get_robot_mjcf,
)
from ...core.simulator import SoArm101Simulator
from ...drawing.viewer_trace import TrajectoryLineStyle
from ...evaluation.pid_recorder import (
    PID_SAMPLE_ARRAY_KEYS,
    PIDRunRecorder,
    aggregate_pid_seed,
    read_pid_trials,
)
from ...kinematics.dh import StandardDHPenKinematics
from ...optimization.joint_manifold import (
    EllipsoidOutputGeometry,
    ImplicitJointManifold,
)
from ..trajectory_overlay import rendered_trial_indices
from ..radam.initialization import build_initial_trajectory
from ..radam.joint_initialization import (
    InitialJointTrajectory,
    build_initial_joint_trajectory,
)
from ..radam.runner import (
    _concatenate,
    _contract,
    _desired_surface,
    _display_points,
    _initial_arrays,
    _mujoco_joint_addresses,
    _open_initial_trajectory_viewer,
    _render_joint_trajectory,
    _sha256_arrays,
    _sha256_file,
    _sha256_mapping,
    _source_tree_sha256,
    _stats,
    evaluate_raw_mujoco_fk,
)


_SUPPORTED_METHOD = "pid"
_VIEWER_ALGORITHM_NAME = "PID"
_EXECUTION_COUNT = 1


def _pid_controller(
    kinematics: StandardDHPenKinematics, settings: Mapping[str, Any]
) -> ResolvedRateCartesianPID:
    controller = settings.get("controller")
    if not isinstance(controller, Mapping):
        raise ValueError("pid_experiment requires controller mapping")
    if controller.get("canonical_step_unit") != "knot_not_physical_second":
        raise ValueError("PID canonical clock must not be labelled physical seconds")
    if not bool(controller.get("initialize_state_before_execution")):
        raise ValueError("PID controller state must initialize before execution")
    return ResolvedRateCartesianPID(
        kinematics,
        kp=controller["kp"],
        ki=controller["ki"],
        kd=controller["kd"],
        canonical_step=controller["canonical_step"],
        integral_state_limit_m_knot=controller["integral_state_limit_m_knot"],
        maximum_cartesian_correction_m=controller[
            "maximum_cartesian_correction_m"
        ],
        jacobian_damping=controller["jacobian_damping"],
        maximum_joint_correction_rad=controller["maximum_joint_correction_rad"],
    )


def _overlay_style(
    settings: Mapping[str, Any], key: str, default_label: str
) -> TrajectoryLineStyle:
    configured = settings.get(key)
    if not isinstance(configured, Mapping):
        raise ValueError(f"PID trajectory_overlay requires {key} style")
    rgba = np.asarray(configured.get("rgba"), dtype=np.float32)
    if rgba.shape != (4,) or not np.all(np.isfinite(rgba)):
        raise ValueError(f"PID {key} rgba must contain four finite values")
    width = float(configured.get("line_width_px"))
    if not np.isfinite(width) or width <= 0.0:
        raise ValueError(f"PID {key} line width must be positive and finite")
    return TrajectoryLineStyle(
        label=str(configured.get("label", default_label)),
        color_name=str(configured.get("color_name", "black")),
        rgba=rgba,
        width_px=width,
    )


def _pid_sample_arrays(
    *,
    trial_index: int,
    desired_uv: np.ndarray,
    desired_xyz: np.ndarray,
    result,
    analytical_output: np.ndarray,
    mujoco_output: np.ndarray,
    geometry: EllipsoidOutputGeometry,
    membership_tolerance: float,
) -> dict[str, np.ndarray]:
    tracking_error = mujoco_output - desired_xyz
    residual = geometry.implicit_residual(mujoco_output)
    geometric_contact = np.abs(residual) <= membership_tolerance
    values = {
        "trial_index": np.full(200, int(trial_index), dtype=int),
        "knot_index": np.arange(1, 201, dtype=int),
        "desired_chart_uv": desired_uv.copy(),
        "desired_surface_xyz_m": desired_xyz.copy(),
        "nominal_joint_position_rad": result.nominal_joint_positions_rad.copy(),
        "nominal_joint_increment_rad": result.nominal_joint_increment_rad.copy(),
        "pre_feedback_joint_position_rad": (
            result.pre_feedback_joint_positions_rad.copy()
        ),
        "measured_pre_feedback_mujoco_fk_xyz_m": (
            result.measured_pre_feedback_output_xyz_m.copy()
        ),
        "feedback_error_xyz_m": result.feedback_error_xyz_m.copy(),
        "proportional_term_xyz_m": result.proportional_term_xyz_m.copy(),
        "integral_state_xyz_m_knot": result.integral_state_xyz_m_knot.copy(),
        "integral_term_xyz_m": result.integral_term_xyz_m.copy(),
        "derivative_state_xyz_m_per_knot": (
            result.derivative_state_xyz_m_per_knot.copy()
        ),
        "derivative_term_xyz_m": result.derivative_term_xyz_m.copy(),
        "unsaturated_feedback_xyz_m": result.unsaturated_feedback_xyz_m.copy(),
        "feedback_correction_xyz_m": result.feedback_correction_xyz_m.copy(),
        "feedback_saturated": result.feedback_saturated.copy(),
        "joint_correction_rad": result.joint_correction_rad.copy(),
        "joint_correction_saturated": result.joint_correction_saturated.copy(),
        "commanded_joint_position_rad": result.commanded_joint_positions_rad.copy(),
        "measured_post_feedback_mujoco_fk_xyz_m": (
            result.measured_post_feedback_output_xyz_m.copy()
        ),
        "pre_feedback_joint_limit_clipped": (
            result.pre_feedback_joint_limit_clipped.copy()
        ),
        "joint_limit_clipped": result.joint_limit_clipped.copy(),
        "analytical_fk_output_xyz_m": analytical_output.copy(),
        "mujoco_fk_output_xyz_m": mujoco_output.copy(),
        "online_measurement_replay_difference_m": np.linalg.norm(
            result.measured_post_feedback_output_xyz_m - mujoco_output, axis=1
        ),
        "fk_backend_difference_m": np.linalg.norm(
            analytical_output - mujoco_output, axis=1
        ),
        "tracking_error_xyz_m": tracking_error,
        "tracking_error_norm_m": np.linalg.norm(tracking_error, axis=1),
        "implicit_constraint_residual": residual,
        "surface_conformity_distance_m": geometry.conformity_distance_m(
            mujoco_output
        ),
        "paper_inward_surface_distance_m": geometry.inward_surface_distance_m(
            mujoco_output
        ),
        "output_is_on_manifold": geometric_contact.copy(),
        "geometric_contact_active": geometric_contact.copy(),
    }
    if set(values) != set(PID_SAMPLE_ARRAY_KEYS):
        raise RuntimeError("PID sample adapter does not match its schema")
    return values


def _pid_trial_metrics(
    *,
    trial_index: int,
    result,
    sample: Mapping[str, np.ndarray],
    controller: ResolvedRateCartesianPID,
    kinematics: StandardDHPenKinematics,
    wall_time_s: float,
) -> dict[str, Any]:
    tracking = _stats(sample["tracking_error_norm_m"])
    conformity = _stats(sample["surface_conformity_distance_m"])
    inward_distance = np.asarray(
        sample["paper_inward_surface_distance_m"], dtype=float
    )
    residual = np.abs(sample["implicit_constraint_residual"])
    geometric_contact = np.asarray(sample["geometric_contact_active"], dtype=bool)
    if geometric_contact.shape != (200,):
        raise ValueError("geometric contact ratio requires exactly 200 canonical knots")
    geometric_contact_ratio = float(np.count_nonzero(geometric_contact) / 200)
    feedback_norm = np.linalg.norm(result.feedback_correction_xyz_m, axis=1)
    joint_correction_norm = np.linalg.norm(result.joint_correction_rad, axis=1)
    limit_margin = kinematics.joint_limit_margin(
        result.commanded_joint_positions_rad
    )
    finite_arrays = tuple(np.asarray(sample[key]) for key in PID_SAMPLE_ARRAY_KEYS)
    output = np.asarray(sample["mujoco_fk_output_xyz_m"], dtype=float)
    return {
        "trial_index": int(trial_index),
        "trial_status": "completed",
        "failure_reason": "",
        "sample_count": 200,
        "trial_domain_learning_enabled": False,
        "pid_state_initialized_before_execution": True,
        "pre_feedback_measurement_count": 200,
        "post_feedback_measurement_count": 200,
        "prefeedback_tracking_rmse_m": _stats(
            np.linalg.norm(result.feedback_error_xyz_m, axis=1)
        )["rmse"],
        "tracking_rmse_m": tracking["rmse"],
        "tracking_mae_m": tracking["mae"],
        "tracking_p95_m": tracking["p95"],
        "tracking_max_m": tracking["max"],
        "surface_conformity_rmse_m": conformity["rmse"],
        "surface_conformity_p95_m": conformity["p95"],
        "surface_conformity_max_m": conformity["max"],
        "implicit_constraint_residual_mean_abs": float(np.mean(residual)),
        "implicit_constraint_residual_max_abs": float(np.max(residual)),
        "manifold_membership_ratio": geometric_contact_ratio,
        "geometric_contact_ratio": geometric_contact_ratio,
        "paper_inward_surface_distance_mean_m": float(np.mean(inward_distance)),
        "paper_inward_surface_distance_p95_m": float(
            np.quantile(inward_distance, 0.95)
        ),
        "paper_inward_surface_distance_max_m": float(np.max(inward_distance)),
        "minimum_joint_limit_margin_rad": float(np.min(limit_margin)),
        "pre_feedback_joint_limit_clipping_ratio": float(
            np.mean(result.pre_feedback_joint_limit_clipped)
        ),
        "joint_limit_clipping_ratio": float(np.mean(result.joint_limit_clipped)),
        "maximum_online_measurement_replay_difference_m": float(
            np.max(sample["online_measurement_replay_difference_m"])
        ),
        "maximum_fk_backend_difference_m": float(
            np.max(sample["fk_backend_difference_m"])
        ),
        "mean_feedback_correction_m": float(np.mean(feedback_norm)),
        "maximum_feedback_correction_m": float(np.max(feedback_norm)),
        "feedback_saturation_ratio": float(np.mean(result.feedback_saturated)),
        "mean_joint_correction_rad": float(np.mean(joint_correction_norm)),
        "maximum_joint_correction_rad": float(np.max(joint_correction_norm)),
        "joint_correction_saturation_ratio": float(
            np.mean(result.joint_correction_saturated)
        ),
        "executed_endpoint_gap_m": float(np.linalg.norm(output[-1] - output[0])),
        "kp": controller.kp,
        "ki": controller.ki,
        "kd": controller.kd,
        "canonical_step": controller.canonical_step,
        "jacobian_damping": controller.jacobian_damping,
        "all_values_finite": bool(
            all(np.all(np.isfinite(array)) for array in finite_arrays)
        ),
        "trial_wall_time_s": float(wall_time_s),
    }


def _manifest(
    config: Mapping[str, Any],
    contract: Mapping[str, Any],
    *,
    experiment_id: str,
    run_id: str,
    seed: int,
    initial_surface,
    initial_joint: InitialJointTrajectory,
    desired_uv: np.ndarray,
    desired_xyz: np.ndarray,
    dh_csv,
) -> dict[str, Any]:
    settings = config["pid_experiment"]
    return {
        "experiment_id": experiment_id,
        "run_id": run_id,
        "method": _SUPPORTED_METHOD,
        "seed": int(seed),
        "initialization_case": initial_surface.selection,
        "run_status": "running",
        "failure_reason": None,
        "paper_run_readiness": contract["paper_run_readiness"],
        "experiment_semantics": (
            "single_sequential_closed_loop_pid_path_execution_"
            "no_trial_domain_learning_kinematic_fk"
        ),
        "formal_trial_ik_call_count": 0,
        "offline_initialization_ik_call_count": 200,
        "execution_count_requested": _EXECUTION_COUNT,
        "trial_domain_learning_enabled": False,
        "controller_state_initialized_before_execution": True,
        "pre_feedback_measurement_count": 200,
        "post_feedback_measurement_count": 200,
        "feedback_state_propagation": (
            "previous_command_plus_current_nominal_joint_increment"
        ),
        "experiment_scope": "deterministic_kinematic_fk_only",
        "canonical_controller_clock": "knot_index_not_physical_seconds",
        "output_projection_enabled": False,
        "joint_manifold_retraction_enabled": False,
        "geometric_contact_definition": dict(
            contract["geometric_contact_metric"]
        ),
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
        "controller_parameters": dict(settings["controller"]),
        "learning_semantics": dict(settings["learning_semantics"]),
        "plant_semantics": dict(settings["plant"]),
        "initialization_solver": dict(
            config["radam_experiment"]["initialization_solver"]
        ),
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


def run_pid_experiment(
    config: Mapping[str, Any],
    output_root,
    *,
    experiment_id: str,
    seed: int = 0,
    render_every: int | None = None,
    initialization_case: str | None = None,
    keep_final_viewer_open: bool | None = None,
    progress_callback: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    """Run one fixed PID path-feedback execution with the shared desired and Q1."""
    config = deepcopy(dict(config))
    settings = config.get("pid_experiment")
    if not isinstance(settings, Mapping):
        raise ValueError("config requires pid_experiment mapping")
    if settings.get("method") != _SUPPORTED_METHOD:
        raise ValueError("pid_experiment.method must be pid")
    semantics = settings.get("learning_semantics")
    if not isinstance(semantics, Mapping):
        raise ValueError("pid_experiment requires learning_semantics mapping")
    if bool(semantics.get("trial_domain_learning")):
        raise ValueError("PID must not perform trial-domain learning")
    if not bool(semantics.get("online_measurement_per_knot")):
        raise ValueError("PID requires an online pre-feedback measurement per knot")
    if not bool(semantics.get("post_correction_measurement_per_knot")):
        raise ValueError("PID requires a post-feedback measurement per knot")
    execution_count = int(settings.get("execution_count", 0))
    if execution_count != _EXECUTION_COUNT:
        raise ValueError("PID execution_count must be exactly 1")
    render_every = int(
        settings["render_every_trials"] if render_every is None else render_every
    )
    if render_every not in {0, 1}:
        raise ValueError("single-execution PID render_every must be 0 or 1")
    if keep_final_viewer_open is None:
        keep_final_viewer_open = bool(settings["wait_for_final_viewer_close"])

    contract = _contract()
    if contract.get("paper_run_readiness") != "ready":
        raise ValueError("key_point.yaml paper_run_readiness must be ready")
    desired_uv, desired_xyz, desired_normals = _desired_surface(config)
    radam_settings = config["radam_experiment"]
    initialization = radam_settings["initialization"]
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
    geometry = EllipsoidOutputGeometry(
        config["surface"]["axes_m"],
        pose["position_m"],
        pose["quaternion_wxyz"],
    )
    manifold_settings = radam_settings["joint_manifold"]
    manifold = ImplicitJointManifold(
        kinematics,
        geometry,
        projection_damping=manifold_settings["projection_damping"],
        regularity_tolerance=manifold_settings["regularity_tolerance"],
        membership_tolerance=manifold_settings["membership_tolerance"],
        retraction_max_iterations=manifold_settings["retraction_max_iterations"],
        metric_regularization=manifold_settings["metric_regularization"],
    )
    controller = _pid_controller(kinematics, settings)
    backend_tolerance = float(settings["fk_backend_tolerance_m"])

    headless = SoArm101Simulator(config, render=False)
    retained_renderer = None
    try:
        initial_joint = build_initial_joint_trajectory(
            config, headless, initial_surface, manifold
        )
        joint_addresses = _mujoco_joint_addresses(headless)

        def evaluate_current_output(configuration: np.ndarray) -> np.ndarray:
            joints = np.asarray(configuration, dtype=float)
            if joints.shape != (5,) or not np.all(np.isfinite(joints)):
                raise ValueError(
                    "online PID joint command must have finite shape (5,)"
                )
            headless.data.qpos[joint_addresses] = joints
            headless.data.qvel[:] = 0.0
            mujoco.mj_forward(headless.model, headless.data)
            return headless.tcp.get_tcp_position(headless.data).copy()

        frozen_q1 = initial_joint.joint_positions_rad.copy()
        run_id = f"pid_{initial_surface.case_id}_seed{int(seed):02d}"
        recorder = PIDRunRecorder(
            output_root,
            experiment_id=experiment_id,
            run_id=run_id,
            seed=seed,
            initialization_case=initial_surface.selection,
            membership_tolerance=manifold.membership_tolerance,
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
            seed=seed,
            initial_surface=initial_surface,
            initial_joint=initial_joint,
            desired_uv=desired_uv,
            desired_xyz=desired_xyz,
            dh_csv=dh_csv,
        )
        recorder.write_manifest(manifest)
        recorder.write_initial_joint_trajectory(_initial_arrays(initial_joint))

        render_schedule = set(
            rendered_trial_indices(execution_count, render_every)
        )
        overlay_settings = settings["trajectory_overlay"]
        comparison_executions = sorted(render_schedule)
        desired_style = _overlay_style(overlay_settings, "desired", "Desired")
        initial_style = _overlay_style(
            overlay_settings, "initial_Q1", "Initial Q1"
        )
        output_style = _overlay_style(overlay_settings, "output", "PID Output")
        display_offset = float(overlay_settings["display_normal_offset_m"])
        desired_display = desired_xyz + display_offset * desired_normals
        initial_display = _display_points(
            evaluate_raw_mujoco_fk(headless, frozen_q1),
            geometry,
            display_offset,
        )
        render_delay = float(settings["render_point_delay_s"])
        saved_display_traces: dict[int, np.ndarray] = {}
        retained_overlay = None
        sample_parts = []
        completed_count = 0
        rendered_executions = []

        if render_every > 0:
            retained_renderer, retained_overlay = _open_initial_trajectory_viewer(
                config,
                frozen_q1,
                desired_display,
                initial_display,
                desired_style,
                initial_style,
                show_desired=bool(
                    overlay_settings["desired"].get("visible", True)
                ),
                algorithm_name=_VIEWER_ALGORITHM_NAME,
                shape=initial_surface.selection,
                trial_count=execution_count,
                progress_label="Execution",
            )

        if progress_callback is not None:
            progress_callback(0, "Running")

        for trial_index in range(1, execution_count + 1):
            trial_start = time.perf_counter()
            try:
                result = controller.execute(
                    frozen_q1, desired_xyz, evaluate_current_output
                )
                analytical_output = kinematics.positions(
                    result.commanded_joint_positions_rad
                )
                mujoco_output = evaluate_raw_mujoco_fk(
                    headless, result.commanded_joint_positions_rad
                )
                online_replay_difference = np.linalg.norm(
                    result.measured_post_feedback_output_xyz_m - mujoco_output,
                    axis=1,
                )
                if np.max(online_replay_difference) > backend_tolerance:
                    raise RuntimeError(
                        "online PID measurements are inconsistent with MuJoCo replay"
                    )
                backend_difference = np.linalg.norm(
                    analytical_output - mujoco_output, axis=1
                )
                if np.max(backend_difference) > backend_tolerance:
                    raise RuntimeError(
                        "standard-DH and MuJoCo FK disagree beyond the frozen tolerance"
                    )
                sample = _pid_sample_arrays(
                    trial_index=trial_index,
                    desired_uv=desired_uv,
                    desired_xyz=desired_xyz,
                    result=result,
                    analytical_output=analytical_output,
                    mujoco_output=mujoco_output,
                    geometry=geometry,
                    membership_tolerance=manifold.membership_tolerance,
                )
                metrics = _pid_trial_metrics(
                    trial_index=trial_index,
                    result=result,
                    sample=sample,
                    controller=controller,
                    kinematics=kinematics,
                    wall_time_s=time.perf_counter() - trial_start,
                )
                recorder.append_trial_metrics(metrics)
                sample_parts.append(sample)
                completed_count += 1
                if progress_callback is not None:
                    progress_callback(completed_count, "Running")

                if trial_index in comparison_executions:
                    saved_display_traces[trial_index] = _display_points(
                        mujoco_output,
                        geometry,
                        display_offset,
                    )
                if trial_index in render_schedule:
                    rendered_executions.append(trial_index)
                    if retained_renderer is None or not retained_renderer.viewer_running:
                        if retained_renderer is not None:
                            retained_renderer.close()
                        retained_renderer, retained_overlay = (
                            _open_initial_trajectory_viewer(
                                config,
                                frozen_q1,
                                desired_display,
                                initial_display,
                                desired_style,
                                initial_style,
                                show_desired=bool(
                                    overlay_settings["desired"].get("visible", True)
                                ),
                                algorithm_name=_VIEWER_ALGORITHM_NAME,
                                shape=initial_surface.selection,
                                trial_count=execution_count,
                                progress_label="Execution",
                            )
                        )
                        for saved_trial in comparison_executions:
                            if saved_trial >= trial_index:
                                break
                            if saved_trial in saved_display_traces:
                                retained_overlay.add_polyline(
                                    saved_display_traces[saved_trial],
                                    output_style,
                                )
                    if retained_overlay is not None and retained_renderer.viewer_running:
                        retained_overlay.set_run_status(
                            algorithm=_VIEWER_ALGORITHM_NAME,
                            shape=initial_surface.selection,
                            trial_index=trial_index,
                            trial_count=execution_count,
                            status="Rendering trajectory",
                            progress_label="Execution",
                        )
                        _render_joint_trajectory(
                            retained_renderer,
                            retained_overlay,
                            output_style,
                            result.commanded_joint_positions_rad,
                            saved_display_traces[trial_index],
                            point_delay_s=render_delay,
                        )
                        if retained_renderer.viewer_running:
                            retained_overlay.set_run_status(
                                algorithm=_VIEWER_ALGORITHM_NAME,
                                shape=initial_surface.selection,
                                trial_index=trial_index,
                                trial_count=execution_count,
                                status=(
                                    "Completed"
                                    if trial_index == execution_count
                                    else "Running in background"
                                ),
                                progress_label="Execution",
                            )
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

        if sample_parts:
            recorder.write_sample_arrays(
                _concatenate(sample_parts, PID_SAMPLE_ARRAY_KEYS), overwrite=True
            )
        rows = read_pid_trials(recorder.output_directory / "trial_metrics.csv")
        seed_summary = aggregate_pid_seed(
            rows, expected_execution_count=execution_count
        )
        seed_summary["desired_trajectory_sha256"] = manifest[
            "desired_trajectory_sha256"
        ]
        seed_summary["initial_joint_trajectory_sha256"] = manifest[
            "initial_joint_trajectory_sha256"
        ]
        recorder.write_seed_summary(seed_summary)
        manifest["completed_execution_count"] = completed_count
        manifest["rendered_executions"] = rendered_executions
        manifest["run_status"] = (
            "completed" if completed_count == execution_count else "failed"
        )
        manifest["failure_reason"] = (
            None
            if completed_count == execution_count
            else f"only {completed_count}/{execution_count} PID executions completed"
        )
        recorder.write_manifest(manifest, overwrite=True)
        summary = {
            "experiment_id": experiment_id,
            "run_id": run_id,
            "method": _SUPPORTED_METHOD,
            "mode": settings["mode"],
            "initialization_case": initial_surface.selection,
            "seed": int(seed),
            "execution_count": execution_count,
            "completed_execution_count": completed_count,
            "rendered_executions": rendered_executions,
            "trial_domain_learning_enabled": False,
            "formal_trial_ik_call_count": 0,
            "output_directory": str(recorder.output_directory),
            "run_status": manifest["run_status"],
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
                trial_count=execution_count,
                status=(
                    "Completed"
                    if completed_count == execution_count
                    else "Experiment failed"
                ),
                progress_label="Execution",
            )
        if (
            keep_final_viewer_open
            and retained_renderer is not None
            and retained_renderer.viewer_running
        ):
            if progress_callback is not None:
                progress_callback(completed_count, "Waiting for window")
            else:
                print("PID数据已保存；关闭MuJoCo窗口后命令才会退出。", flush=True)
            retained_renderer.wait_for_viewer_close()
        if progress_callback is not None:
            progress_callback(
                completed_count,
                "Completed" if completed_count == execution_count else "Failed",
            )
        return summary
    finally:
        headless.close()
        if retained_renderer is not None:
            retained_renderer.close()
