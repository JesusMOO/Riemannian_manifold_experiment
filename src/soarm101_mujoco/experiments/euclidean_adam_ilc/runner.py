"""Execute Euclidean Adam-ILC on the shared MuJoCo FK experiment."""

from __future__ import annotations

from copy import deepcopy
import platform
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
from ...drawing.viewer_trace import TrajectoryLineStyle
from ...evaluation.euclidean_adam_ilc_recorder import (
    EUCLIDEAN_ADAM_ILC_OPTIMIZER_STATE_KEYS,
    EUCLIDEAN_ADAM_ILC_SAMPLE_ARRAY_KEYS,
    EuclideanAdamILCRunRecorder,
    aggregate_euclidean_adam_ilc_run,
    read_euclidean_adam_ilc_trials,
)
from ...kinematics.dh import StandardDHPenKinematics
from ...optimization.euclidean_adam_ilc import AmbientChordalEuclideanAdamILC
from ...optimization.joint_manifold import (
    EllipsoidOutputGeometry,
    ImplicitJointManifold,
)
from ..trajectory_overlay import rendered_trial_indices, trajectory_overlay_styles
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
    _surface_ink_trace,
    _initial_arrays,
    _open_initial_trajectory_viewer,
    _render_joint_trajectory,
    _sha256_arrays,
    _sha256_file,
    _sha256_mapping,
    _source_tree_sha256,
    _stats,
    evaluate_raw_mujoco_fk,
)


_SUPPORTED_METHOD = "euclidean_adam_ilc"
_VIEWER_ALGORITHM_NAME = "Euclidean Adam-ILC"


def _learner(
    kinematics: StandardDHPenKinematics, settings: Mapping[str, Any]
) -> AmbientChordalEuclideanAdamILC:
    rule = settings.get("learning_rule")
    if not isinstance(rule, Mapping):
        raise ValueError("euclidean_adam_ilc_experiment requires learning_rule")
    if rule.get("second_moment") != "coordinatewise_ambient_xyz":
        raise ValueError("Euclidean Adam second moment must be ambient coordinate-wise")
    if not bool(rule.get("bias_correction")):
        raise ValueError("Euclidean Adam-ILC requires frozen bias correction")
    return AmbientChordalEuclideanAdamILC(
        kinematics,
        learning_rate_m=rule["learning_rate_m"],
        beta1=rule["beta1"],
        beta2=rule["beta2"],
        epsilon_m=rule["epsilon_m"],
        maximum_ambient_update_m=rule["maximum_ambient_update_m"],
        jacobian_damping=rule["jacobian_damping"],
        maximum_joint_update_rad=rule["maximum_joint_update_rad"],
        endpoint_closure=rule["endpoint_closure"],
    )


def _initial_overlay_style(settings: Mapping[str, Any]) -> TrajectoryLineStyle:
    initial = settings.get("initial_Q1")
    if not isinstance(initial, Mapping):
        raise ValueError("trajectory_overlay requires initial_Q1 style")
    rgba = np.asarray(initial.get("rgba"), dtype=np.float32)
    width = float(initial.get("line_width_px"))
    if rgba.shape != (4,) or not np.all(np.isfinite(rgba)):
        raise ValueError("initial_Q1 rgba must contain four finite values")
    if not np.isfinite(width) or width <= 0.0:
        raise ValueError("initial_Q1 line width must be positive")
    return TrajectoryLineStyle(
        label=str(initial.get("label", "Initial Q1")),
        color_name=str(initial.get("color_name", "black")),
        rgba=rgba,
        width_px=width,
    )


def _sample_arrays(
    *,
    trial_index: int,
    desired_uv: np.ndarray,
    desired_xyz: np.ndarray,
    joints: np.ndarray,
    analytical_output: np.ndarray,
    mujoco_output: np.ndarray,
    geometry: EllipsoidOutputGeometry,
    kinematics: StandardDHPenKinematics,
    step,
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
        "input_joint_position_rad": joints.copy(),
        "analytical_fk_output_xyz_m": analytical_output.copy(),
        "mujoco_fk_output_xyz_m": mujoco_output.copy(),
        "fk_backend_difference_m": np.linalg.norm(
            analytical_output - mujoco_output, axis=1
        ),
        "position_jacobian": kinematics.position_jacobians(joints),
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
        "ambient_command_proxy_xyz_m": mujoco_output.copy(),
        "next_ambient_command_target_xyz_m": (
            mujoco_output + step.ambient_adam_step_xyz_m
        ),
        "chordal_learning_error_xyz_m": step.chordal_error_xyz_m.copy(),
        "euclidean_adam_gradient_xyz_m": step.euclidean_gradient_xyz_m.copy(),
        "previous_first_moment_xyz_m": (
            step.previous_first_moment_xyz_m.copy()
        ),
        "previous_second_moment_xyz_m2": (
            step.previous_second_moment_xyz_m2.copy()
        ),
        "first_moment_xyz_m": step.first_moment_xyz_m.copy(),
        "second_moment_xyz_m2": step.second_moment_xyz_m2.copy(),
        "bias_corrected_first_moment_xyz_m": (
            step.bias_corrected_first_moment_xyz_m.copy()
        ),
        "bias_corrected_second_moment_xyz_m2": (
            step.bias_corrected_second_moment_xyz_m2.copy()
        ),
        "unsaturated_ambient_adam_step_xyz_m": (
            step.unsaturated_ambient_adam_step_xyz_m.copy()
        ),
        "ambient_adam_step_xyz_m": step.ambient_adam_step_xyz_m.copy(),
        "ambient_adam_step_saturated": step.ambient_adam_step_saturated.copy(),
        "joint_update_rad": step.joint_update_rad.copy(),
        "joint_update_saturated": step.joint_update_saturated.copy(),
        "next_joint_position_rad": step.next_joint_positions_rad.copy(),
        "joint_limit_clipped": step.joint_limit_clipped.copy(),
    }
    if set(values) != set(EUCLIDEAN_ADAM_ILC_SAMPLE_ARRAY_KEYS):
        raise RuntimeError("Euclidean Adam-ILC sample adapter schema mismatch")
    return values


def _optimizer_arrays(trial_index: int, step, learner) -> dict[str, np.ndarray]:
    values = {
        "trial_index": np.asarray([trial_index], dtype=int),
        "optimizer_iteration": np.asarray([step.optimizer_iteration], dtype=int),
        "learning_rate_m": np.asarray([step.learning_rate_m], dtype=float),
        "beta1": np.asarray([learner.beta1], dtype=float),
        "beta2": np.asarray([learner.beta2], dtype=float),
        "epsilon_m": np.asarray([learner.epsilon_m], dtype=float),
        "previous_first_moment_xyz_m": step.previous_first_moment_xyz_m[None],
        "previous_second_moment_xyz_m2": step.previous_second_moment_xyz_m2[None],
        "first_moment_xyz_m": step.first_moment_xyz_m[None],
        "second_moment_xyz_m2": step.second_moment_xyz_m2[None],
        "bias_corrected_first_moment_xyz_m": (
            step.bias_corrected_first_moment_xyz_m[None]
        ),
        "bias_corrected_second_moment_xyz_m2": (
            step.bias_corrected_second_moment_xyz_m2[None]
        ),
        "unsaturated_ambient_adam_step_xyz_m": (
            step.unsaturated_ambient_adam_step_xyz_m[None]
        ),
        "ambient_adam_step_xyz_m": step.ambient_adam_step_xyz_m[None],
        "joint_update_rad": step.joint_update_rad[None],
        "next_joint_position_rad": step.next_joint_positions_rad[None],
    }
    if set(values) != set(EUCLIDEAN_ADAM_ILC_OPTIMIZER_STATE_KEYS):
        raise RuntimeError("Euclidean Adam-ILC optimizer adapter schema mismatch")
    return values


def _trial_metrics(
    *,
    trial_index: int,
    sample: Mapping[str, np.ndarray],
    step,
    learner: AmbientChordalEuclideanAdamILC,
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
    gradient_norm = np.linalg.norm(step.euclidean_gradient_xyz_m, axis=1)
    ambient_norm = np.linalg.norm(step.ambient_adam_step_xyz_m, axis=1)
    joint_norm = np.linalg.norm(step.joint_update_rad, axis=1)
    input_margin = kinematics.joint_limit_margin(sample["input_joint_position_rad"])
    next_margin = kinematics.joint_limit_margin(step.next_joint_positions_rad)
    output = np.asarray(sample["mujoco_fk_output_xyz_m"], dtype=float)
    finite_arrays = tuple(
        np.asarray(sample[key]) for key in EUCLIDEAN_ADAM_ILC_SAMPLE_ARRAY_KEYS
    )
    return {
        "trial_index": int(trial_index),
        "trial_status": "completed",
        "failure_reason": "",
        "sample_count": 200,
        "command_update_between_trials": True,
        "optimizer_iteration": int(step.optimizer_iteration),
        "tracking_rmse_m": tracking["rmse"],
        "tracking_mae_m": tracking["mae"],
        "tracking_max_m": tracking["max"],
        "surface_conformity_rmse_m": conformity["rmse"],
        "surface_conformity_max_m": conformity["max"],
        "implicit_constraint_residual_mean_abs": float(np.mean(residual)),
        "implicit_constraint_residual_max_abs": float(np.max(residual)),
        "manifold_membership_ratio": geometric_contact_ratio,
        "geometric_contact_ratio": geometric_contact_ratio,
        "paper_inward_surface_distance_mean_m": float(np.mean(inward_distance)),
        "paper_inward_surface_distance_max_m": float(np.max(inward_distance)),
        "minimum_input_joint_limit_margin_rad": float(np.min(input_margin)),
        "minimum_next_joint_limit_margin_rad": float(np.min(next_margin)),
        "joint_limit_clipping_ratio": float(np.mean(step.joint_limit_clipped)),
        "maximum_fk_backend_difference_m": float(
            np.max(sample["fk_backend_difference_m"])
        ),
        "mean_euclidean_gradient_m": float(np.mean(gradient_norm)),
        "maximum_euclidean_gradient_m": float(np.max(gradient_norm)),
        "mean_ambient_adam_step_m": float(np.mean(ambient_norm)),
        "maximum_ambient_adam_step_m": float(np.max(ambient_norm)),
        "ambient_adam_step_saturation_ratio": float(
            np.mean(step.ambient_adam_step_saturated)
        ),
        "mean_joint_update_rad": float(np.mean(joint_norm)),
        "maximum_joint_update_rad": float(np.max(joint_norm)),
        "joint_update_saturation_ratio": float(
            np.mean(step.joint_update_saturated)
        ),
        "executed_endpoint_gap_m": float(np.linalg.norm(output[-1] - output[0])),
        "learning_rate_m": learner.learning_rate_m,
        "beta1": learner.beta1,
        "beta2": learner.beta2,
        "epsilon_m": learner.epsilon_m,
        "jacobian_damping": learner.jacobian_damping,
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
    trial_count: int,
    initial_surface,
    initial_joint: InitialJointTrajectory,
    desired_uv: np.ndarray,
    desired_xyz: np.ndarray,
    dh_csv,
) -> dict[str, Any]:
    settings = config["euclidean_adam_ilc_experiment"]
    return {
        "experiment_id": experiment_id,
        "run_id": run_id,
        "method": _SUPPORTED_METHOD,
        "initialization_case": initial_surface.selection,
        "run_status": "running",
        "failure_reason": None,
        "paper_run_readiness": contract["paper_run_readiness"],
        "experiment_semantics": (
            "ambient_chordal_euclidean_adam_across_trial_learning_mapped_to_joint_fk_plant"
        ),
        "paper_semantics": "Euclidean Adam applied to ambient chordal error",
        "robot_adaptation": (
            "damped_position_jacobian_inverse_maps_R3_step_to_R5_joint_command"
        ),
        "formal_trial_ik_call_count": 0,
        "offline_initialization_ik_call_count": 200,
        "command_update_between_trials": True,
        "experiment_scope": "deterministic_kinematic_fk_only",
        "output_projection_enabled": False,
        "joint_manifold_retraction_enabled": False,
        "riemannian_geometry_used": False,
        "geometric_contact_definition": dict(
            contract["geometric_contact_metric"]
        ),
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
        "learning_rule": dict(settings["learning_rule"]),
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


def run_euclidean_adam_ilc_experiment(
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
    """Run Euclidean Adam-ILC from the shared frozen joint trajectory Q1."""
    config = deepcopy(dict(config))
    settings = config.get("euclidean_adam_ilc_experiment")
    if not isinstance(settings, Mapping):
        raise ValueError("config requires euclidean_adam_ilc_experiment mapping")
    if settings.get("method") != _SUPPORTED_METHOD:
        raise ValueError(
            "euclidean_adam_ilc_experiment.method must be euclidean_adam_ilc"
        )
    semantics = settings.get("learning_semantics")
    if not isinstance(semantics, Mapping) or not bool(
        semantics.get("command_update_between_trials")
    ):
        raise ValueError("Euclidean Adam-ILC must preserve updates between trials")
    if bool(semantics.get("uses_paper_f_or_grad_f")):
        raise ValueError("Euclidean Adam-ILC must not use Riemannian f or grad f")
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
        config["surface"]["axes_m"], pose["position_m"], pose["quaternion_wxyz"]
    )
    manifold_settings = radam_settings["joint_manifold"]
    # Used only to reproduce the shared frozen Q1 and evaluate membership.
    # It is never passed to the Euclidean Adam trial update.
    initialization_manifold = ImplicitJointManifold(
        kinematics,
        geometry,
        projection_damping=manifold_settings["projection_damping"],
        regularity_tolerance=manifold_settings["regularity_tolerance"],
        membership_tolerance=manifold_settings["membership_tolerance"],
        retraction_max_iterations=manifold_settings["retraction_max_iterations"],
        metric_regularization=manifold_settings["metric_regularization"],
    )
    learner = _learner(kinematics, settings)
    backend_tolerance = float(settings["fk_backend_tolerance_m"])

    headless = SoArm101Simulator(config, render=False)
    retained_renderer = None
    try:
        initial_joint = build_initial_joint_trajectory(
            config, headless, initial_surface, initialization_manifold
        )
        joints = initial_joint.joint_positions_rad.copy()
        run_id = (
            f"euclidean_adam_ilc_{initial_surface.case_id}"
        )
        recorder = EuclideanAdamILCRunRecorder(
            output_root,
            experiment_id=experiment_id,
            run_id=run_id,
            initialization_case=initial_surface.selection,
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
        initial_style = _initial_overlay_style(overlay_settings)
        display_offset = float(overlay_settings["display_normal_offset_m"])
        desired_display = desired_xyz + display_offset * desired_normals
        initial_display = _display_points(
            evaluate_raw_mujoco_fk(headless, joints),
            geometry,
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
                show_desired=bool(
                    overlay_settings["desired"].get("visible", True)
                ),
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
                        "standard-DH and MuJoCo FK disagree beyond frozen tolerance"
                    )
                step = learner.step(joints, mujoco_output, desired_xyz)
                sample = _sample_arrays(
                    trial_index=trial_index,
                    desired_uv=desired_uv,
                    desired_xyz=desired_xyz,
                    joints=joints,
                    analytical_output=analytical_output,
                    mujoco_output=mujoco_output,
                    geometry=geometry,
                    kinematics=kinematics,
                    step=step,
                    membership_tolerance=initialization_manifold.membership_tolerance,
                )
                optimizer = _optimizer_arrays(trial_index, step, learner)
                metrics = _trial_metrics(
                    trial_index=trial_index,
                    sample=sample,
                    step=step,
                    learner=learner,
                    kinematics=kinematics,
                    wall_time_s=time.perf_counter() - trial_start,
                )
                recorder.append_trial_metrics(metrics)
                sample_parts.append(sample)
                optimizer_parts.append(optimizer)
                completed_count += 1
                if progress_callback is not None:
                    progress_callback(completed_count, "Running")

                if trial_index in comparison_trials:
                    ink_points, ink_contact = _surface_ink_trace(
                        mujoco_output, geometry, overlay_settings
                    )
                    saved_display_traces[trial_index] = ink_points
                    saved_contact_masks[trial_index] = ink_contact
                if trial_index in render_schedule:
                    rendered_trials.append(trial_index)
                    if retained_renderer is None or not retained_renderer.viewer_running:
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
                    if retained_overlay is not None and retained_renderer.viewer_running:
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
                joints = step.next_joint_positions_rad.copy()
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
                    _concatenate(
                        sample_parts, EUCLIDEAN_ADAM_ILC_SAMPLE_ARRAY_KEYS
                    ),
                    overwrite=True,
                )
                recorder.write_optimizer_state_arrays(
                    _concatenate(
                        optimizer_parts, EUCLIDEAN_ADAM_ILC_OPTIMIZER_STATE_KEYS
                    ),
                    overwrite=True,
                )

        if sample_parts:
            recorder.write_sample_arrays(
                _concatenate(sample_parts, EUCLIDEAN_ADAM_ILC_SAMPLE_ARRAY_KEYS),
                overwrite=True,
            )
            recorder.write_optimizer_state_arrays(
                _concatenate(
                    optimizer_parts, EUCLIDEAN_ADAM_ILC_OPTIMIZER_STATE_KEYS
                ),
                overwrite=True,
            )
        rows = read_euclidean_adam_ilc_trials(
            recorder.output_directory / "trial_metrics.csv"
        )
        run_summary = aggregate_euclidean_adam_ilc_run(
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
            "command_update_between_trials": True,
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
                    "Euclidean Adam-ILC data saved; close the MuJoCo window to exit the command.",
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
