"""Headless-first SO-ARM101 MuJoCo simulator."""

import time
from collections.abc import Mapping
from typing import Any

import mujoco
import numpy as np

from ..drawing.contact_monitor import ContactMonitor, ContactSample
from ..kinematics.tcp import TcpKinematics
from .model_loader import ConfigInput, load_config, load_drawing_model
from .state import JointState, SimState


def _apply_viewer_camera(viewer, camera_config: Mapping[str, Any]) -> None:
    """Apply one validated free-camera pose to a passive MuJoCo viewer."""
    if not isinstance(camera_config, Mapping):
        raise ValueError("render.camera must be a mapping")
    azimuth = float(camera_config.get("azimuth"))
    elevation = float(camera_config.get("elevation"))
    distance = float(camera_config.get("distance"))
    lookat = np.asarray(camera_config.get("lookat"), dtype=float)
    if not np.all(np.isfinite([azimuth, elevation, distance])):
        raise ValueError("render.camera angles and distance must be finite")
    if distance <= 0.0:
        raise ValueError("render.camera.distance must be greater than zero")
    if lookat.shape != (3,) or not np.all(np.isfinite(lookat)):
        raise ValueError("render.camera.lookat must contain three finite values")

    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    viewer.cam.azimuth = azimuth
    viewer.cam.elevation = elevation
    viewer.cam.distance = distance
    viewer.cam.lookat[:] = lookat


class SoArm101Simulator:
    """Own one composed MuJoCo model and its mutable simulation data."""

    def __init__(
        self,
        config: ConfigInput,
        render: bool = False,
        realtime_render: bool = False,
    ):
        self.config: dict[str, Any] = load_config(config)
        self.model, self.data = load_drawing_model(self.config)
        self.tcp = TcpKinematics(self.model, site_name="pen_tip")
        self.contact_monitor = ContactMonitor(
            self.model,
            self.data,
            pen_geom_name="pen_tip_geom",
            surface_geom_name="test_subject",
        )
        self._joint_names = tuple(
            mujoco.mj_id2name(
                self.model,
                mujoco.mjtObj.mjOBJ_JOINT,
                joint_id,
            )
            or f"joint_{joint_id}"
            for joint_id in range(self.model.njnt)
        )
        self._render = bool(render)
        self._realtime_render = bool(realtime_render)
        if self._realtime_render and not self._render:
            raise ValueError("realtime_render requires render=True")
        self._viewer = None
        self._render_wall_start = None
        self._render_sim_start = None
        if self._render:
            from mujoco import viewer as mujoco_viewer

            render_config = self.config.get("render", {})
            if not isinstance(render_config, Mapping):
                raise ValueError("render must be a mapping")
            camera_config = render_config.get("camera")
            self._viewer = mujoco_viewer.launch_passive(self.model, self.data)
            if camera_config is not None:
                _apply_viewer_camera(self._viewer, camera_config)
        self.reset()

    def reset(self) -> SimState:
        """Reset simulation time and state to the MJCF defaults."""
        mujoco.mj_resetData(self.model, self.data)
        if self.model.nu:
            self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.contact_monitor.reset()
        self.contact_monitor.update(0.0)
        if self.viewer_running and self._realtime_render:
            self._render_wall_start = time.perf_counter()
            self._render_sim_start = float(self.data.time)
        if self.viewer_running:
            self._viewer.sync()
        return self.get_state()

    def step(self, ctrl=None) -> SimState:
        """Advance one physics timestep, optionally replacing actuator control."""
        if ctrl is not None:
            control = np.asarray(ctrl, dtype=float)
            if control.shape != (self.model.nu,):
                raise ValueError(f"ctrl must have shape ({self.model.nu},)")
            if not np.all(np.isfinite(control)):
                raise ValueError("ctrl must contain finite values")
            self.data.ctrl[:] = control
        mujoco.mj_step(self.model, self.data)
        self.contact_monitor.update(float(self.model.opt.timestep))
        if self.viewer_running:
            self._viewer.sync()
            if self._realtime_render:
                simulated = float(self.data.time) - float(self._render_sim_start)
                elapsed = time.perf_counter() - float(self._render_wall_start)
                remaining = simulated - elapsed
                if remaining > 0.0:
                    time.sleep(remaining)
        return self.get_state()

    @property
    def viewer_running(self) -> bool:
        """Return whether the optional passive viewer is still open."""
        return bool(self._viewer is not None and self._viewer.is_running())

    @property
    def viewer_handle(self):
        """Return the running passive-viewer handle for display-only overlays."""
        return self._viewer if self.viewer_running else None

    def wait_for_viewer_close(self, poll_period_s: float = 0.05) -> None:
        """Keep the final frame visible until the user closes the viewer."""
        poll_period_s = float(poll_period_s)
        if not np.isfinite(poll_period_s) or poll_period_s <= 0.0:
            raise ValueError("poll_period_s must be positive and finite")
        while self.viewer_running:
            time.sleep(poll_period_s)

    def get_state(self) -> SimState:
        """Return a detached full simulation snapshot."""
        return SimState(
            time=float(self.data.time),
            qpos=self.data.qpos.copy(),
            qvel=self.data.qvel.copy(),
            tcp_position=self.tcp.get_tcp_position(self.data),
            tcp_rotation=self.tcp.get_tcp_rotation(self.data),
        )

    def get_joint_state(self) -> JointState:
        """Return detached named joint positions and velocities."""
        return JointState(
            names=self._joint_names,
            position=self.data.qpos.copy(),
            velocity=self.data.qvel.copy(),
        )

    def get_tcp_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(position[3], rotation[3,3])`` in the world frame."""
        return (
            self.tcp.get_tcp_position(self.data),
            self.tcp.get_tcp_rotation(self.data),
        )

    def get_contacts(self) -> ContactSample:
        """Return the latest pen-tip/workpiece contact sample."""
        return self.contact_monitor.current

    def rollout(self, surface_uv, timestamps):
        """Execute the public surface-trajectory rollout API."""
        from ..drawing.rollout import rollout

        return rollout(self, surface_uv=surface_uv, timestamps=timestamps)

    def close(self) -> None:
        """Close an optional passive viewer."""
        if self._viewer is not None:
            if self._viewer.is_running():
                self._viewer.close()
            self._viewer = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False
