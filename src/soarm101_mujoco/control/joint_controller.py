"""Adapter from joint targets to the existing MJCF position actuators."""

from collections.abc import Sequence

import mujoco
import numpy as np


class JointController:
    """Cache actuator/joint mappings and write clipped position targets."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        joint_names: Sequence[str] | None = None,
    ):
        self.model = model
        self.data = data
        if joint_names is None:
            joint_names = tuple(
                mujoco.mj_id2name(
                    model,
                    mujoco.mjtObj.mjOBJ_ACTUATOR,
                    actuator_id,
                )
                for actuator_id in range(model.nu)
            )
        if not joint_names or any(name is None for name in joint_names):
            raise ValueError("all controlled actuators must have names")

        actuator_ids = []
        qpos_addresses = []
        for name in joint_names:
            actuator_id = mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                name,
            )
            joint_id = mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_JOINT,
                name,
            )
            if actuator_id < 0 or joint_id < 0:
                raise ValueError(f"controlled joint/actuator pair does not exist: {name}")
            if model.jnt_type[joint_id] not in (
                mujoco.mjtJoint.mjJNT_HINGE,
                mujoco.mjtJoint.mjJNT_SLIDE,
            ):
                raise ValueError(f"controlled joint must be one-DoF: {name}")
            actuator_ids.append(actuator_id)
            qpos_addresses.append(model.jnt_qposadr[joint_id])

        self.joint_names = tuple(str(name) for name in joint_names)
        self.actuator_ids = np.asarray(actuator_ids, dtype=int)
        self.qpos_addresses = np.asarray(qpos_addresses, dtype=int)

    def targets_from_qpos(self, q_target) -> np.ndarray:
        """Extract controlled targets from full ``[nq]`` or controlled arrays."""
        q_target = np.asarray(q_target, dtype=float)
        if q_target.shape == (self.model.nq,):
            targets = q_target[self.qpos_addresses]
        elif q_target.shape == (len(self.actuator_ids),):
            targets = q_target
        else:
            raise ValueError(
                "q_target must have shape "
                f"({self.model.nq},) or ({len(self.actuator_ids)},)"
            )
        if not np.all(np.isfinite(targets)):
            raise ValueError("q_target must contain finite values")
        return targets.copy()

    def set_joint_target(self, q_target) -> np.ndarray:
        """Apply targets using the robot model's existing position actuators."""
        targets = self.targets_from_qpos(q_target)
        for index, actuator_id in enumerate(self.actuator_ids):
            if self.model.actuator_ctrllimited[actuator_id]:
                low, high = self.model.actuator_ctrlrange[actuator_id]
                targets[index] = np.clip(targets[index], low, high)
        self.data.ctrl[self.actuator_ids] = targets
        return self.data.ctrl.copy()
