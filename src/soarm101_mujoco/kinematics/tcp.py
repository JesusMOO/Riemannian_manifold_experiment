"""Canonical cached access to the rigid pen's ``pen_tip`` site."""

import mujoco
import numpy as np


class TcpKinematics:
    """Cache the canonical TCP site ID and expose world-frame quantities."""

    def __init__(self, model: mujoco.MjModel, site_name: str = "pen_tip"):
        site_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_SITE,
            site_name,
        )
        if site_id < 0:
            raise ValueError(f"MuJoCo site does not exist: {site_name}")
        self.site_name = site_name
        self.site_id = int(site_id)

    def get_tcp_position(self, data: mujoco.MjData) -> np.ndarray:
        """Return TCP position ``[3]`` in the world frame."""
        return data.site_xpos[self.site_id].copy()

    def get_tcp_rotation(self, data: mujoco.MjData) -> np.ndarray:
        """Return TCP rotation matrix ``[3,3]`` in the world frame."""
        return data.site_xmat[self.site_id].reshape(3, 3).copy()

    def get_pen_axis(self, data: mujoco.MjData) -> np.ndarray:
        """Return the local +Z axis, pointing from tip toward the holder."""
        return self.get_tcp_rotation(data)[:, 2]


def get_tcp_position(tcp: TcpKinematics, data: mujoco.MjData) -> np.ndarray:
    """Compatibility function using an already cached TCP accessor."""
    return tcp.get_tcp_position(data)


def get_tcp_rotation(tcp: TcpKinematics, data: mujoco.MjData) -> np.ndarray:
    """Compatibility function using an already cached TCP accessor."""
    return tcp.get_tcp_rotation(data)


def get_pen_axis(tcp: TcpKinematics, data: mujoco.MjData) -> np.ndarray:
    """Compatibility function using an already cached TCP accessor."""
    return tcp.get_pen_axis(data)
