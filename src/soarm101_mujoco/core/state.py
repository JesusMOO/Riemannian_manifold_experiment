"""Immutable snapshots returned by the simulator."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class JointState:
    """Joint state with ``position[nq]`` and ``velocity[nv]`` arrays."""

    names: tuple[str, ...]
    position: np.ndarray
    velocity: np.ndarray


@dataclass(frozen=True)
class SimState:
    """Simulation snapshot.

    ``qpos`` has shape ``[nq]``, ``qvel`` has shape ``[nv]``,
    ``tcp_position`` has shape ``[3]``, and ``tcp_rotation`` is the world-frame
    rotation matrix with shape ``[3, 3]``.
    """

    time: float
    qpos: np.ndarray
    qvel: np.ndarray
    tcp_position: np.ndarray
    tcp_rotation: np.ndarray
