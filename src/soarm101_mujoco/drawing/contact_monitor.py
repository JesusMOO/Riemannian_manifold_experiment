"""Pen-tip versus experiment-workpiece contact sampling."""

from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class ContactSample:
    """One physics-state contact observation.

    Geom pairs have shape ``[N,2]`` and positions have shape ``[N,3]``.
    Solver distances, solver penetrations, and normal contact forces each have
    shape ``[N]``. ``contact_duration`` is the accumulated duration of active
    pen/workpiece contact since reset.
    """

    time: float
    active: bool
    geom_pairs: np.ndarray
    positions: np.ndarray
    solver_distances: np.ndarray
    solver_penetrations: np.ndarray
    contact_forces: np.ndarray
    contact_duration: float


class ContactMonitor:
    """Cache contact geom IDs and sample only the canonical drawing pair."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        pen_geom_name: str = "pen_tip_geom",
        surface_geom_name: str = "test_subject",
    ):
        self.model = model
        self.data = data
        self.pen_geom_id = self._geom_id(pen_geom_name)
        self.surface_geom_id = self._geom_id(surface_geom_name)
        self._contact_duration = 0.0
        self._current = self._empty_sample()

    def _geom_id(self, name: str) -> int:
        geom_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_GEOM,
            name,
        )
        if geom_id < 0:
            raise ValueError(f"MuJoCo geom does not exist: {name}")
        return int(geom_id)

    def _empty_sample(self) -> ContactSample:
        return ContactSample(
            time=float(self.data.time),
            active=False,
            geom_pairs=np.empty((0, 2), dtype=int),
            positions=np.empty((0, 3), dtype=float),
            solver_distances=np.empty((0,), dtype=float),
            solver_penetrations=np.empty((0,), dtype=float),
            contact_forces=np.empty((0,), dtype=float),
            contact_duration=float(self._contact_duration),
        )

    @property
    def current(self) -> ContactSample:
        """Return the latest immutable contact sample."""
        return self._current

    def reset(self) -> None:
        """Clear accumulated duration and the latest sample."""
        self._contact_duration = 0.0
        self._current = self._empty_sample()

    def update(self, elapsed_time: float) -> ContactSample:
        """Sample contacts and add ``elapsed_time`` when the pair is active."""
        positions = []
        geom_pairs = []
        distances = []
        penetrations = []
        forces = []
        force_buffer = np.zeros(6, dtype=float)

        for contact_index in range(self.data.ncon):
            contact = self.data.contact[contact_index]
            pair = {int(contact.geom1), int(contact.geom2)}
            if pair != {self.pen_geom_id, self.surface_geom_id}:
                continue
            geom_pairs.append((int(contact.geom1), int(contact.geom2)))
            positions.append(np.asarray(contact.pos, dtype=float).copy())
            distance = float(contact.dist)
            distances.append(distance)
            penetrations.append(max(0.0, -distance))
            force_buffer[:] = 0.0
            mujoco.mj_contactForce(
                self.model,
                self.data,
                contact_index,
                force_buffer,
            )
            forces.append(max(0.0, float(force_buffer[0])))

        active = bool(positions)
        if active:
            self._contact_duration += max(0.0, float(elapsed_time))
        self._current = ContactSample(
            time=float(self.data.time),
            active=active,
            geom_pairs=(
                np.asarray(geom_pairs, dtype=int).reshape(-1, 2)
                if geom_pairs
                else np.empty((0, 2), dtype=int)
            ),
            positions=(
                np.asarray(positions, dtype=float).reshape(-1, 3)
                if positions
                else np.empty((0, 3), dtype=float)
            ),
            solver_distances=np.asarray(distances, dtype=float),
            solver_penetrations=np.asarray(penetrations, dtype=float),
            contact_forces=np.asarray(forces, dtype=float),
            contact_duration=float(self._contact_duration),
        )
        return self._current
