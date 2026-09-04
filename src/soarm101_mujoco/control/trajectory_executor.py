"""The single time-advancement loop for controlled trajectory execution."""

from dataclasses import dataclass

import numpy as np

from ..drawing.ink_trace import InkTraceRecorder
from .joint_controller import JointController


@dataclass(frozen=True)
class TrajectoryExecutionResult:
    """Recorded physical execution arrays at requested trajectory timestamps."""

    timestamps: np.ndarray
    sample_times: np.ndarray
    target_joints: np.ndarray
    executed_joints: np.ndarray
    executed_joint_velocities: np.ndarray
    actuator_commands: np.ndarray
    executed_tcp: np.ndarray
    executed_tcp_rotation: np.ndarray
    contact_active: np.ndarray
    contact_position: np.ndarray
    solver_penetration: np.ndarray
    contact_force: np.ndarray
    contact_duration: np.ndarray
    ink_trace_xyz: np.ndarray
    physics_step_index: np.ndarray
    physics_timestamps: np.ndarray
    physics_trial_index: np.ndarray
    physics_phases: np.ndarray
    physics_contact_active: np.ndarray
    physics_total_normal_contact_force: np.ndarray
    physics_solver_penetration: np.ndarray
    contact_trial_index: np.ndarray
    contact_step_index: np.ndarray
    contact_pairs: np.ndarray
    physics_contact_positions: np.ndarray
    physics_normal_contact_forces: np.ndarray
    physics_solver_contact_distances: np.ndarray
    physics_per_contact_penetrations: np.ndarray

    def physics_contact_arrays(self) -> dict[str, np.ndarray]:
        """Return the flattened high-frequency stream expected by the recorder."""
        return {
            "physics_step_index": self.physics_step_index,
            "physics_timestamp_s": self.physics_timestamps,
            "trial_index": self.physics_trial_index,
            "phase": self.physics_phases,
            "contact_active": self.physics_contact_active,
            "total_normal_contact_force_n": (
                self.physics_total_normal_contact_force
            ),
            "solver_penetration_m": self.physics_solver_penetration,
            "contact_trial_index": self.contact_trial_index,
            "contact_step_index": self.contact_step_index,
            "contact_pair": self.contact_pairs,
            "contact_position_xyz_m": self.physics_contact_positions,
            "normal_contact_force_n": self.physics_normal_contact_forces,
            "solver_contact_distance_m": self.physics_solver_contact_distances,
            "per_contact_solver_penetration_m": (
                self.physics_per_contact_penetrations
            ),
        }


@dataclass(frozen=True)
class TrajectorySampleEvent:
    """Read-only canonical sample exposed to viewer/diagnostic callbacks."""

    sample_index: int
    timestamp_s: float
    phase: str
    tcp_position_xyz_m: np.ndarray
    contact_active: bool


class TrajectoryExecutor:
    """Interpolate joint targets, step physics, and record rollout state."""

    def __init__(self, simulator, controller: JointController, control_period: float):
        if not np.isfinite(control_period) or control_period <= 0.0:
            raise ValueError("control_period must be finite and greater than zero")
        self.simulator = simulator
        self.controller = controller
        self.control_period = float(control_period)

    @staticmethod
    def _validate(joint_trajectory, timestamps) -> tuple[np.ndarray, np.ndarray]:
        joints = np.asarray(joint_trajectory, dtype=float)
        times = np.asarray(timestamps, dtype=float)
        if joints.ndim != 2:
            raise ValueError("joint_trajectory must have shape (T, J)")
        if times.ndim != 1 or len(times) != len(joints):
            raise ValueError("timestamps must have shape (T,) matching trajectory")
        if len(times) < 1:
            raise ValueError("trajectory must contain at least one sample")
        if not np.all(np.isfinite(joints)) or not np.all(np.isfinite(times)):
            raise ValueError("trajectory and timestamps must be finite")
        if np.any(np.diff(times) <= 0.0):
            raise ValueError("timestamps must be strictly increasing")
        return joints, times

    @staticmethod
    def _interpolate(joints: np.ndarray, times: np.ndarray, query: float) -> np.ndarray:
        if len(times) == 1 or query <= times[0]:
            return joints[0].copy()
        if query >= times[-1]:
            return joints[-1].copy()
        right = int(np.searchsorted(times, query, side="right"))
        left = right - 1
        fraction = (query - times[left]) / (times[right] - times[left])
        return (1.0 - fraction) * joints[left] + fraction * joints[right]

    def execute(
        self,
        joint_trajectory,
        timestamps,
        *,
        reset: bool = True,
        phases=None,
        trial_index: int = 1,
        sample_callback=None,
    ) -> TrajectoryExecutionResult:
        """Execute one joint trajectory; all physics stepping occurs here."""
        joints, times = self._validate(joint_trajectory, timestamps)
        if joints.shape[1] not in (
            self.simulator.model.nq,
            len(self.controller.actuator_ids),
        ):
            raise ValueError("joint_trajectory has an unsupported joint dimension")
        relative_times = times - times[0]
        trial_index = int(trial_index)
        if trial_index < 1:
            raise ValueError("trial_index must be at least one")
        if phases is None:
            phase_labels = np.full(len(times), "unspecified", dtype="U16")
        else:
            phase_labels = np.asarray(phases, dtype="U32")
            if phase_labels.shape != times.shape:
                raise ValueError("phases must have shape (T,) matching timestamps")
        if reset:
            self.simulator.reset()

        min_spacing = float(
            self.simulator.config.get("trajectory", {}).get(
                "ink_min_spacing_m",
                0.0,
            )
        )
        ink = InkTraceRecorder(min_spacing_m=min_spacing)
        start_time = float(self.simulator.data.time)
        next_control_time = 0.0

        sample_times = []
        executed_joints = []
        executed_velocities = []
        actuator_commands = []
        executed_tcp = []
        executed_rotation = []
        contact_active = []
        contact_position = []
        solver_penetration = []
        contact_force = []
        contact_duration = []
        physics_step_index = []
        physics_timestamps = []
        physics_trial_indices = []
        physics_phases = []
        physics_contact_active = []
        physics_total_force = []
        physics_max_penetration = []
        contact_trial_indices = []
        contact_step_indices = []
        contact_pairs = []
        physics_contact_positions = []
        physics_contact_forces = []
        physics_contact_distances = []
        physics_contact_penetrations = []

        self.controller.set_joint_target(joints[0])

        for sample_index, target_time in enumerate(relative_times):
            while (
                float(self.simulator.data.time) - start_time
                < target_time - 1e-12
            ):
                elapsed = float(self.simulator.data.time) - start_time
                if elapsed + 1e-12 >= next_control_time:
                    target = self._interpolate(joints, relative_times, elapsed)
                    self.controller.set_joint_target(target)
                    while next_control_time <= elapsed + 1e-12:
                        next_control_time += self.control_period
                state = self.simulator.step()
                contact = self.simulator.get_contacts()
                ink.update(contact, state.tcp_position)
                step_index = len(physics_step_index)
                physics_elapsed = state.time - start_time
                phase_index = int(
                    np.clip(
                        np.searchsorted(
                            relative_times,
                            physics_elapsed,
                            side="right",
                        )
                        - 1,
                        0,
                        len(relative_times) - 1,
                    )
                )
                physics_step_index.append(step_index)
                physics_timestamps.append(physics_elapsed + times[0])
                physics_trial_indices.append(trial_index)
                physics_phases.append(phase_labels[phase_index])
                physics_contact_active.append(contact.active)
                physics_total_force.append(float(np.sum(contact.contact_forces)))
                physics_max_penetration.append(
                    float(np.max(contact.solver_penetrations))
                    if contact.solver_penetrations.size
                    else 0.0
                )
                count = len(contact.contact_forces)
                if count:
                    contact_trial_indices.extend([trial_index] * count)
                    contact_step_indices.extend([step_index] * count)
                    contact_pairs.extend(contact.geom_pairs)
                    physics_contact_positions.extend(contact.positions)
                    physics_contact_forces.extend(contact.contact_forces)
                    physics_contact_distances.extend(contact.solver_distances)
                    physics_contact_penetrations.extend(
                        contact.solver_penetrations
                    )

            state = self.simulator.get_state()
            contact = self.simulator.get_contacts()
            sample_times.append(state.time - start_time + times[0])
            executed_joints.append(state.qpos)
            executed_velocities.append(state.qvel)
            actuator_commands.append(
                self.simulator.data.ctrl[
                    np.asarray(self.controller.actuator_ids, dtype=int)
                ].copy()
            )
            executed_tcp.append(state.tcp_position)
            executed_rotation.append(state.tcp_rotation)
            contact_active.append(contact.active)
            contact_position.append(
                np.mean(contact.positions, axis=0)
                if contact.positions.size
                else np.full(3, np.nan)
            )
            solver_penetration.append(
                float(np.max(contact.solver_penetrations))
                if contact.solver_penetrations.size
                else 0.0
            )
            contact_force.append(
                float(np.sum(contact.contact_forces))
                if contact.contact_forces.size
                else 0.0
            )
            contact_duration.append(contact.contact_duration)
            if sample_callback is not None:
                sample_callback(
                    TrajectorySampleEvent(
                        sample_index=int(sample_index),
                        timestamp_s=float(state.time - start_time + times[0]),
                        phase=str(phase_labels[sample_index]),
                        tcp_position_xyz_m=np.asarray(
                            state.tcp_position, dtype=float
                        ).copy(),
                        contact_active=bool(contact.active),
                    )
                )

        return TrajectoryExecutionResult(
            timestamps=times.copy(),
            sample_times=np.asarray(sample_times, dtype=float),
            target_joints=joints.copy(),
            executed_joints=np.asarray(executed_joints, dtype=float),
            executed_joint_velocities=np.asarray(executed_velocities, dtype=float),
            actuator_commands=np.asarray(actuator_commands, dtype=float),
            executed_tcp=np.asarray(executed_tcp, dtype=float),
            executed_tcp_rotation=np.asarray(executed_rotation, dtype=float),
            contact_active=np.asarray(contact_active, dtype=bool),
            contact_position=np.asarray(contact_position, dtype=float),
            solver_penetration=np.asarray(solver_penetration, dtype=float),
            contact_force=np.asarray(contact_force, dtype=float),
            contact_duration=np.asarray(contact_duration, dtype=float),
            ink_trace_xyz=ink.points,
            physics_step_index=np.asarray(physics_step_index, dtype=int),
            physics_timestamps=np.asarray(physics_timestamps, dtype=float),
            physics_trial_index=np.asarray(physics_trial_indices, dtype=int),
            physics_phases=np.asarray(physics_phases, dtype="U32"),
            physics_contact_active=np.asarray(
                physics_contact_active,
                dtype=bool,
            ),
            physics_total_normal_contact_force=np.asarray(
                physics_total_force,
                dtype=float,
            ),
            physics_solver_penetration=np.asarray(
                physics_max_penetration,
                dtype=float,
            ),
            contact_trial_index=np.asarray(contact_trial_indices, dtype=int),
            contact_step_index=np.asarray(contact_step_indices, dtype=int),
            contact_pairs=np.asarray(contact_pairs, dtype=int).reshape(-1, 2),
            physics_contact_positions=np.asarray(
                physics_contact_positions,
                dtype=float,
            ).reshape(-1, 3),
            physics_normal_contact_forces=np.asarray(
                physics_contact_forces,
                dtype=float,
            ),
            physics_solver_contact_distances=np.asarray(
                physics_contact_distances,
                dtype=float,
            ),
            physics_per_contact_penetrations=np.asarray(
                physics_contact_penetrations,
                dtype=float,
            ),
        )
