"""Standard-DH forward kinematics for the five-joint rigid-pen model."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class DHRow:
    """One validated standard-DH transform row."""

    joint_name: str
    joint_type: str
    a_m: float
    alpha_rad: float
    d_m: float
    theta_offset_rad: float
    joint_min_rad: float | None
    joint_max_rad: float | None


def _rotation_x(angle: float) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.asarray(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, cosine, -sine, 0.0],
            [0.0, sine, cosine, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def _rotation_y(angle: float) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.asarray(
        [
            [cosine, 0.0, sine, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-sine, 0.0, cosine, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def _rotation_z(angle: float) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.asarray(
        [
            [cosine, -sine, 0.0, 0.0],
            [sine, cosine, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def _standard_dh(theta: float, d_m: float, a_m: float, alpha: float) -> np.ndarray:
    """Return ``Rz(theta) Tz(d) Tx(a) Rx(alpha)``."""
    cosine_theta, sine_theta = np.cos(theta), np.sin(theta)
    cosine_alpha, sine_alpha = np.cos(alpha), np.sin(alpha)
    return np.asarray(
        [
            [
                cosine_theta,
                -sine_theta * cosine_alpha,
                sine_theta * sine_alpha,
                a_m * cosine_theta,
            ],
            [
                sine_theta,
                cosine_theta * cosine_alpha,
                -cosine_theta * sine_alpha,
                a_m * sine_theta,
            ],
            [0.0, sine_alpha, cosine_alpha, d_m],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )


def _finite_float(row: dict[str, str], key: str) -> float:
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"DH row requires finite {key}") from exc
    if not np.isfinite(value):
        raise ValueError(f"DH row requires finite {key}")
    return value


class StandardDHPenKinematics:
    """Evaluate the exact five-revolute-joint DH chain and fixed pen TCP."""

    def __init__(self, csv_path: str | Path):
        self.csv_path = Path(csv_path).expanduser().resolve()
        if not self.csv_path.is_file():
            raise FileNotFoundError(f"standard DH CSV does not exist: {self.csv_path}")
        with self.csv_path.open("r", encoding="utf-8", newline="") as stream:
            raw_rows = list(csv.DictReader(stream))
        if len(raw_rows) != 6:
            raise ValueError("pen DH CSV must contain five joints and one fixed tool row")

        rows: list[DHRow] = []
        for raw in raw_rows:
            joint_type = str(raw.get("joint_type", "")).strip()
            if joint_type not in {"revolute", "fixed"}:
                raise ValueError(f"unsupported DH joint_type: {joint_type!r}")
            minimum = raw.get("joint_min_rad", "").strip()
            maximum = raw.get("joint_max_rad", "").strip()
            rows.append(
                DHRow(
                    joint_name=str(raw.get("joint_name", "")).strip(),
                    joint_type=joint_type,
                    a_m=_finite_float(raw, "a_i_m"),
                    alpha_rad=_finite_float(raw, "alpha_i_rad"),
                    d_m=_finite_float(raw, "d_i_m"),
                    theta_offset_rad=_finite_float(raw, "theta_i_offset_rad"),
                    joint_min_rad=None if not minimum else float(minimum),
                    joint_max_rad=None if not maximum else float(maximum),
                )
            )
        if any(row.joint_type != "revolute" for row in rows[:5]):
            raise ValueError("the first five DH rows must be revolute joints")
        if rows[5].joint_type != "fixed":
            raise ValueError("the sixth DH row must be the fixed pen transform")

        expected_names = (
            "shoulder_pan",
            "shoulder_lift",
            "elbow_flex",
            "wrist_flex",
            "wrist_roll",
        )
        if tuple(row.joint_name for row in rows[:5]) != expected_names:
            raise ValueError("DH joint order does not match the SO-ARM101 five-joint model")
        if rows[5].joint_name != "fixed_pen_tool":
            raise ValueError("the fixed DH row must be named fixed_pen_tool")

        first = raw_rows[0]
        origin = np.asarray(
            [
                _finite_float(first, "base_frame_origin_world_x_m"),
                _finite_float(first, "base_frame_origin_world_y_m"),
                _finite_float(first, "base_frame_origin_world_z_m"),
            ]
        )
        roll = _finite_float(first, "base_frame_roll_rad")
        pitch = _finite_float(first, "base_frame_pitch_rad")
        yaw = _finite_float(first, "base_frame_yaw_rad")
        base = _rotation_z(yaw) @ _rotation_y(pitch) @ _rotation_x(roll)
        base[:3, 3] = origin

        self.rows = tuple(rows)
        self.joint_rows = self.rows[:5]
        self.fixed_tool_row = self.rows[5]
        self.joint_names = expected_names
        self.base_transform = base
        self.joint_limits = np.asarray(
            [
                [row.joint_min_rad, row.joint_max_rad]
                for row in self.joint_rows
            ],
            dtype=float,
        )
        if not np.all(np.isfinite(self.joint_limits)):
            raise ValueError("all five revolute DH rows require finite joint limits")
        if np.any(self.joint_limits[:, 0] >= self.joint_limits[:, 1]):
            raise ValueError("DH joint limits must satisfy minimum < maximum")

    @staticmethod
    def _trajectory(joint_positions) -> tuple[np.ndarray, bool]:
        joints = np.asarray(joint_positions, dtype=float)
        single = joints.ndim == 1
        if single:
            joints = joints[None, :]
        if joints.ndim != 2 or joints.shape[1] != 5:
            raise ValueError("joint positions must have shape (5,) or (T, 5)")
        if not np.all(np.isfinite(joints)):
            raise ValueError("joint positions must contain only finite values")
        return joints, single

    def forward_matrices(self, joint_positions) -> np.ndarray:
        """Return world-frame pen-tip transforms with shape ``(T,4,4)``."""
        joints, single = self._trajectory(joint_positions)
        output = np.empty((len(joints), 4, 4), dtype=float)
        for sample_index, configuration in enumerate(joints):
            transform = self.base_transform.copy()
            for angle, row in zip(configuration, self.joint_rows):
                transform = transform @ _standard_dh(
                    angle + row.theta_offset_rad,
                    row.d_m,
                    row.a_m,
                    row.alpha_rad,
                )
            fixed = self.fixed_tool_row
            transform = transform @ _standard_dh(
                fixed.theta_offset_rad,
                fixed.d_m,
                fixed.a_m,
                fixed.alpha_rad,
            )
            output[sample_index] = transform
        return output[0] if single else output

    def positions(self, joint_positions) -> np.ndarray:
        """Return raw world-frame pen-tip positions from the DH chain."""
        matrices = self.forward_matrices(joint_positions)
        return matrices[:3, 3].copy() if matrices.ndim == 2 else matrices[:, :3, 3]

    def position_jacobians(self, joint_positions) -> np.ndarray:
        """Return analytical world-frame position Jacobians ``(T,3,5)``."""
        joints, single = self._trajectory(joint_positions)
        output = np.empty((len(joints), 3, 5), dtype=float)
        for sample_index, configuration in enumerate(joints):
            transform = self.base_transform.copy()
            origins = []
            axes = []
            for angle, row in zip(configuration, self.joint_rows):
                origins.append(transform[:3, 3].copy())
                axes.append(transform[:3, 2].copy())
                transform = transform @ _standard_dh(
                    angle + row.theta_offset_rad,
                    row.d_m,
                    row.a_m,
                    row.alpha_rad,
                )
            fixed = self.fixed_tool_row
            transform = transform @ _standard_dh(
                fixed.theta_offset_rad,
                fixed.d_m,
                fixed.a_m,
                fixed.alpha_rad,
            )
            tip = transform[:3, 3]
            output[sample_index] = np.column_stack(
                [np.cross(axis, tip - origin) for axis, origin in zip(axes, origins)]
            )
        return output[0] if single else output

    def joint_limit_margin(self, joint_positions) -> np.ndarray:
        """Return the minimum signed limit margin for each configuration."""
        joints, single = self._trajectory(joint_positions)
        lower = joints - self.joint_limits[:, 0]
        upper = self.joint_limits[:, 1] - joints
        margin = np.min(np.minimum(lower, upper), axis=1)
        return margin[0] if single else margin

    def within_joint_limits(self, joint_positions, *, tolerance: float = 0.0) -> np.ndarray:
        """Return one boolean per configuration for the frozen DH limits."""
        tolerance = float(tolerance)
        if not np.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError("joint-limit tolerance must be finite and non-negative")
        joints, single = self._trajectory(joint_positions)
        valid = np.all(
            (joints >= self.joint_limits[:, 0] - tolerance)
            & (joints <= self.joint_limits[:, 1] + tolerance),
            axis=1,
        )
        return valid[0] if single else valid
