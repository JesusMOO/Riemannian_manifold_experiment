"""Persistent, viewer-only trajectory lines for MuJoCo comparison."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class TrajectoryLineStyle:
    """Display style for one polyline; it has no physical model semantics."""

    label: str
    color_name: str
    rgba: np.ndarray
    width_px: float


class IncrementalTrajectoryLine:
    """Grow one registered viewer-only line as samples become available."""

    def __init__(self, overlay, style: TrajectoryLineStyle):
        self._overlay = overlay
        self._style = style
        self._previous_point: np.ndarray | None = None
        self.segment_count = 0

    def break_line(self) -> None:
        """Prevent the next point from connecting across a contact loss."""
        self._previous_point = None

    def append_point(self, point_xyz_m, *, connected: bool = True) -> None:
        """Append one sample and display a segment when continuity permits."""
        point = np.asarray(point_xyz_m, dtype=float)
        if point.shape != (3,) or not np.all(np.isfinite(point)):
            raise ValueError("incremental trajectory point must contain 3 finite values")
        if not connected:
            self.break_line()
            return
        if self._previous_point is not None:
            self._overlay._append_segments(
                np.vstack((self._previous_point, point)),
                self._style,
                np.asarray([True], dtype=bool),
            )
            self.segment_count += 1
        self._previous_point = point.copy()


class ViewerTrajectoryOverlay:
    """Append persistent polylines to a passive viewer's user scene."""

    def __init__(self, viewer_handle):
        if viewer_handle is None or viewer_handle.user_scn is None:
            raise ValueError("a running passive viewer with user_scn is required")
        self.viewer = viewer_handle
        self._styles: list[TrajectoryLineStyle] = []
        self._run_status: tuple[str, str, int, int, str, str] | None = None

    @staticmethod
    def _validate_style(style: TrajectoryLineStyle) -> TrajectoryLineStyle:
        rgba = np.asarray(style.rgba, dtype=np.float32)
        width = float(style.width_px)
        if rgba.shape != (4,) or not np.all(np.isfinite(rgba)):
            raise ValueError("trajectory rgba must contain four finite values")
        if np.any(rgba < 0.0) or np.any(rgba > 1.0):
            raise ValueError("trajectory rgba values must lie in [0, 1]")
        if not np.isfinite(width) or width <= 0.0:
            raise ValueError("trajectory line width must be positive")
        return TrajectoryLineStyle(
            label=str(style.label),
            color_name=str(style.color_name),
            rgba=rgba,
            width_px=width,
        )

    def clear(self) -> None:
        """Remove viewer-only geometry, legend, and experiment status text."""
        with self.viewer.lock():
            self.viewer.user_scn.ngeom = 0
        self._styles.clear()
        self._run_status = None
        self.viewer.clear_texts()
        self.viewer.sync()

    def set_run_status(
        self,
        *,
        algorithm: str,
        shape: str,
        trial_index: int,
        trial_count: int,
        status: str,
        progress_label: str = "Trial",
    ) -> None:
        """Show the experiment identity and current progress in the viewer."""
        trial_index = int(trial_index)
        trial_count = int(trial_count)
        if trial_count < 1 or not 0 <= trial_index <= trial_count:
            raise ValueError("trial progress must satisfy 0 <= index <= count")
        values = tuple(
            str(value).strip()
            for value in (algorithm, shape, status, progress_label)
        )
        if not all(values):
            raise ValueError(
                "algorithm, shape, status, and progress_label must be non-empty"
            )
        self._run_status = (
            values[0],
            values[1],
            trial_index,
            trial_count,
            values[2],
            values[3],
        )
        self._update_texts()
        self.viewer.sync()

    def _register_style(
        self, style: TrajectoryLineStyle, *, sync: bool = True
    ) -> TrajectoryLineStyle:
        style = self._validate_style(style)
        self._styles.append(style)
        self._update_texts()
        if sync:
            self.viewer.sync()
        return style

    def _append_segments(
        self,
        points: np.ndarray,
        style: TrajectoryLineStyle,
        segment_mask: np.ndarray,
    ) -> None:
        scene = self.viewer.user_scn
        required = int(np.sum(segment_mask))
        with self.viewer.lock():
            if scene.ngeom + required > scene.maxgeom:
                raise RuntimeError(
                    f"viewer user scene lacks {required} trajectory geoms"
                )
            for index, (start, end) in enumerate(zip(points[:-1], points[1:])):
                if not segment_mask[index]:
                    continue
                geom = scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(
                    geom,
                    mujoco.mjtGeom.mjGEOM_LINE,
                    np.zeros(3, dtype=float),
                    np.zeros(3, dtype=float),
                    np.eye(3, dtype=float).ravel(),
                    style.rgba,
                )
                mujoco.mjv_connector(
                    geom,
                    mujoco.mjtGeom.mjGEOM_LINE,
                    style.width_px,
                    start,
                    end,
                )
                geom.category = int(mujoco.mjtCatBit.mjCAT_DECOR)
                scene.ngeom += 1
        self.viewer.sync()

    def begin_polyline(
        self, style: TrajectoryLineStyle
    ) -> IncrementalTrajectoryLine:
        """Register a line that will grow from live trajectory samples."""
        return IncrementalTrajectoryLine(self, self._register_style(style))

    def add_polyline(
        self,
        points_xyz_m,
        style: TrajectoryLineStyle,
        *,
        segment_mask=None,
    ) -> None:
        """Append one non-physical line strip and update the ASCII legend."""
        points = np.asarray(points_xyz_m, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
            raise ValueError("trajectory points must have shape (N, 3), N >= 2")
        if not np.all(np.isfinite(points)):
            raise ValueError("trajectory points must be finite")
        if segment_mask is None:
            mask = np.ones(len(points) - 1, dtype=bool)
        else:
            mask = np.asarray(segment_mask, dtype=bool)
            if mask.shape != (len(points) - 1,):
                raise ValueError(
                    "trajectory segment_mask must have shape (N - 1,)"
                )
        style = self._register_style(style, sync=False)
        self._append_segments(points, style, mask)

    def _update_texts(self) -> None:
        texts = []
        if self._run_status is not None:
            (
                algorithm,
                shape,
                trial_index,
                trial_count,
                status,
                progress_label,
            ) = self._run_status
            texts.append(
                (
                    mujoco.mjtFontScale.mjFONTSCALE_150,
                    mujoco.mjtGridPos.mjGRID_TOPLEFT,
                    f"{algorithm}\nShape\n{progress_label}\nStatus",
                    f"\n{shape}\n{trial_index} / {trial_count}\n{status}",
                )
            )

        legend_left = "Trajectory comparison"
        legend_right = "viewer-only"
        for style in self._styles:
            legend_left += f"\n{style.label}"
            legend_right += f"\n{style.color_name}"
        if self._styles:
            texts.append(
                (
                    mujoco.mjtFontScale.mjFONTSCALE_150,
                    mujoco.mjtGridPos.mjGRID_TOPRIGHT,
                    legend_left,
                    legend_right,
                )
            )
        self.viewer.set_texts(
            texts
            if len(texts) != 1
            else texts[0]
        )
