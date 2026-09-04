"""Shared trajectory-overlay scheduling and style helpers."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from ..drawing.viewer_trace import TrajectoryLineStyle


def rendered_trial_indices(trial_count: int, interval: int) -> list[int]:
    """Return the deterministic 1-based periodic visualization schedule."""
    trial_count = int(trial_count)
    interval = int(interval)
    if trial_count < 1 or interval < 0:
        raise ValueError("trial_count must be positive and interval non-negative")
    if interval == 0:
        return []
    return list(range(interval, trial_count + 1, interval))


def trajectory_overlay_styles(
    settings: Mapping[str, Any], comparison_trials: list[int]
) -> tuple[TrajectoryLineStyle, dict[int, TrajectoryLineStyle]]:
    """Build the configured desired style and uniform-width trial styles."""
    desired = settings["desired"]
    palette = settings["trial_palette"]
    if not isinstance(palette, list) or not palette:
        raise ValueError("trajectory_overlay.trial_palette must be non-empty")
    maximum = float(settings["maximum_trial_line_width_px"])
    minimum = float(settings["minimum_trial_line_width_px"])
    if maximum < minimum or minimum <= 0.0:
        raise ValueError("trajectory overlay line-width range is invalid")
    widths = np.linspace(maximum, minimum, len(comparison_trials))
    desired_style = TrajectoryLineStyle(
        label="Desired",
        color_name=desired["color_name"],
        rgba=np.asarray(desired["rgba"], dtype=np.float32),
        width_px=float(desired["line_width_px"]),
    )
    trial_styles = {}
    for index, (trial_index, width) in enumerate(
        zip(comparison_trials, widths)
    ):
        color = palette[index % len(palette)]
        trial_styles[trial_index] = TrajectoryLineStyle(
            label=f"Trial {trial_index}",
            color_name=color["color_name"],
            rgba=np.asarray(color["rgba"], dtype=np.float32),
            width_px=float(width),
        )
    return desired_style, trial_styles
