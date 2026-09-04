"""Deterministic initial chart trajectories for the RAdam experiment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np


SUPPORTED_INITIALIZATIONS = ("heart", "circle", "triangle")


@dataclass(frozen=True)
class InitialTrajectory:
    """One frozen physical initial trajectory and its provenance."""

    selection: str
    case_id: str
    chart_uv: np.ndarray
    generation_rule: str
    generation_parameters: dict[str, Any]
    desired_center_uv: np.ndarray
    characteristic_radius: float


def _finite_center(value: Any) -> np.ndarray:
    center = np.asarray(value, dtype=float)
    if center.shape != (2,) or not np.all(np.isfinite(center)):
        raise ValueError("initialization center_uv must contain two finite values")
    return center


def _positive(value: Any, name: str) -> float:
    number = float(value)
    if not np.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be finite and greater than zero")
    return number


def _case_settings(
    initialization: Mapping[str, Any], selection: str
) -> Mapping[str, Any]:
    cases = initialization.get("cases")
    if not isinstance(cases, Mapping):
        raise ValueError("radam initialization.cases must be a mapping")
    settings = cases.get(selection)
    if not isinstance(settings, Mapping):
        raise ValueError(f"missing RAdam initialization case: {selection}")
    return settings


def build_initial_trajectory(
    desired_chart_uv,
    initialization: Mapping[str, Any],
    *,
    selection: str | None = None,
    center_uv=(0.0, 0.0),
    cap_radius: float = 0.66,
) -> InitialTrajectory:
    """Build heart, circle, or rounded-triangle ``x1`` for one fixed desired.

    All cases preserve the desired knot count and endpoint closure.  The circle
    radius and rounded-triangle circumradius are expressed relative to the
    maximum sampled desired radius about ``center_uv``.
    """
    desired = np.asarray(desired_chart_uv, dtype=float)
    if desired.ndim != 2 or desired.shape[1] != 2 or len(desired) < 4:
        raise ValueError("desired_chart_uv must have finite shape (T, 2), T >= 4")
    if not np.all(np.isfinite(desired)):
        raise ValueError("desired_chart_uv must contain only finite values")
    if not np.array_equal(desired[0], desired[-1]):
        raise ValueError("desired_chart_uv must be exactly endpoint-closed")
    if not isinstance(initialization, Mapping):
        raise ValueError("radam initialization must be a mapping")

    configured_selection = initialization.get(
        "selected_case", initialization.get("default_case", "heart")
    )
    selected = str(
        selection if selection is not None else configured_selection
    ).strip().lower()
    if selected not in SUPPORTED_INITIALIZATIONS:
        choices = ", ".join(SUPPORTED_INITIALIZATIONS)
        raise ValueError(
            f"unsupported RAdam initialization {selected!r}; choose one of: {choices}"
        )

    center = _finite_center(center_uv)
    centered_desired = desired - center
    characteristic_radius = float(
        np.max(np.linalg.norm(centered_desired, axis=1))
    )
    if not np.isfinite(characteristic_radius) or characteristic_radius <= 0.0:
        raise ValueError(
            "desired trajectory must have a positive characteristic radius"
        )
    cap = _positive(cap_radius, "initialization cap_radius")
    case = _case_settings(initialization, selected)

    if selected == "heart":
        scale = _positive(case.get("scale"), "heart initialization scale")
        chart_uv = center + scale * centered_desired
        rule = "scaled_target_chart_about_desired_center"
        parameters = {
            "scale": scale,
            "center_uv": center.tolist(),
        }
    else:
        parameter = np.linspace(0.0, 2.0 * np.pi, len(desired), endpoint=True)
        radius_scale = _positive(
            case.get("radius_scale"), f"{selected} initialization radius_scale"
        )
        radius = radius_scale * characteristic_radius
        if selected == "circle":
            chart_uv = center + radius * np.column_stack(
                (np.sin(parameter), np.cos(parameter))
            )
            rule = "centered_circle_in_surface_chart"
            parameters = {
                "radius_scale": radius_scale,
                "radius_chart": radius,
                "center_uv": center.tolist(),
                "phase_at_t0": "positive_v_axis",
                "traversal": "positive_u_from_t0",
            }
        else:
            harmonic_ratio = _positive(
                case.get("second_harmonic_ratio"),
                "triangle initialization second_harmonic_ratio",
            )
            if harmonic_ratio >= 0.5:
                raise ValueError(
                    "triangle second_harmonic_ratio must be less than 0.5 "
                    "to keep the rounded curve regular"
                )
            normalization = 1.0 + harmonic_ratio
            chart_uv = center + (radius / normalization) * np.column_stack(
                (
                    np.sin(parameter) - harmonic_ratio * np.sin(2.0 * parameter),
                    np.cos(parameter) + harmonic_ratio * np.cos(2.0 * parameter),
                )
            )
            rule = "centered_threefold_harmonic_rounded_equilateral_triangle"
            parameters = {
                "circumradius_scale": radius_scale,
                "circumradius_chart": radius,
                "second_harmonic_ratio": harmonic_ratio,
                "center_uv": center.tolist(),
                "phase_at_t0": "positive_v_vertex",
                "traversal": "positive_u_from_t0",
                "smoothness": "C_infinity_regular_periodic_curve",
            }

    chart_uv = np.asarray(chart_uv, dtype=float)
    chart_uv[-1] = chart_uv[0]
    if not np.all(np.isfinite(chart_uv)):
        raise ValueError("generated initial trajectory contains non-finite values")
    maximum_chart_norm = float(np.max(np.linalg.norm(chart_uv, axis=1)))
    if maximum_chart_norm > cap + 1e-12:
        raise ValueError(
            "generated initial trajectory exceeds chart cap: "
            f"{maximum_chart_norm:.12g} > {cap:.12g}"
        )
    if not np.array_equal(chart_uv[0], chart_uv[-1]):
        raise RuntimeError("generated initial trajectory is not endpoint-closed")

    case_id = str(case.get("case_id", selected)).strip()
    if not case_id:
        raise ValueError(
            f"initialization case {selected} requires a non-empty case_id"
        )
    parameters.update(
        {
            "selection": selected,
            "case_id": case_id,
            "characteristic_radius_R_ref": characteristic_radius,
            "canonical_knot_count": int(len(chart_uv)),
            "maximum_chart_norm": maximum_chart_norm,
            "stochastic": False,
        }
    )
    return InitialTrajectory(
        selection=selected,
        case_id=case_id,
        chart_uv=chart_uv,
        generation_rule=rule,
        generation_parameters=parameters,
        desired_center_uv=center.copy(),
        characteristic_radius=characteristic_radius,
    )
