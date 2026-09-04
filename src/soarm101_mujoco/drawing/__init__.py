"""Surface mapping, rollout, contact, and simulated ink trace."""

from .rollout import RolloutResult, rollout
from .surface import surface_normal_xyz, surface_uv_to_xyz


__all__ = [
    "RolloutResult",
    "rollout",
    "surface_normal_xyz",
    "surface_uv_to_xyz",
]
