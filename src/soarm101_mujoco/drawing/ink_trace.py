"""Lightweight simulated ink/contact trace recording."""

import numpy as np

from .contact_monitor import ContactSample


class InkTraceRecorder:
    """Record contact points while the canonical drawing contact is active."""

    def __init__(self, min_spacing_m: float = 0.0):
        if not np.isfinite(min_spacing_m) or min_spacing_m < 0.0:
            raise ValueError("min_spacing_m must be finite and non-negative")
        self.min_spacing_m = float(min_spacing_m)
        self._points: list[np.ndarray] = []

    def reset(self) -> None:
        self._points.clear()

    def update(self, contact: ContactSample, tcp_position) -> None:
        """Append the mean contact point, falling back to TCP if unavailable."""
        if not contact.active:
            return
        if contact.positions.size:
            point = np.mean(contact.positions, axis=0)
        else:
            point = np.asarray(tcp_position, dtype=float)
        if point.shape != (3,) or not np.all(np.isfinite(point)):
            return
        if self._points:
            distance = float(np.linalg.norm(point - self._points[-1]))
            if distance < self.min_spacing_m:
                return
        self._points.append(point.copy())

    @property
    def points(self) -> np.ndarray:
        """Return the trace as a detached ``[N,3]`` array."""
        if not self._points:
            return np.empty((0, 3), dtype=float)
        return np.asarray(self._points, dtype=float).reshape(-1, 3)
