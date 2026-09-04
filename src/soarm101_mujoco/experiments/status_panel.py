"""Small ANSI terminal panel shared by single and combined experiment CLIs."""

from __future__ import annotations

from dataclasses import dataclass
import os
import sys
from typing import Mapping, Sequence, TextIO


@dataclass
class _StatusRow:
    key: str
    algorithm: str
    pid: int | None
    status: str
    current_trial: int
    trial_count: int


class TerminalStatusPanel:
    """Render experiment status in one fixed terminal region."""

    def __init__(
        self,
        *,
        title: str,
        shape: str,
        results: str,
        algorithms: Sequence[tuple[str, str]],
        trial_count: int | Mapping[str, int],
        stream: TextIO | None = None,
        enabled: bool | None = None,
    ) -> None:
        self.stream = sys.stdout if stream is None else stream
        self.enabled = (
            bool(self.stream.isatty()) if enabled is None else bool(enabled)
        )
        self.title = str(title)
        self.shape = str(shape)
        self.results = str(results)
        if isinstance(trial_count, Mapping):
            if set(trial_count) != {key for key, _ in algorithms}:
                raise ValueError("trial_count keys must match the configured algorithms")
            trial_counts = {key: int(value) for key, value in trial_count.items()}
        else:
            trial_counts = {key: int(trial_count) for key, _ in algorithms}
        if any(value < 1 for value in trial_counts.values()):
            raise ValueError("trial_count values must be positive")
        self._rows = {
            key: _StatusRow(
                key=key,
                algorithm=label,
                pid=None,
                status="Starting",
                current_trial=0,
                trial_count=trial_counts[key],
            )
            for key, label in algorithms
        }
        if not self._rows:
            raise ValueError("the status panel requires at least one algorithm")
        self._rendered_line_count = 0

    def update(
        self,
        key: str,
        *,
        pid: int | None = None,
        status: str | None = None,
        current_trial: int | None = None,
    ) -> None:
        row = self._rows[key]
        changed = False
        if pid is not None:
            value = int(pid)
            changed = changed or row.pid != value
            row.pid = value
        if status is not None:
            value = str(status)
            changed = changed or row.status != value
            row.status = value
        if current_trial is not None:
            current_trial = int(current_trial)
            if not 0 <= current_trial <= row.trial_count:
                raise ValueError("trial progress lies outside the configured range")
            changed = changed or row.current_trial != current_trial
            row.current_trial = current_trial
        if changed:
            self.render()

    def render(self) -> None:
        if not self.enabled:
            return
        algorithm_width = max(
            24,
            len("Algorithm"),
            *(len(row.algorithm) for row in self._rows.values()),
        )
        lines = [
            self.title,
            f"Shape: {self.shape}",
            f"Results: {self.results}",
            "",
            (
                f"{'Algorithm':<{algorithm_width}}  "
                f"{'PID':<8}  {'Status':<20}  Progress"
            ),
        ]
        for row in self._rows.values():
            pid = "-" if row.pid is None else str(row.pid)
            progress = f"{row.current_trial} / {row.trial_count}"
            lines.append(
                f"{row.algorithm:<{algorithm_width}}  "
                f"{pid:<8}  {row.status:<20}  {progress}"
            )
        if self._rendered_line_count:
            self.stream.write(f"\x1b[{self._rendered_line_count}F")
        self.stream.write("\x1b[0J")
        self.stream.write("\n".join(lines) + "\n")
        self.stream.flush()
        self._rendered_line_count = len(lines)

    def finish(self) -> None:
        """Leave the final panel visible and place subsequent output below it."""
        if self.enabled:
            self.stream.flush()


def single_experiment_panel(
    *,
    key: str,
    algorithm: str,
    shape: str,
    results: str,
    trial_count: int,
) -> TerminalStatusPanel:
    """Create and initially render the standard one-algorithm panel."""
    panel = TerminalStatusPanel(
        title=f"SO-ARM101 {algorithm} Experiment",
        shape=shape,
        results=results,
        algorithms=[(key, algorithm)],
        trial_count=trial_count,
    )
    panel.update(key, pid=os.getpid(), status="Initial IK", current_trial=0)
    return panel
