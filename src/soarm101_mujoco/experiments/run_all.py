"""Launch the four comparison experiments together with one shape argument."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Sequence

from .status_panel import TerminalStatusPanel


SUPPORTED_SHAPES = ("heart", "circle", "triangle")


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    label: str
    module: str
    execution_count: int
    render_every: int


EXPERIMENTS = (
    ExperimentSpec(
        "radam_ilc", "RAdam-ILC", "soarm101_mujoco.experiments.radam", 10, 2
    ),
    ExperimentSpec(
        "euclidean_adam_ilc",
        "Euclidean Adam-ILC",
        "soarm101_mujoco.experiments.euclidean_adam_ilc",
        10,
        2,
    ),
    ExperimentSpec(
        "pd_ilc", "PD-ILC", "soarm101_mujoco.experiments.pd_ilc", 10, 2
    ),
    ExperimentSpec("pid", "PID", "soarm101_mujoco.experiments.pid", 1, 1),
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run RAdam-ILC, Euclidean Adam-ILC, PD-ILC, and PID simultaneously, "
            "each in a separate MuJoCo window."
        )
    )
    parser.add_argument(
        "shape",
        nargs="?",
        choices=SUPPORTED_SHAPES,
        default="heart",
        help="Initial shape: heart (default), circle, or triangle",
    )
    return parser.parse_args(argv)


def _current_timestamp(now: datetime | None = None) -> str:
    value = datetime.now().astimezone() if now is None else now
    return value.strftime("%Y%m%d_%H%M%S")


def _batch_directory(project_root: Path, timestamp: str) -> Path:
    results_root = project_root / "results"
    base_name = f"four_experiments_{timestamp}"
    candidate = results_root / base_name
    suffix = 1
    while candidate.exists():
        candidate = results_root / f"{base_name}_{suffix:02d}"
        suffix += 1
    candidate.mkdir(parents=True)
    return candidate


def _command(
    spec: ExperimentSpec,
    *,
    batch_directory: Path,
    timestamp: str,
    shape: str,
) -> list[str]:
    return [
        sys.executable,
        "-m",
        spec.module,
        "--output-root",
        str(batch_directory),
        "--experiment-id",
        f"{spec.name}_{timestamp}",
        "--initialization",
        shape,
        "--render-every",
        str(spec.render_every),
    ]


def _child_environment(project_root: Path) -> dict[str, str]:
    environment = os.environ.copy()
    source_root = project_root / "src"
    if (source_root / "soarm101_mujoco").is_dir():
        existing = environment.get("PYTHONPATH")
        environment["PYTHONPATH"] = (
            str(source_root)
            if not existing
            else os.pathsep.join((str(source_root), existing))
        )
    return environment


def _stop_processes(processes: dict[str, subprocess.Popen]) -> None:
    for process in processes.values():
        if process.poll() is None:
            process.terminate()
    for process in processes.values():
        if process.poll() is not None:
            continue
        try:
            process.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def _generate_comparison_report(
    batch_directory: Path, timestamp: str
) -> dict[str, Path]:
    from ..evaluation.comparison_report import generate_comparison_report

    return generate_comparison_report(
        batch_directory, experiment_timestamp=timestamp
    )


def _completed_trial_count(path: Path) -> int:
    try:
        with path.open(newline="", encoding="utf-8") as stream:
            return sum(
                row.get("trial_status") == "completed"
                for row in csv.DictReader(stream)
            )
    except (FileNotFoundError, OSError):
        return 0


def run_four_experiments(shape: str, project_root: Path) -> int:
    if shape not in SUPPORTED_SHAPES:
        raise ValueError(f"unsupported initial shape: {shape}")

    project_root = project_root.expanduser().resolve()
    timestamp = _current_timestamp()
    batch_directory = _batch_directory(project_root, timestamp)
    environment = _child_environment(project_root)
    processes: dict[str, subprocess.Popen] = {}
    logs = {}
    return_codes: dict[str, int] = {}
    trial_csv_paths = {
        spec.name: (
            batch_directory
            / f"{spec.name}_{timestamp}"
            / spec.name
            / shape
            / "seed_00"
            / "trial_metrics.csv"
        )
        for spec in EXPERIMENTS
    }
    try:
        displayed_results = batch_directory.relative_to(project_root)
    except ValueError:
        displayed_results = batch_directory
    panel = TerminalStatusPanel(
        title="SO-ARM101 Four-Algorithm Experiment",
        shape=shape,
        results=str(displayed_results),
        algorithms=[(spec.name, spec.label) for spec in EXPERIMENTS],
        trial_count={spec.name: spec.execution_count for spec in EXPERIMENTS},
    )
    panel.render()

    try:
        for spec in EXPERIMENTS:
            experiment_id = f"{spec.name}_{timestamp}"
            experiment_directory = batch_directory / experiment_id
            experiment_directory.mkdir()
            log_path = experiment_directory / "console.log"
            log_stream = log_path.open("w", encoding="utf-8")
            logs[spec.name] = log_stream
            command = _command(
                spec,
                batch_directory=batch_directory,
                timestamp=timestamp,
                shape=shape,
            )
            process = subprocess.Popen(
                command,
                cwd=project_root,
                env=environment,
                stdout=log_stream,
                stderr=subprocess.STDOUT,
            )
            processes[spec.name] = process
            panel.update(
                spec.name,
                pid=process.pid,
                status="Initial IK",
            )

        while len(return_codes) < len(processes):
            for spec in EXPERIMENTS:
                name = spec.name
                process = processes[name]
                progress = _completed_trial_count(trial_csv_paths[name])
                if name in return_codes:
                    continue
                code = process.poll()
                if code is not None:
                    return_codes[name] = code
                    status = "Completed" if code == 0 else f"Failed ({code})"
                elif progress >= spec.execution_count:
                    status = "Waiting for window"
                elif progress > 0:
                    status = "Running"
                else:
                    status = "Initial IK"
                panel.update(name, status=status, current_trial=progress)
            if len(return_codes) < len(processes):
                time.sleep(0.25)
    except KeyboardInterrupt:
        _stop_processes(processes)
        for name in processes:
            panel.update(name, status="Stopped")
        panel.finish()
        return 130
    except Exception:
        _stop_processes(processes)
        raise
    finally:
        for stream in logs.values():
            stream.close()

    panel.finish()

    failed = [name for name, code in return_codes.items() if code != 0]
    if failed:
        print(f"Failed algorithms: {', '.join(failed)}. Check console.log files.")
        return 1
    try:
        report_paths = _generate_comparison_report(batch_directory, timestamp)
    except Exception as exc:
        print(f"Comparison report generation failed: {type(exc).__name__}: {exc}")
        return 1
    print(f"Comparison report: {report_paths['summary']}", flush=True)
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    project_root: Path | None = None,
) -> int:
    args = parse_args(argv)
    root = Path.cwd() if project_root is None else Path(project_root)
    return run_four_experiments(args.shape, root)


if __name__ == "__main__":
    raise SystemExit(main())
