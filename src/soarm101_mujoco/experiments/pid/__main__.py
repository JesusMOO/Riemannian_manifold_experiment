"""Run one sequential closed-loop PID execution over the shared 200-knot path."""

import argparse
import json
from pathlib import Path

from ...core.model_loader import load_config
from ...core.paths import get_config_path
from ..status_panel import single_experiment_panel
from ..radam.initialization import SUPPORTED_INITIALIZATIONS
from .runner import run_pid_experiment


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default=None, help="YAML profile; defaults to config/pid.yaml"
    )
    parser.add_argument("--output-root", default="results/formal")
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--render-every",
        type=int,
        choices=(0, 1),
        default=None,
        help="0 disables rendering; 1 renders the single PID execution",
    )
    parser.add_argument(
        "--initialization",
        choices=SUPPORTED_INITIALIZATIONS,
        default=None,
        help="shared frozen Q1 shape: heart (default), circle, or triangle",
    )
    parser.add_argument("--auto-close-final-viewer", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config or get_config_path("pid.yaml"))
    settings = config["pid_experiment"]
    execution_count = int(settings["execution_count"])
    shape = str(
        config["radam_experiment"]["initialization"]["selected_case"]
        if args.initialization is None
        else args.initialization
    )
    panel = single_experiment_panel(
        key="pid",
        algorithm="PID",
        shape=shape,
        results=str(Path(args.output_root) / args.experiment_id),
        trial_count=execution_count,
    )
    try:
        summary = run_pid_experiment(
            config,
            args.output_root,
            experiment_id=args.experiment_id,
            seed=args.seed,
            render_every=args.render_every,
            initialization_case=args.initialization,
            keep_final_viewer_open=False if args.auto_close_final_viewer else None,
            progress_callback=lambda current, status: panel.update(
                "pid", current_trial=current, status=status
            ),
        )
    except Exception:
        panel.update("pid", status="Failed")
        panel.finish()
        raise
    panel.finish()
    if not panel.enabled:
        print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["run_status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
