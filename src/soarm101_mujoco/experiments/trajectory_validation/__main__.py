"""Command-line entry point for the no-optimizer trajectory validation."""

import argparse
import json

from ...core.model_loader import load_config
from ...core.paths import get_config_path
from .runner import run_validation, save_validation_output


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=None,
        help="YAML profile; defaults to config/trajectory_validation.yaml",
    )
    parser.add_argument(
        "--output-dir",
        default="results/trajectory_validation",
        help="directory for JSON, NPZ, and the resolved config",
    )
    parser.add_argument(
        "--execute-mode",
        choices=("none", "position_only", "position_normal"),
        default="position_only",
        help=(
            "none runs IK preflight only; position_only executes the formal "
            "task kinematics; position_normal is an optional non-paper "
            "mechanical diagnostic"
        ),
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="open the optional passive MuJoCo viewer",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = args.config or get_config_path("trajectory_validation.yaml")
    config = load_config(config_path)
    summary, arrays = run_validation(
        config,
        render=args.render,
        execute_mode=args.execute_mode,
    )
    output = save_validation_output(
        args.output_dir,
        config,
        summary,
        arrays,
    )
    summary_with_output = dict(summary)
    summary_with_output["output_directory"] = str(output)
    print(json.dumps(summary_with_output, indent=2, sort_keys=True))
    return 0 if summary["acceptance"]["run_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
