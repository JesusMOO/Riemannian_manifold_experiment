"""Small file-based recorder for reproducible simulation trials."""

from pathlib import Path
import json

import numpy as np
import yaml


class TrialRecorder:
    """Save one rollout as NPZ arrays plus JSON/YAML metadata."""

    def save(self, directory, result, config: dict, seed: int) -> Path:
        output = Path(directory).expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)

        arrays = {
            "surface_uv": result.surface_uv,
            "timestamps": result.timestamps,
            "target_tcp": result.target_tcp,
            "target_normals": result.target_normals,
            "target_joints": result.target_joints,
            "ik_success": np.asarray(
                [item.success for item in result.ik_results],
                dtype=bool,
            ),
            "ik_position_error": np.asarray(
                [item.position_error for item in result.ik_results],
                dtype=float,
            ),
            "ik_normal_error": np.asarray(
                [
                    np.nan if item.normal_error is None else item.normal_error
                    for item in result.ik_results
                ],
                dtype=float,
            ),
            "ik_iterations": np.asarray(
                [item.iterations for item in result.ik_results],
                dtype=int,
            ),
        }
        if result.execution is not None:
            execution = result.execution
            arrays.update(
                {
                    "sample_times": execution.sample_times,
                    "executed_tcp": execution.executed_tcp,
                    "executed_tcp_rotation": execution.executed_tcp_rotation,
                    "executed_joints": execution.executed_joints,
                    "executed_joint_velocities": (
                        execution.executed_joint_velocities
                    ),
                    "contact_active": execution.contact_active,
                    "contact_position": execution.contact_position,
                    "solver_penetration": execution.solver_penetration,
                    "contact_force": execution.contact_force,
                    "contact_duration": execution.contact_duration,
                    "ink_trace_xyz": execution.ink_trace_xyz,
                }
            )
        np.savez_compressed(output / "trial_arrays.npz", **arrays)

        metadata = {
            "seed": int(seed),
            "metrics": result.metrics.as_dict(),
            "ik_messages": [item.message for item in result.ik_results],
        }
        (output / "metadata.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (output / "config_snapshot.yaml").write_text(
            yaml.safe_dump(config, sort_keys=False),
            encoding="utf-8",
        )
        return output
