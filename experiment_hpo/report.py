"""Validated Cartesian RMSE scoring for the three-initialization HPO search."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path

import numpy as np
import yaml

SHAPES = ("heart", "circle", "triangle")
ARTIFACTS = ("run_manifest.yaml", "trial_metrics.csv", "initial_joint_trajectory.npz", "sample_arrays.npz")


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def write_json(path: Path, data: dict) -> None:
    atomic_text(path, json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def array_hash(*arrays) -> str:
    digest = hashlib.sha256()
    for value in arrays:
        array = np.ascontiguousarray(value, dtype="<f8")
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def position_rmse(actual, desired) -> float:
    actual, desired = np.asarray(actual), np.asarray(desired)
    if actual.shape != (200, 3) or desired.shape != (200, 3):
        raise ValueError("RMSE requires two 200 x 3 trajectories")
    if not np.isfinite(actual).all() or not np.isfinite(desired).all():
        raise ValueError("non-finite trajectory")
    return float(np.sqrt(np.mean(np.sum((actual - desired) ** 2, axis=1))))


def evaluate_task(directory: Path, method: str, shape: str) -> dict:
    """Use raw Q1 MuJoCo FK, not the analytical initialization FK or IK residual."""
    expected = 1 if method == "pid" else 10
    manifest = yaml.safe_load((directory / "run_manifest.yaml").read_text())
    if manifest.get("run_status") != "completed":
        raise ValueError("run manifest is not completed")
    if manifest.get("method") != method or manifest.get("initialization_case") != shape:
        raise ValueError("run method/initialization does not match task")
    with (directory / "trial_metrics.csv").open(newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda r: int(r["trial_index"]))
    if [int(r["trial_index"]) for r in rows] != list(range(1, expected + 1)):
        raise ValueError("missing or duplicate trial rows")
    if any(r["trial_status"] != "completed" or r["method"] != method
           or r["initialization_case"] != shape for r in rows):
        raise ValueError("invalid trial row")
    with np.load(directory / "initial_joint_trajectory.npz", allow_pickle=False) as initial:
        joints = initial["initial_joint_position_rad"]
        analytical_initial = initial["initial_fk_output_xyz_m"]
        if joints.shape != (200, 5) or not np.isfinite(joints).all():
            raise ValueError("invalid initial joint trajectory")
        if not np.all(initial["initialization_ik_success"]):
            raise ValueError("initial IK failed")
    with np.load(directory / "sample_arrays.npz", allow_pickle=False) as sample:
        trials = sample["trial_index"]
        knots = sample["knot_index"]
        if trials.shape != (expected * 200,) or knots.shape != trials.shape:
            raise ValueError("incomplete sample arrays")
        if set(trials.tolist()) != set(range(1, expected + 1)):
            raise ValueError("unexpected sample trial indices")
        indices = {}
        desired = None
        for trial in range(1, expected + 1):
            index = np.flatnonzero(trials == trial)
            index = index[np.argsort(knots[index])]
            if not np.array_equal(knots[index], np.arange(1, 201)):
                raise ValueError("missing or duplicate knots")
            current_desired = sample["desired_surface_xyz_m"][index]
            if desired is None:
                desired = current_desired
            elif not np.array_equal(desired, current_desired):
                raise ValueError("target changed between trials")
            indices[trial] = index
        first = indices[1]
        joint_key = "nominal_joint_position_rad" if method == "pid" else "input_joint_position_rad"
        if not np.array_equal(joints, sample[joint_key][first]):
            raise ValueError("first measurement does not use saved IK Q1")
        raw_key = "measured_nominal_mujoco_fk_xyz_m" if method == "pid" else "mujoco_fk_output_xyz_m"
        raw_initial = sample[raw_key][first]
        if not np.isfinite(analytical_initial).all() or not np.allclose(
            analytical_initial, raw_initial, rtol=0, atol=2e-9
        ):
            raise ValueError("initial analytical and MuJoCo FK disagree")
        initial_rmse = position_rmse(raw_initial, desired)
        final_rmse = position_rmse(sample["mujoco_fk_output_xyz_m"][indices[expected]], desired)
    if initial_rmse <= 0:
        raise ValueError("initial RMSE must be positive for normalized scoring")
    if not math.isclose(final_rmse, float(rows[-1]["tracking_rmse_m"]), rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError("final CSV RMSE disagrees with raw MuJoCo samples")
    return {
        "initial_rmse_m": initial_rmse,
        "final_rmse_m": final_rmse,
        "ratio": final_rmse / initial_rmse,
        "initial_target_sha256": array_hash(joints, desired),
        "artifacts": {name: file_hash(directory / name) for name in ARTIFACTS},
    }


def verify_completed(root: Path, state: dict) -> None:
    directory = root / state["output_directory"]
    for name in ARTIFACTS:
        if file_hash(directory / name) != state["metrics"]["artifacts"][name]:
            raise ValueError(f"completed result changed: {directory / name}")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        atomic_text(path, "")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, stream.getvalue())


def summarize_search(root: Path, manifest: dict) -> dict:
    """Only export winners after all tasks are terminal, including recorded failures."""
    states = {}
    references = {}
    task_rows = []
    for task in manifest["tasks"]:
        path = root / "runs" / task["task_id"] / "state.json"
        state = json.loads(path.read_text()) if path.exists() else {"status": "pending"}
        states[task["task_id"]] = state
        row = {key: task[key] for key in ("task_id", "combo_id", "method", "shape")}
        row.update(status=state["status"], wall_time_s=state.get("wall_time_s", ""),
                   failure_reason=state.get("failure_reason", ""))
        if state["status"] == "completed":
            verify_completed(root, state)
            metrics = state["metrics"]
            reference = references.setdefault(task["shape"], metrics)
            if metrics["initial_target_sha256"] != reference["initial_target_sha256"] or not math.isclose(
                metrics["initial_rmse_m"], reference["initial_rmse_m"], rel_tol=1e-10, abs_tol=1e-12
            ):
                raise ValueError(f"Q1/target/initial RMSE differs for {task['shape']}; refusing ranking")
            row.update({key: metrics[key] for key in ("initial_rmse_m", "final_rmse_m", "ratio")})
        task_rows.append(row)
    finished = all(s["status"] in ("completed", "failed") for s in states.values())
    ranking = []
    for combo in manifest["combinations"]:
        row = {"combo_id": combo["combo_id"], "method": combo["method"],
               "parameters": json.dumps(combo["parameters"], sort_keys=True),
               "status": "pending", "score": "", "rank": "",
               "ranking_scope": "final" if finished else "provisional"}
        records = [states[f"{combo['combo_id']}_{shape}"] for shape in SHAPES]
        for shape, state in zip(SHAPES, records):
            if state["status"] == "completed":
                for key in ("initial_rmse_m", "final_rmse_m", "ratio"):
                    row[f"{shape}_{key}"] = state["metrics"][key]
        if any(s["status"] == "failed" for s in records):
            row["status"] = "failed"
        elif all(s["status"] == "completed" for s in records):
            row["status"] = "completed"
            row["score"] = sum(s["metrics"]["ratio"] for s in records) / 3.0
        row["wall_time_s"] = sum(s.get("wall_time_s", 0) for s in records)
        ranking.append(row)
    best = {}
    by_id = {combo["combo_id"]: combo for combo in manifest["combinations"]}
    for method in manifest["methods"]:
        valid = sorted((r for r in ranking if r["method"] == method and r["status"] == "completed"),
                       key=lambda r: (r["score"], r["combo_id"]))
        for rank, row in enumerate(valid, 1):
            row["rank"] = rank
        if finished:
            if not valid:
                best[method] = {"status": "no_valid_configuration"}
                continue
            winner = valid[0]
            combo = by_id[winner["combo_id"]]
            best[method] = {"status": "completed", "combo_id": combo["combo_id"],
                            "score": winner["score"], "parameters": combo["parameters"]}
            atomic_text(root / "reports" / f"best_{method}.yaml", (root / combo["config"]).read_text())
    write_csv(root / "reports" / "task_metrics.csv", task_rows)
    ranking.sort(key=lambda r: (r["method"], r["rank"] if r["rank"] != "" else math.inf, r["combo_id"]))
    write_csv(root / "reports" / "ranking.csv", ranking)
    summary = {"status": "final" if finished else "provisional", "task_count": len(states),
               "completed": sum(s["status"] == "completed" for s in states.values()),
               "failed": sum(s["status"] == "failed" for s in states.values()),
               "best": best,
               "initial_conditions": {shape: {key: m[key] for key in ("initial_target_sha256", "initial_rmse_m")}
                                      for shape, m in references.items()}}
    atomic_text(root / "reports" / "summary.yaml", yaml.safe_dump(summary, sort_keys=False))
    return summary
