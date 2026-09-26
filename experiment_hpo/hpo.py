"""Prepare, run, resume and rank the full three-initialization parameter grid."""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import contextmanager, ExitStack
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import hashlib
from importlib.metadata import version
import itertools
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import yaml

from .report import (SHAPES, atomic_text, evaluate_task, file_hash, summarize_search,
                     verify_completed, write_csv, write_json)

PROJECT = Path(__file__).resolve().parents[1]
CONFIG_DIRECTORY = PROJECT / "src/soarm101_mujoco/assets/config"
DEFAULT_SEARCH = PROJECT / "experiment_hpo/results/run_001"
RESULTS_ROOT = PROJECT / "experiment_hpo/results"
LAST_SEARCH = RESULTS_ROOT / ".last_search.json"
# method: (module suffix, configuration section, parameter block, independent axes)
METHODS = {
    "radam_ilc": ("radam", "radam_experiment", "optimizer", ("eta_0", "beta", "c_theta", "p")),
    "euclidean_adam_ilc": ("euclidean_adam_ilc", "euclidean_adam_ilc_experiment", "learning_rule",
                           ("learning_rate_m", "beta1", "beta2")),
    "pd_ilc": ("pd_ilc", "pd_ilc_experiment", "learning_rule", ("learning_gain_p", "learning_gain_d")),
    "pid": ("pid", "pid_experiment", "controller", ("kp", "ki", "kd")),
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def source_fingerprint() -> str:
    """Freeze numerical implementation, model assets and HPO orchestration."""
    package = PROJECT / "src/soarm101_mujoco"
    files = [p for p in package.rglob("*") if p.is_file() and
             p.suffix.lower() in (".py", ".yaml", ".csv", ".xml", ".stl")]
    files += [p for p in Path(__file__).parent.glob("*.py") if not p.name.startswith("test_")]
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(str(path.relative_to(PROJECT)).encode())
        digest.update(file_hash(path).encode())
    return digest.hexdigest()


def runtime_versions() -> dict:
    return {"python": sys.version, **{name: version(name) for name in ("numpy", "mujoco", "PyYAML")}}


def grid_parameters(grid: dict, nu: float) -> dict:
    if not math.isfinite(nu) or not 0.5 <= nu <= 1.0:
        raise ValueError("nu must be in [0.5, 1]")
    if set(grid) != set(METHODS):
        raise ValueError("grid must contain exactly the four supported methods")
    combinations = {}
    for method, (_, _, _, keys) in METHODS.items():
        allowed = set(keys) | ({"eta_0_reference"} if method == "radam_ilc" else set())
        if set(grid[method]) - allowed or not set(keys) <= set(grid[method]):
            raise ValueError(f"unexpected/missing grid axes: {method}")
        for key in keys:
            values = grid[method][key]
            if not isinstance(values, list) or not values or any(
                type(v) not in (int, float) or not math.isfinite(v) for v in values
            ):
                raise ValueError(f"{method}.{key} must be a nonempty finite numeric list")
            if len(set(values)) != len(values):
                raise ValueError(f"duplicate candidates: {method}.{key}")
            for value in values:
                if key in ("beta", "beta1", "beta2") and not 0 <= value < 1:
                    raise ValueError(f"{key} must be in [0, 1)")
                if key in ("eta_0", "learning_rate_m") and value <= 0:
                    raise ValueError(f"{key} must be positive")
                if key == "c_theta" and not 0 < value <= 1:
                    raise ValueError("c_theta must be in (0, 1]")
                if key == "p" and not (value > 0.5 and value * nu > 0.5):
                    raise ValueError("R-ILC p must satisfy p > 1/2 and p*nu > 1/2")
                if key in ("kp", "ki", "kd", "learning_gain_p", "learning_gain_d") and value < 0:
                    raise ValueError(f"{key} must be nonnegative")
        combinations[method] = [dict(zip(keys, point)) for point in itertools.product(*(grid[method][k] for k in keys))]
    if len({len(points) for points in combinations.values()}) != 1:
        raise ValueError("all four methods must have equal configuration budgets")
    return combinations


def apply_parameters(base: dict, method: str, parameters: dict) -> dict:
    config = deepcopy(base)
    _, section, block, _ = METHODS[method]
    target = config[section][block]
    for key, value in parameters.items():
        if method == "radam_ilc" and key == "c_theta":
            target["theta_0"] = 1.0 - value
        elif method == "radam_ilc" and key == "p":
            target["eta_decay_power"] = target["theta_approach_power"] = value
        else:
            target[key] = value
    settings = config[section]
    settings["render_every_trials"] = 0
    settings["wait_for_final_viewer_close"] = False
    settings["generate_result_plots"] = False
    if method == "pid":
        settings["execution_count"] = 1
    else:
        settings["trial_count"] = 10
    return config


def prepare_search(root: Path, grid_path: Path, nu: float = 1.0,
                   methods: tuple[str, ...] | None = None) -> dict:
    sys.path.insert(0, str(PROJECT / "src"))
    from soarm101_mujoco.core.model_loader import load_config

    grid = yaml.safe_load(grid_path.read_text())
    points = grid_parameters(grid, nu)
    selected_methods = tuple(METHODS) if methods is None else methods
    if not selected_methods or len(set(selected_methods)) != len(selected_methods) or any(
        method not in METHODS for method in selected_methods
    ):
        raise ValueError("select distinct supported methods")
    bases = {method: load_config(CONFIG_DIRECTORY / f"{spec[0]}.yaml") for method, spec in METHODS.items()}
    # Optimizer/controller candidates must never change initial conditions or target.
    for key in ("initialization", "initialization_solver", "joint_manifold"):
        reference = bases["radam_ilc"]["radam_experiment"][key]
        if any(base["radam_experiment"][key] != reference for base in bases.values()):
            raise ValueError(f"baseline initialization settings differ: {key}")
    root.mkdir(parents=True, exist_ok=False)
    combinations, tasks = [], []
    for index in range(len(points["radam_ilc"])):
        for method in selected_methods:
            combo_id = f"{method}_{index:03d}"
            config_path = Path("configs") / f"{combo_id}.yaml"
            config = apply_parameters(bases[method], method, points[method][index])
            atomic_text(root / config_path, yaml.safe_dump(config, sort_keys=False))
            combinations.append({"combo_id": combo_id, "method": method, "parameters": points[method][index],
                                 "config": str(config_path), "config_sha256": file_hash(root / config_path)})
            for shape in SHAPES:
                tasks.append({"task_id": f"{combo_id}_{shape}", "combo_id": combo_id, "method": method,
                              "shape": shape, "config": str(config_path)})
    manifest = {
        "schema_version": 1, "created_at": now(), "source_sha256": source_fingerprint(),
        "runtime": runtime_versions(), "methods": list(selected_methods), "shapes": list(SHAPES),
        "grid": grid, "rilc_regularity_nu_assumption": nu,
        "score": "mean_over_heart_circle_triangle(final_cartesian_rmse / raw_initial_ik_fk_cartesian_rmse)",
        "initial_rmse_source": "Q1 raw MuJoCo FK vs desired target; PID uses prefeedback nominal FK",
        "ilc_execution_count": 10, "pid_execution_count": 1,
        "combinations": combinations, "tasks": tasks,
    }
    manifest_path = root / "search_manifest.yaml"
    atomic_text(manifest_path, yaml.safe_dump(manifest, sort_keys=False))
    atomic_text(root / "search_manifest.sha256", file_hash(manifest_path) + "\n")
    write_csv(root / "tasks.csv", tasks)
    summarize_search(root, manifest)
    return manifest


def load_search(root: Path, check_runtime: bool = True) -> dict:
    path = root / "search_manifest.yaml"
    if file_hash(path) != (root / "search_manifest.sha256").read_text().strip():
        raise ValueError("search manifest changed; prepare a new search directory")
    manifest = yaml.safe_load(path.read_text())
    if manifest.get("schema_version") != 1:
        raise ValueError("unsupported HPO manifest version")
    for combo in manifest["combinations"]:
        if file_hash(root / combo["config"]) != combo["config_sha256"]:
            raise ValueError(f"frozen configuration changed: {combo['config']}")
    if check_runtime and (source_fingerprint() != manifest["source_sha256"] or runtime_versions() != manifest["runtime"]):
        raise ValueError("source/assets/runtime changed; prepare a new search directory")
    return manifest


@contextmanager
def search_lock(root: Path):
    """One dispatcher per search; it owns the global worker limit and reports."""
    with (root / ".hpo.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("this search already has an active dispatcher") from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def select_tasks(manifest: dict, batch_size: int, batch_index: int | None) -> list[dict]:
    if batch_size < 1 or (batch_index is not None and batch_index < 0):
        raise ValueError("batch size must be positive; batch index must be nonnegative")
    combinations = manifest["combinations"]
    if batch_index is not None:
        start = batch_index * batch_size
        combinations = combinations[start:start + batch_size]
        if not combinations:
            raise ValueError("batch index is outside the grid")
    selected = {c["combo_id"] for c in combinations}
    return [task for task in manifest["tasks"] if task["combo_id"] in selected]


def child_environment() -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(PROJECT / "src"), env.get("PYTHONPATH"))))
    env.update({key: "1" for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                   "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")})
    env.update(MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
    return env


def task_command(task: dict, root: Path, attempt_directory: Path) -> list[str]:
    return [sys.executable, "-m", f"soarm101_mujoco.experiments.{METHODS[task['method']][0]}",
            "--config", str(root / task["config"]), "--output-root", str(attempt_directory),
            "--experiment-id", task["task_id"], "--initialization", task["shape"],
            "--render-every", "0", "--auto-close-final-viewer"]


def process_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def stop_child(process: subprocess.Popen) -> None:
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def run_search(root: Path, manifest: dict, *, workers: int = 4, batch_size: int = 24,
               batch_index: int | None = None, resume: bool = False,
               timeout_s: float | None = None) -> dict:
    if workers < 1 or (timeout_s is not None and (not math.isfinite(timeout_s) or timeout_s <= 0)):
        raise ValueError("workers and timeout must be positive")
    selected = select_tasks(manifest, batch_size, batch_index)
    pending = deque()
    for task in selected:
        state_path = root / "runs" / task["task_id"] / "state.json"
        if state_path.exists():
            state = json.loads(state_path.read_text())
            if not resume:
                raise ValueError("selected tasks have previous attempts; use --resume")
            if state["status"] == "completed":
                verify_completed(root, state)
                continue
            if state["status"] == "failed":
                continue
            if state["status"] == "running" and process_alive(state.get("pid")):
                raise ValueError(f"previous worker still alive: {task['task_id']} PID {state['pid']}")
        pending.append(task)
    active = {}
    env = child_environment()
    count = 0
    total = len(pending)
    print(f"Selected {len(selected)} tasks; pending {total}; workers {workers}", flush=True)
    try:
        while pending or active:
            while pending and len(active) < workers:
                task = pending.popleft()
                task_root = root / "runs" / task["task_id"]
                task_root.mkdir(parents=True, exist_ok=True)
                attempt = 1
                while (task_root / f"attempt_{attempt:03d}").exists():
                    attempt += 1
                attempt_directory = task_root / f"attempt_{attempt:03d}"
                attempt_directory.mkdir()
                output = attempt_directory / task["task_id"] / task["method"] / task["shape"]
                command = task_command(task, root, attempt_directory)
                state = {"status": "running", "started_at": now(), "attempt": attempt,
                         "output_directory": str(output.relative_to(root)), "command": command}
                log = (attempt_directory / "console.log").open("w")
                try:
                    process = subprocess.Popen(command, cwd=PROJECT, env=env, stdout=log,
                                               stderr=subprocess.STDOUT, start_new_session=True)
                except BaseException:
                    log.close()
                    state.update(status="interrupted", failure_reason="worker launch interrupted or failed")
                    write_json(task_root / "state.json", state)
                    raise
                state["pid"] = process.pid
                record = (process, log, time.monotonic(), state, task_root)
                active[task["task_id"]] = (task, record)
                write_json(task_root / "state.json", state)
                print(f"START {task['task_id']} PID={process.pid}", flush=True)
            for task_id, (task, record) in list(active.items()):
                process, log, start, state, task_root = record
                elapsed = time.monotonic() - start
                timed_out = timeout_s is not None and elapsed > timeout_s and process.poll() is None
                if timed_out:
                    stop_child(process)
                code = process.poll()
                if code is None:
                    continue
                log.close()
                state.update(finished_at=now(), wall_time_s=elapsed, return_code=code)
                try:
                    if timed_out:
                        raise ValueError(f"task timeout after {timeout_s} seconds")
                    if code != 0:
                        raise ValueError(f"worker exited with code {code}; see console.log")
                    state["metrics"] = evaluate_task(root / state["output_directory"], task["method"], task["shape"])
                    state["status"] = "completed"
                except Exception as exc:
                    state.update(status="failed", failure_reason=f"{type(exc).__name__}: {exc}")
                write_json(task_root / "state.json", state)
                del active[task_id]
                count += 1
                print(f"{state['status'].upper()} {task_id} ({count}/{total}, {elapsed:.1f}s)"
                      + (f" {state['failure_reason']}" if state['status'] == 'failed' else ''), flush=True)
            if active:
                time.sleep(0.2)
    finally:
        # SIGINT/SIGTERM and unexpected scheduler errors preserve each interrupted attempt.
        for task, record in active.values():
            process, log, start, state, task_root = record
            stop_child(process)
            log.close()
            state.update(status="interrupted", finished_at=now(), wall_time_s=time.monotonic() - start,
                         failure_reason="dispatcher interrupted")
            write_json(task_root / "state.json", state)
    return summarize_search(root, manifest)



def register_search(root: Path, methods: list[str]) -> None:
    """Remember the most recently launched search for each algorithm."""
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    with (RESULTS_ROOT / ".registry.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = RESULTS_ROOT / ".searches.json"
        searches = json.loads(path.read_text()) if path.exists() else {}
        searches.update({method: str(root) for method in methods})
        write_json(path, searches)


def summarize_all() -> dict:
    """Export one combined file only when all four searches have valid winners."""
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    target = RESULTS_ROOT / "best_parameters.yaml"
    with (RESULTS_ROOT / ".registry.lock").open("a") as registry_lock, ExitStack() as locks:
        fcntl.flock(registry_lock, fcntl.LOCK_EX)
        registry = RESULTS_ROOT / ".searches.json"
        searches = json.loads(registry.read_text()) if registry.exists() else {}
        # Preserve discovery of an older custom/combined search started before registration existed.
        if LAST_SEARCH.is_file():
            saved = json.loads(LAST_SEARCH.read_text())
            old_root = Path(saved["search_root"]).resolve()
            if (old_root / "search_manifest.yaml").is_file():
                old_manifest = load_search(old_root, check_runtime=False)
                for method in old_manifest["methods"]:
                    searches.setdefault(method, str(old_root))
        roots = {method: Path(searches.get(method, str(RESULTS_ROOT / method))).resolve()
                 for method in METHODS}
        summaries, manifests = {}, {}
        waiting, winners, references = {}, {}, {}
        for root in sorted(set(roots.values())):
            if not (root / "search_manifest.yaml").exists():
                continue
            locks.enter_context(search_lock(root))
            manifest = load_search(root, check_runtime=False)
            manifests[root] = manifest
            summaries[root] = summarize_search(root, manifest)
        protocol = None
        for method, root in roots.items():
            summary = summaries.get(root)
            if summary is None:
                waiting[method] = "missing_search"
                continue
            manifest = manifests[root]
            if method not in manifest["methods"]:
                raise ValueError(f"registered search does not contain {method}: {root}")
            signature = {key: manifest.get(key) for key in
                         ("grid", "score", "shapes", "ilc_execution_count", "pid_execution_count")}
            if protocol is None:
                protocol = signature
            elif protocol != signature:
                raise ValueError("Cannot combine searches with different grids or scoring protocols.")
            for shape, initial in summary["initial_conditions"].items():
                ref = references.setdefault(shape, initial)
                if initial["initial_target_sha256"] != ref["initial_target_sha256"] or not math.isclose(
                    initial["initial_rmse_m"], ref["initial_rmse_m"], rel_tol=1e-10, abs_tol=1e-12
                ):
                    raise ValueError(f"Cannot combine searches: initial trajectory, target, or initial RMSE differs for {shape}.")
            winner = summary["best"].get(method)
            if summary["status"] != "final":
                waiting[method] = "incomplete_search"
            elif not winner or winner["status"] != "completed":
                waiting[method] = "no_valid_configuration"
            else:
                winners[method] = {**winner, "search_root": str(root)}
        if waiting:
            # Do not present an old total as the result of newly selected searches.
            target.unlink(missing_ok=True)
            print("Combined export deferred: all four algorithms must have completed searches with valid optima.", flush=True)
            return {"status": "waiting", "waiting": waiting}
        atomic_text(target, yaml.safe_dump(winners, sort_keys=False))
        print(f"Generated: {target}", flush=True)
        return {"status": "final", "output": str(target), "best": winners}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Headless exhaustive grid search with mean normalized RMSE across three initializations.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="Resume the most recently launched search.")
    mode.add_argument("--summary", action="store_true", help="Export combined best parameters after all four algorithm searches are complete.")
    parser.add_argument("--workers", type=int, default=4, help="Number of concurrent workers when resuming (default: 4).")
    sub = parser.add_subparsers(dest="action")
    for label, method in (("R-ILC", "radam_ilc"), ("Adam-ILC", "euclidean_adam_ilc"),
                          ("PD-ILC", "pd_ilc"), ("PID", "pid")):
        simple = sub.add_parser(label, help=f"Prepare or resume the complete {label} grid search.")
        simple.set_defaults(method=method)
        simple.add_argument("--search-root", type=Path,
                            default=PROJECT / "experiment_hpo/results" / method)
        simple.add_argument("--workers", type=int, default=4)
        simple.add_argument("--batch-size", type=int, default=24)
        simple.add_argument("--batch-index", type=int, default=None)
        simple.add_argument("--timeout-seconds", type=float, default=None)
    prepare = sub.add_parser("prepare", help="Freeze configurations and create tasks without running simulations.")
    prepare.add_argument("--output-root", type=Path, default=DEFAULT_SEARCH)
    prepare.add_argument("--grid", type=Path, default=CONFIG_DIRECTORY / "hpo_grid.yaml")
    prepare.add_argument("--nu", type=float, default=1.0, help="Assumed R-ILC local regularity exponent; requires p*nu > 0.5.")
    run = sub.add_parser("run", help="Run the selected batch, or all tasks if no batch is specified.")
    run.add_argument("--search-root", type=Path, default=DEFAULT_SEARCH)
    run.add_argument("--workers", type=int, default=4)
    run.add_argument("--batch-size", type=int, default=24, help="Parameter combinations per batch; each includes three initializations.")
    run.add_argument("--batch-index", type=int, default=None, help="Zero-based batch index; omit to run all tasks.")
    run.add_argument("--resume", action="store_true")
    run.add_argument("--timeout-seconds", type=float, default=None)
    summary = sub.add_parser("summarize", help="Update search reports and export complete configurations after all tasks finish.")
    summary.add_argument("--search-root", type=Path, default=DEFAULT_SEARCH)
    args = parser.parse_args(argv)
    if args.summary and args.action is not None:
        parser.error("Use --summary without an algorithm name or subcommand.")
    if args.action is None and not (args.resume or args.summary):
        parser.error("Specify an algorithm, --resume, or --summary.")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    previous_handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGHUP)}
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    for sig in previous_handlers:
        signal.signal(sig, interrupted)
    try:
        if args.summary:
            result = summarize_all()
            print(yaml.safe_dump(result, sort_keys=False))
            return 0
        if args.action is None:
            if not LAST_SEARCH.is_file():
                raise ValueError("No previous search found. Start a search with python -m experiment_hpo <algorithm>.")
            saved = json.loads(LAST_SEARCH.read_text())
            args.search_root = Path(saved["search_root"])
            args.action = "run"
            args.batch_size = saved["batch_size"]
            args.batch_index = saved["batch_index"]
            args.timeout_seconds = saved["timeout_seconds"]
            print(f"Resuming {args.search_root}, workers={args.workers}", flush=True)
        if args.action == "prepare":
            root = args.output_root.expanduser().resolve()
            manifest = prepare_search(root, args.grid.expanduser().resolve(), args.nu)
            print(f"Prepared {len(manifest['combinations'])} combinations / {len(manifest['tasks'])} tasks: {root}")
            print("R-ILC regularity assumption nu=" + str(args.nu))
            return 0
        root = args.search_root.expanduser().resolve()
        simple_mode = hasattr(args, "method")
        if simple_mode and not root.exists():
            if args.workers < 1:
                raise ValueError("workers must be positive")
            manifest = prepare_search(root, CONFIG_DIRECTORY / "hpo_grid.yaml", methods=(args.method,))
            print(f"Prepared {args.action}: {len(manifest['combinations'])} combinations / "
                  f"{len(manifest['tasks'])} tasks: {root}", flush=True)
        with search_lock(root):
            manifest = load_search(root, check_runtime=simple_mode or args.action == "run")
            if simple_mode and manifest["methods"] != [args.method]:
                raise ValueError("search directory belongs to another method; choose a new --search-root")
            if simple_mode or args.action == "run":
                select_tasks(manifest, args.batch_size, args.batch_index)
                if args.workers < 1 or (args.timeout_seconds is not None and
                                       (not math.isfinite(args.timeout_seconds) or args.timeout_seconds <= 0)):
                    raise ValueError("workers and timeout must be positive")
                register_search(root, manifest["methods"])
                write_json(LAST_SEARCH, {"search_root": str(root), "methods": manifest["methods"],
                                        "batch_size": args.batch_size, "batch_index": args.batch_index,
                                        "timeout_seconds": args.timeout_seconds})
                summary = run_search(root, manifest, workers=args.workers, batch_size=args.batch_size,
                                     batch_index=args.batch_index, resume=True if simple_mode else args.resume,
                                     timeout_s=args.timeout_seconds)
            else:
                summary = summarize_search(root, manifest)
                print("Search reports updated. Run python -m experiment_hpo --summary to export the combined results.", flush=True)
        print(yaml.safe_dump(summary, sort_keys=False))
        return 2 if summary["failed"] else 0
    except KeyboardInterrupt:
        print("Interrupted; resume with: python -m experiment_hpo --resume", file=sys.stderr)
        return 130
    except (ValueError, OSError) as exc:
        print(f"HPO error: {exc}", file=sys.stderr)
        return 1
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
