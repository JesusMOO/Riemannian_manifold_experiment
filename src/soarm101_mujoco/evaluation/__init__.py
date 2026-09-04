"""Simulation metrics and file-based trial recording."""

from .formal_metrics import build_completed_trial_metrics
from .formal_recorder import FormalRunRecorder
from .joint_manifold_recorder import (
    JOINT_MANIFOLD_OPTIMIZER_ARRAY_KEYS,
    JOINT_MANIFOLD_SAMPLE_ARRAY_KEYS,
    JOINT_MANIFOLD_TRIAL_COLUMNS,
    JointManifoldRunRecorder,
    aggregate_joint_manifold_seed,
    read_joint_manifold_trials,
)
from .metrics import SimulationMetrics
from .recorder import TrialRecorder


__all__ = [
    "FormalRunRecorder",
    "JOINT_MANIFOLD_OPTIMIZER_ARRAY_KEYS",
    "JOINT_MANIFOLD_SAMPLE_ARRAY_KEYS",
    "JOINT_MANIFOLD_TRIAL_COLUMNS",
    "JointManifoldRunRecorder",
    "aggregate_joint_manifold_seed",
    "build_completed_trial_metrics",
    "read_joint_manifold_trials",
    "SimulationMetrics",
    "TrialRecorder",
]
