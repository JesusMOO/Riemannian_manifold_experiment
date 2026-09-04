"""Optimization primitives for the implicit-joint-manifold experiment."""

from .joint_manifold import (
    EllipsoidOutputGeometry,
    ImplicitJointManifold,
    JointManifoldRAdam,
    JointObjectiveEvaluation,
    JointRAdamState,
    JointRAdamStepResult,
    JointTrackingObjective,
    RetractionResult,
)

__all__ = [
    "EllipsoidOutputGeometry",
    "ImplicitJointManifold",
    "JointManifoldRAdam",
    "JointObjectiveEvaluation",
    "JointRAdamState",
    "JointRAdamStepResult",
    "JointTrackingObjective",
    "RetractionResult",
]
