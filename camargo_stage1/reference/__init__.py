"""Unified, read-only source human ReferenceMotion interface (Stage 4.2).

Completely decoupled from OpenGL/GLFW rendering, MuJoCo, MyoLeg, and retargeting algorithms.
"""

from .motion import ReferenceMotion, load_reference_motion, load_temporal_quality, to_motion_frame
from .schema import (
    AnomalyEvent,
    ConditionsSection,
    CoordinateSpec,
    DiagnosticStatus,
    JointCenterSpec,
    KinematicsSection,
    MetadataSection,
    ObservationsSection,
    PlaceholderSlot,
    QualitySection,
    ReferenceFrame,
    TemporalQualityView,
    TimeSection,
)

__all__ = [
    "AnomalyEvent",
    "ConditionsSection",
    "CoordinateSpec",
    "DiagnosticStatus",
    "JointCenterSpec",
    "KinematicsSection",
    "MetadataSection",
    "ObservationsSection",
    "PlaceholderSlot",
    "QualitySection",
    "ReferenceFrame",
    "ReferenceMotion",
    "TemporalQualityView",
    "TimeSection",
    "load_reference_motion",
    "load_temporal_quality",
    "to_motion_frame",
]
