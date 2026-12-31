"""Lightweight data schema for the unified Stage 4.2 ReferenceMotion interface."""

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np


class DiagnosticStatus(str, Enum):
    """Explicit evaluation state; never conflates unevaluated/unavailable/not_evaluable with normal."""

    NORMAL = "normal"
    ANOMALOUS = "anomalous"
    NOT_EVALUATED = "not_evaluated"
    NOT_EVALUABLE = "not_evaluable"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class PlaceholderSlot:
    """Explicit slot for optional future signals (terrain, events, GRF, foot contacts)."""

    status: DiagnosticStatus
    data: Any = None
    note: str = ""


@dataclass(frozen=True)
class CoordinateSpec:
    """Metadata describing a single OpenSim model generalized coordinate."""

    name: str
    motion_type: str  # 'rotational' or 'translational'
    joint: str
    unit_si: str  # 'rad' or 'm'
    unit_raw: str  # 'deg' or 'm'
    independent: bool
    locked: bool
    prescribed: bool
    dependent: bool
    constrained: bool
    clamped: bool
    constant_in_trial: bool
    range_si: tuple[float, float]
    observed_si: tuple[float, float] | None


@dataclass(frozen=True)
class JointCenterSpec:
    """Origin and coupling definition for a model joint center."""

    name: str
    joint_type: str
    parent_body: str
    child_body: str
    source_frame_path: str
    source_definition: str
    is_coupled_translation: bool
    frame_separation_range_m: tuple[float, float] | None
    is_free_translation: bool = False


@dataclass(frozen=True)
class AnomalyEvent:
    """Traceable marker and/or kinematic anomaly event preserving full temporal extent."""

    event_id: str
    domain: str  # 'marker', 'kinematic', or 'marker_and_kinematic'
    rule_id: str
    threshold_mm: float | None
    rule_description: str
    start_frame: int
    end_frame: int
    peak_frame: int
    start_time_s: float
    end_time_s: float
    peak_time_s: float
    duration_ms: float
    involved_markers: tuple[str, ...]
    involved_bodies: tuple[str, ...]
    peak_error_mm: float | None
    scope: str
    pattern: str
    kinematic_evidence: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MetadataSection:
    schema_version: str
    subject: str
    mode: str
    trial: str
    trial_stem: str
    session: str
    model_name: str
    model_xml_version: str
    opensim_version: str
    sample_rate_hz: float
    dt_median_s: float
    units: dict[str, str]
    world_frame: str
    gravity_m_s2: tuple[float, float, float]
    rotation_convention: str
    quaternion_convention: str
    transform_convention: str
    joint_center_convention: str
    coordinate_specs: tuple[CoordinateSpec, ...]
    joint_center_specs: tuple[JointCenterSpec, ...]
    independent_dof_count: int
    active_dof_count: int
    constant_coordinates: tuple[str, ...]
    source_hashes: dict[str, str]
    run_dir: Path
    audit_dir: Path | None
    locked_coordinates: tuple[str, ...] = ()

    @property
    def varying_coordinate_count(self) -> int:
        """Count of independent coordinates that vary numerically in this trial.

        Clarifies ``active_dof_count`` (``independent_dof_count - len(constant_coordinates)``),
        which reflects numerical variation in the trial rather than mechanically locked DOFs
        (tracked separately in ``locked_coordinates``).
        """
        return self.active_dof_count


@dataclass(frozen=True)
class TemporalQualityView:
    """Lightweight read-only view of Stage 4.3 temporal quality artifacts."""

    status: DiagnosticStatus
    subject: str
    mode: str
    trial: str | None
    temporal_dir: Path | None
    summary: dict[str, Any] | None
    events: tuple[dict[str, Any], ...]
    frame_kinematic_status: np.ndarray | None
    frame_marker_status: np.ndarray | None
    frame_pelvis_acc_m_s2: np.ndarray | None
    frame_max_joint_acc_deg_s2: np.ndarray | None
    frame_max_marker_err_mm: np.ndarray | None
    diagnostic_config_version: str | None
    note: str = ""


@dataclass(frozen=True)
class TimeSection:
    frame_indices: np.ndarray  # [T] int64 (original 0-based indices)
    timestamps: np.ndarray  # [T] float64 (original Header seconds)
    relative_time_s: np.ndarray  # [T] float64 (timestamps - trial_start_s)
    sample_rate_hz: float


@dataclass(frozen=True)
class KinematicsSection:
    coordinate_names: tuple[str, ...]
    coordinate_types: tuple[str, ...]
    coordinate_values_si: np.ndarray  # [T, C] float64
    coordinate_values_raw: np.ndarray  # [T, C] float64
    body_names: tuple[str, ...]
    body_parents: tuple[str, ...]
    body_positions: np.ndarray  # [T, B, 3] float64 (m, OpenSim Ground)
    body_rotations: np.ndarray  # [T, B, 3, 3] float64 (R_ground_from_body)
    body_quaternions: np.ndarray  # [T, B, 4] float64 (unit wxyz, continuous sign)
    pelvis_position: np.ndarray  # [T, 3] float64 view into body_positions
    pelvis_rotation: np.ndarray  # [T, 3, 3] float64 view into body_rotations
    foot_body_names: tuple[str, ...]
    joint_center_names: tuple[str, ...]
    joint_center_positions: np.ndarray  # [T, J, 3] float64 (m, child joint frame origin in Ground)
    joint_parent_positions: np.ndarray  # [T, J, 3] float64 (m, parent joint frame origin in Ground)
    diagnostic_derivatives: dict[str, np.ndarray] | None
    derivatives_metadata: dict[str, str]


@dataclass(frozen=True)
class ObservationsSection:
    marker_names: tuple[str, ...]
    marker_bodies: tuple[str, ...]
    marker_offsets_m: dict[str, tuple[float, float, float]]
    measured_markers_m: np.ndarray  # [T, M, 3] float64 (m, OpenSim Ground; NaN if invalid/missing)
    virtual_markers_m: np.ndarray  # [T, M, 3] float64 (m, OpenSim Ground)
    marker_source_indices: np.ndarray  # [T] int64 (-1 if unmatched)
    marker_timestamps: np.ndarray  # [T] float64
    extra_unlabeled_markers: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class QualitySection:
    marker_valid_mask: np.ndarray  # [T, M] bool (raw availability & finiteness only)
    marker_residuals_mm: np.ndarray  # [T, M] float64 (Euclidean mm; NaN where invalid)
    frame_rmse_mm: np.ndarray  # [T] float64
    frame_max_error_mm: np.ndarray  # [T] float64
    overall_stats: dict[str, Any]
    marker_anomaly_flags: dict[str, Any]
    kinematic_anomaly_flags: dict[str, Any]
    anomaly_events: tuple[AnomalyEvent, ...]


@dataclass(frozen=True)
class ConditionsSection:
    condition_kind: str  # 'label', 'speed', or 'unavailable'
    labels: np.ndarray | None  # [T] str array or None
    speed_m_s: np.ndarray | None  # [T] float64 array or None
    matched_frames: int
    max_time_diff_s: float | None
    experiment_metadata: dict[str, Any]
    terrain: PlaceholderSlot
    gait_events: PlaceholderSlot
    ground_reaction_forces: PlaceholderSlot
    foot_contacts: PlaceholderSlot


@dataclass(frozen=True)
class ReferenceFrame:
    """Single-frame snapshot view from a ReferenceMotion (zero-copy where possible)."""

    original_frame_index: int
    position_in_sequence: int
    timestamp: float
    relative_time_s: float
    coordinate_names: tuple[str, ...]
    coordinate_values_si: np.ndarray
    coordinate_values_raw: np.ndarray
    body_names: tuple[str, ...]
    body_positions: np.ndarray
    body_rotations: np.ndarray
    body_quaternions: np.ndarray
    pelvis_position: np.ndarray
    pelvis_rotation: np.ndarray
    joint_center_names: tuple[str, ...]
    joint_center_positions: np.ndarray
    marker_names: tuple[str, ...]
    marker_bodies: tuple[str, ...]
    measured_markers_m: np.ndarray
    virtual_markers_m: np.ndarray
    marker_valid_mask: np.ndarray
    marker_residuals_mm: np.ndarray
    frame_rmse_mm: float | None
    frame_max_error_mm: float | None
    kinematic_status: str
    condition_kind: str
    condition_label: str | None
    condition_speed_m_s: float | None
