"""Versioned, interpretable diagnostic configuration for Stage 4.3.

All thresholds herein are **diagnostic-only** for anomaly candidate surfacing and
are NOT training admission thresholds or confidence weights.
"""

from dataclasses import asdict, dataclass, field
from typing import Any

CONFIG_VERSION = "stage4_3.v1"

ACTIVE_LOWER_LIMB_JOINTS = (
    "hip_flexion_r",
    "hip_adduction_r",
    "hip_rotation_r",
    "knee_angle_r",
    "ankle_angle_r",
    "subtalar_angle_r",
    "hip_flexion_l",
    "hip_adduction_l",
    "hip_rotation_l",
    "knee_angle_l",
    "ankle_angle_l",
    "subtalar_angle_l",
)

PROXIMAL_JOINTS = (
    "hip_flexion_r",
    "hip_adduction_r",
    "hip_rotation_r",
    "knee_angle_r",
    "hip_flexion_l",
    "hip_adduction_l",
    "hip_rotation_l",
    "knee_angle_l",
)

DISTAL_JOINTS = (
    "ankle_angle_r",
    "subtalar_angle_r",
    "ankle_angle_l",
    "subtalar_angle_l",
)

LOWER_LIMB_BODIES = (
    "pelvis",
    "femur_r",
    "tibia_r",
    "talus_r",
    "calcn_r",
    "toes_r",
    "femur_l",
    "tibia_l",
    "talus_l",
    "calcn_l",
    "toes_l",
)

KEY_JOINT_CENTERS = ("hip_r", "hip_l", "knee_r", "knee_l", "ankle_r", "ankle_l")
VIRTUAL_FOOT_MARKERS = ("R_Heel", "L_Heel", "R_Toe_Tip", "L_Toe_Tip")


@dataclass(frozen=True)
class DiagnosticConfig:
    """Explicit parameters and provenance for Stage 4.3 temporal anomaly detection."""

    version: str = CONFIG_VERSION
    purpose: str = "diagnostic_only_not_training_admission"
    gap_factor: float = 1.5
    mad_scale: float = 1.4826
    mad_eps: float = 1e-9

    # Pelvis kinematic triggers (physical floor AND robust z-score)
    pelvis_lin_acc_floor_m_s2: float = 10.5
    pelvis_lin_acc_z: float = 5.0
    pelvis_ang_acc_floor_deg_s2: float = 5000.0
    pelvis_ang_acc_z: float = 6.0
    pelvis_cubic_pos_floor_mm: float = 0.5
    pelvis_cubic_pos_z: float = 8.0
    pelvis_cubic_rot_floor_deg: float = 0.25
    pelvis_cubic_rot_z: float = 8.0

    # Non-pelvis body kinematic triggers
    body_lin_acc_floor_m_s2: float = 60.0
    body_lin_acc_z: float = 8.0
    body_ang_acc_floor_deg_s2: float = 15000.0
    body_ang_acc_z: float = 8.0
    body_cubic_pos_floor_mm: float = 2.0
    body_cubic_pos_z: float = 10.0
    body_cubic_rot_floor_deg: float = 0.40
    body_cubic_rot_z: float = 10.0

    # Joint-space triggers (12 active lower-limb rotational coordinates)
    joint_proximal_acc_floor_deg_s2: float = 8000.0
    joint_distal_acc_floor_deg_s2: float = 15000.0
    joint_acc_z: float = 7.0
    joint_cubic_floor_deg: float = 0.30
    joint_cubic_z: float = 10.0

    # Joint-center & virtual foot-endpoint triggers
    jc_hip_acc_floor_m_s2: float = 25.0
    jc_distal_acc_floor_m_s2: float = 50.0
    jc_acc_z: float = 7.0
    jc_cubic_floor_mm: float = 1.5
    jc_cubic_z: float = 10.0
    foot_marker_acc_floor_m_s2: float = 80.0
    foot_marker_acc_z: float = 8.0
    foot_marker_cubic_floor_mm: float = 2.5
    foot_marker_cubic_z: float = 10.0

    # Marker residual triggers (descriptive thresholds matching Stage 4.1)
    marker_spike_mm: float = 40.0
    marker_severe_mm: float = 100.0
    marker_bias_mm: float = 20.0
    marker_bias_min_frames: int = 50  # 250 ms at 200 Hz
    marker_bias_min_duration_s: float = 0.25
    marker_jump_assoc_mm: float = 30.0
    marker_step_assoc_mm: float = 20.0

    # Cross-domain association and event merging
    merge_gap_frames: int = 5  # 25 ms at 200 Hz
    marker_kin_association_window_frames: int = 5  # ±25 ms window
    derivative_stencil_half_width: int = 2

    # Classification heuristic hints (diagnostic only)
    rapid_treadmill_speed_m_s: float = 1.2
    static_labels: tuple[str, ...] = ("stand", "idle")
    active_gait_labels: tuple[str, ...] = (
        "walk",
        "walk-rampascent",
        "walk-rampdescent",
        "walk-stairascent",
        "walk-stairdescent",
        "turn1",
        "turn2",
        "rampascent",
        "rampdescent",
        "stairascent",
        "stairdescent",
    )

    rules_metadata: dict[str, dict[str, Any]] = field(
        default_factory=lambda: {
            "time_axis_segmentation": {
                "math_definition": "Contiguous segment breaks where dt is non-finite, dt <= 0, or dt > gap_factor * dt_median.",
                "unit": "s",
                "scope": "all frames of each trial",
                "parameter_provenance": "Standard 1.5x sampling-period tolerance; zero gaps in all 4 AB06 trials.",
                "limitations": "Does not detect dropped packets that were already interpolated before MAT export.",
            },
            "centered_linear_and_angular_accel": {
                "math_definition": (
                    "a[i] = ((x[i+1]-x[i])/dt[i] - (x[i]-x[i-1])/dt[i-1]) / (0.5*(dt[i-1]+dt[i])). "
                    "For SO(3), omega[i] = log(R[i] @ R[i-1]^T)/dt[i-1] in OpenSim Ground world frame, "
                    "then centered vector difference alpha[i] = (omega[i+1] - omega[i]) / (0.5*(dt[i-1]+dt[i])). "
                    "Note: on uniform dt, 3-point linear midpoint residual r_lin = -(dt^2/2)*a is algebraically "
                    "equivalent to a[i] and is NOT counted as separate evidence."
                ),
                "unit": "m/s^2 (linear), deg/s^2 (angular)",
                "scope": "interior contiguous frames [seg_start+1, seg_end-2]",
                "parameter_provenance": (
                    "Combined physical floor + trial-level robust z-score (1.4826 * MAD) to avoid "
                    "flagging smooth high-rate physiological locomotion or naive >P99 cutoffs."
                ),
                "limitations": "Unsmoothed finite differences amplify high-frequency noise and pre-IK filter ringing.",
            },
            "lagrange_4pt_cubic_residual": {
                "math_definition": (
                    "r_cub[i] = x[i] - sum_{k in {i-2,i-1,i+1,i+2}} L_k(t_i) * x[k] using actual timestamps. "
                    "For SO(3), xi_k = log(R[i]^T @ R[k]), r_rot[i] = ||sum_k L_k(t_i) * xi_k||. "
                    "Exact zero for constant, linear, and constant-acceleration motion (and constant-omega SO(3))."
                ),
                "unit": "mm (position), deg (angle/orientation)",
                "scope": "interior contiguous frames [seg_start+2, seg_end-3]",
                "parameter_provenance": "Mathematically independent from 2nd-order acceleration (4th-difference order).",
                "limitations": (
                    "Strongly attenuated on bandlimited signals (Camargo writeTRC.m applied 6 Hz Butterworth pre-IK), "
                    "so it catches sharp post-filter kinks/impulses while smooth ~20-50 ms bumps are caught by 2nd-order accel."
                ),
            },
            "marker_residual_rules": {
                "math_definition": (
                    "Pointwise: valid Euclidean error ||p_meas - p_virt|| > 40 mm (severe > 100 mm). "
                    "Sustained bias: single valid marker > 20 mm continuously for >= 0.25 s (50 frames @ 200 Hz)."
                ),
                "unit": "mm",
                "scope": "all marker_valid_mask==True observations",
                "parameter_provenance": "Reuses Stage 4.1 descriptive diagnostic thresholds (20/40/100 mm).",
                "limitations": (
                    "Does not separate soft-tissue artifact, marker placement offset, scaling error, and camera occlusion "
                    "without raw C3D/video data."
                ),
            },
            "marker_kinematic_association": {
                "math_definition": (
                    "Associate kinematic candidates with marker anomalies within ±marker_kin_association_window_frames "
                    "(±25 ms at 200 Hz) and merge adjacent candidates with gap <= merge_gap_frames (25 ms)."
                ),
                "unit": "frames (s)",
                "scope": "cross-domain event merging",
                "parameter_provenance": (
                    "Accounts for 1-4 frame phase offsets caused by pre-IK low-pass filtering and centered vs "
                    "one-sided finite differences."
                ),
                "limitations": "Temporal co-occurrence establishes association, not definitive causal proof.",
            },
            "six_class_diagnostic_taxonomy": {
                "math_definition": (
                    "Mutually exclusive diagnostic categories: marker_only_anomaly, kinematic_only_anomaly, "
                    "marker_and_kinematic_joint_anomaly, sustained_spatial_fit_bias, "
                    "likely_rapid_physiological_motion, uncertain."
                ),
                "unit": "categorical",
                "scope": "merged events only (NOT training admission labels)",
                "parameter_provenance": "Stage 4.3 Task 3 specification.",
                "limitations": "Without GRF/EMG/video, borderline rapid distal impacts remain labeled 'uncertain'.",
            },
        }
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def default_config() -> DiagnosticConfig:
    return DiagnosticConfig()
