"""Read-only kinematics provider and unified MotionFrame reusing Stage 1.1 outputs."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from camargo_stage1.metrics import marker_errors


def classify_marker_side(name: str) -> str:
    """Classify marker side as 'L', 'R', or 'C' (central/unclassified)."""
    prefix = name.split("_", 1)[0].upper()
    if prefix == "L":
        return "L"
    if prefix == "R":
        return "R"
    return "C"


def _to_homogeneous(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class MotionFrame:
    """Unified single-frame kinematic snapshot shared across all views (OpenSim Ground, m, Y-up)."""

    frame_index: int | None
    timestamp: float | None
    joint_coordinates: np.ndarray | None  # [C] float64 SI (rad or m)
    coordinate_names: tuple[str, ...]
    body_transforms: dict[str, np.ndarray]  # body_name -> [4, 4] float64 (T_ground_from_body)
    joint_centers: dict[str, np.ndarray]  # joint_name -> [3] float64
    pelvis_position: np.ndarray  # [3] float64
    pelvis_rotation: np.ndarray  # [3, 3] float64
    measured_markers: np.ndarray | None  # [M, 3] float64 (NaN preserved where missing/invalid)
    virtual_markers: np.ndarray | None  # [M, 3] float64
    marker_valid_mask: np.ndarray | None  # [M] bool
    marker_residuals: np.ndarray | None  # [M] float64 mm (NaN where invalid)
    marker_names: tuple[str, ...]
    marker_sides: tuple[str, ...]
    valid_marker_count: int
    total_marker_count: int
    frame_rmse_mm: float | None
    frame_max_error_mm: float | None
    frame_max_marker: str | None
    condition_label: str = ""
    condition_speed_m_s: float | None = None
    label: str = ""

    # Backward-compatible Stage 2 aliases
    @property
    def timestamp_s(self) -> float | None:
        return self.timestamp

    @property
    def predicted_markers(self) -> np.ndarray | None:
        return self.virtual_markers

    @property
    def valid_mask(self) -> np.ndarray | None:
        return self.marker_valid_mask

    @property
    def errors_mm(self) -> np.ndarray | None:
        return self.marker_residuals


# Stage 2 alias
FrameState = MotionFrame


def frame_state_from_default(default_state: dict[str, np.ndarray], label: str = "default") -> MotionFrame:
    """Build a MotionFrame from OpenSim's default model state dictionary."""
    body_names = [str(x) for x in default_state["body_names"].tolist()]
    body_transforms = {
        name: _to_homogeneous(default_state["body_rotations"][k], default_state["body_positions"][k])
        for k, name in enumerate(body_names)
    }
    pelvis_T = body_transforms["pelvis"]
    joint_names = [str(x) for x in default_state["joint_center_names"].tolist()]
    joint_centers = {
        name: default_state["joint_center_positions"][k].astype(np.float64)
        for k, name in enumerate(joint_names)
    }
    marker_names = tuple(str(x) for x in default_state["marker_names"].tolist())
    marker_sides = tuple(classify_marker_side(n) for n in marker_names)
    virtual = default_state["predicted_markers"].astype(np.float64)
    coord_names = tuple(str(x) for x in default_state.get("coordinate_names", np.array([], dtype=str)).tolist())
    coord_vals = (
        default_state["coordinate_values"].astype(np.float64)
        if "coordinate_values" in default_state
        else None
    )
    return MotionFrame(
        frame_index=None,
        timestamp=None,
        joint_coordinates=coord_vals,
        coordinate_names=coord_names,
        body_transforms=body_transforms,
        joint_centers=joint_centers,
        pelvis_position=pelvis_T[:3, 3].copy(),
        pelvis_rotation=pelvis_T[:3, :3].copy(),
        measured_markers=None,
        virtual_markers=virtual,
        marker_valid_mask=None,
        marker_residuals=None,
        marker_names=marker_names,
        marker_sides=marker_sides,
        valid_marker_count=0,
        total_marker_count=len(marker_names),
        frame_rmse_mm=None,
        frame_max_error_mm=None,
        frame_max_marker=None,
        condition_label="model_default",
        label=label,
    )


class KinematicsProvider:
    """Read-only view over an existing Stage 1.1 source_kinematics.npz archive.

    Never alters poses, markers, timestamps, or error calculations. Computes real timing
    metadata directly from data timestamps (never hardcoded).
    """

    def __init__(self, npz_path: Path):
        self.npz_path = Path(npz_path).resolve(strict=True)
        with np.load(self.npz_path, allow_pickle=False) as archive:
            self._data = {k: archive[k] for k in archive.files}
        self.body_names = tuple(str(x) for x in self._data["body_names"].tolist())
        self.joint_names = tuple(str(x) for x in self._data["joint_center_names"].tolist())
        self.marker_names = tuple(str(x) for x in self._data["marker_names"].tolist())
        self.marker_sides = tuple(classify_marker_side(n) for n in self.marker_names)
        self.coord_names = tuple(str(x) for x in self._data["coordinate_names"].tolist())
        self.timestamps = self._data["timestamps"].astype(np.float64)
        if self.timestamps.ndim != 1 or len(self.timestamps) < 2 or not np.all(np.isfinite(self.timestamps)):
            raise ValueError(f"Expected >= 2 finite 1D timestamps in {self.npz_path}")
        dt = np.diff(self.timestamps)
        if not np.all(dt > 0):
            raise ValueError(f"Timestamps must be strictly increasing in {self.npz_path}")

        self.dt_median_s = float(np.median(dt))
        self.dt_min_s = float(np.min(dt))
        self.dt_max_s = float(np.max(dt))
        self.sample_rate_hz = float(1.0 / np.mean(dt))
        self.time_start_s = float(self.timestamps[0])
        self.time_end_s = float(self.timestamps[-1])
        self.duration_s = float(self.timestamps[-1] - self.timestamps[0])

        self._pelvis_idx = self.body_names.index("pelvis")
        self.pelvis_trajectory = self._data["body_positions"][:, self._pelvis_idx, :].astype(np.float64)
        self.condition_labels = (
            self._data["condition_labels"]
            if "condition_labels" in self._data
            else np.full(len(self.timestamps), "")
        )
        self.condition_speed = (
            self._data["condition_speed"].astype(np.float64)
            if "condition_speed" in self._data
            else None
        )
        # Reuse exact Stage 1.1 error calculation
        self.errors_mm = marker_errors(
            self._data["measured_markers"],
            self._data["predicted_markers"],
            self._data["valid_mask"],
        )

    @property
    def num_frames(self) -> int:
        return len(self.timestamps)

    def raw_array(self, key: str) -> np.ndarray:
        return self._data[key]

    def has_array(self, key: str) -> bool:
        return key in self._data

    def timing_audit(self) -> dict:
        """Audit real sampling rate, IK/Marker timestamp sync, and invalid marker observations."""
        dt = np.diff(self.timestamps)
        valid = self._data["valid_mask"].astype(bool)
        meas = self._data["measured_markers"]
        virt = self._data["predicted_markers"]
        unmatched_ik = 0
        max_time_diff_s = 0.0
        if "marker_source_indices" in self._data and "marker_timestamps" in self._data:
            idx = self._data["marker_source_indices"]
            mt = self._data["marker_timestamps"]
            matched = idx >= 0
            unmatched_ik = int((~matched).sum())
            if np.any(matched):
                max_time_diff_s = float(np.max(np.abs(self.timestamps[matched] - mt[idx[matched]])))
        return {
            "frames": int(self.num_frames),
            "time_start_s": self.time_start_s,
            "time_end_s": self.time_end_s,
            "duration_s": self.duration_s,
            "sample_rate_hz": self.sample_rate_hz,
            "dt_median_s": self.dt_median_s,
            "dt_min_s": self.dt_min_s,
            "dt_max_s": self.dt_max_s,
            "intervals_over_1_5x_median": int(np.sum(dt > 1.5 * self.dt_median_s)),
            "unmatched_ik_frames": unmatched_ik,
            "max_ik_marker_time_diff_s": max_time_diff_s,
            "total_marker_observations": int(valid.size),
            "valid_marker_observations": int(valid.sum()),
            "invalid_marker_observations": int((~valid).sum()),
            "nonfinite_measured_triplets": int((~np.isfinite(meas).all(axis=-1)).sum()),
            "nonfinite_virtual_triplets": int((~np.isfinite(virt).all(axis=-1)).sum()),
        }

    def verify_provenance(self, run_dir: Path | None = None) -> dict:
        """Verify cached run audit hashes against source dataset files on disk if available."""
        folder = Path(run_dir) if run_dir is not None else self.npz_path.parent
        audit_path = folder / "source_audit.json"
        if not audit_path.is_file():
            return {"checked": False, "reason": "source_audit.json not found"}
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        dataset_root = Path(audit["dataset_root"])
        mismatches = []
        missing = []
        checked = 0
        for key, info in audit.get("inputs", {}).items():
            p = dataset_root / info["path"]
            if not p.is_file():
                missing.append(str(p))
                continue
            checked += 1
            if _file_sha256(p) != info["sha256"]:
                mismatches.append(key)
        return {
            "checked": True,
            "files_verified": checked,
            "missing": missing,
            "mismatches": mismatches,
            "valid": not missing and not mismatches,
        }

    def get_frame(self, index: int, label: str | None = None) -> MotionFrame:
        if not (0 <= index < self.num_frames):
            raise IndexError(f"Frame index {index} out of range [0, {self.num_frames - 1}]")
        body_transforms = {
            name: _to_homogeneous(
                self._data["body_rotations"][index, k],
                self._data["body_positions"][index, k],
            )
            for k, name in enumerate(self.body_names)
        }
        pelvis_T = body_transforms["pelvis"]
        joint_centers = {
            name: self._data["joint_center_positions"][index, k].astype(np.float64)
            for k, name in enumerate(self.joint_names)
        }
        measured = self._data["measured_markers"][index].astype(np.float64)
        virtual = self._data["predicted_markers"][index].astype(np.float64)
        valid = (
            self._data["valid_mask"][index].astype(bool)
            & np.isfinite(measured).all(axis=-1)
            & np.isfinite(virtual).all(axis=-1)
        )
        errs = self.errors_mm[index].astype(np.float64)
        fin = valid & np.isfinite(errs)
        valid_count = int(fin.sum())
        if valid_count > 0:
            rmse = float(np.sqrt(np.mean(errs[fin] ** 2)))
            masked_errs = np.where(fin, errs, -np.inf)
            max_idx = int(np.argmax(masked_errs))
            max_err = float(errs[max_idx])
            max_marker = self.marker_names[max_idx]
        else:
            rmse = None
            max_err = None
            max_marker = None
        coords = (
            self._data["coordinate_values"][index].astype(np.float64)
            if "coordinate_values" in self._data
            else None
        )
        return MotionFrame(
            frame_index=int(index),
            timestamp=float(self.timestamps[index]),
            joint_coordinates=coords,
            coordinate_names=self.coord_names,
            body_transforms=body_transforms,
            joint_centers=joint_centers,
            pelvis_position=pelvis_T[:3, 3].copy(),
            pelvis_rotation=pelvis_T[:3, :3].copy(),
            measured_markers=measured,
            virtual_markers=virtual,
            marker_valid_mask=valid,
            marker_residuals=errs,
            marker_names=self.marker_names,
            marker_sides=self.marker_sides,
            valid_marker_count=valid_count,
            total_marker_count=len(self.marker_names),
            frame_rmse_mm=rmse,
            frame_max_error_mm=max_err,
            frame_max_marker=max_marker,
            condition_label=str(self.condition_labels[index]),
            condition_speed_m_s=(
                float(self.condition_speed[index])
                if self.condition_speed is not None and np.isfinite(self.condition_speed[index])
                else None
            ),
            label=label or f"frame_{index:04d}",
        )

    def select_stage2_keyframes(self) -> dict[str, int]:
        """Select start, typical hip-knee flexion, and stair stance frames from AB06 stair trial."""
        qdeg = np.rad2deg(self._data["coordinate_values"])
        kr = qdeg[:, self.coord_names.index("knee_angle_r")]
        hr = qdeg[:, self.coord_names.index("hip_flexion_r")]

        ascent = np.flatnonzero(self.condition_labels == "stairascent")
        if len(ascent) == 0:
            raise ValueError("No 'stairascent' frames found in trial")

        flex_score = hr[ascent] - kr[ascent]
        flex_r = int(ascent[np.argmax(flex_score)])

        calcn_r_idx = self.body_names.index("calcn_r")
        calcn_l_idx = self.body_names.index("calcn_l")
        vr = np.linalg.norm(
            np.gradient(self._data["body_positions"][:, calcn_r_idx], self.timestamps, axis=0), axis=1
        )
        vl = np.linalg.norm(
            np.gradient(self._data["body_positions"][:, calcn_l_idx], self.timestamps, axis=0), axis=1
        )
        stance_candidates = ascent[(ascent >= ascent[0] + 20) & (ascent <= ascent[-1] - 20)]
        if len(stance_candidates) == 0:
            stance_candidates = ascent
        stance_score = vr[stance_candidates] - 0.15 * vl[stance_candidates] + 0.002 * np.abs(kr[stance_candidates] + 25.0)
        stance = int(stance_candidates[np.argmin(stance_score)])

        return {
            "start": 0,
            "flexion": flex_r,
            "stance": stance,
        }

    def select_representative_frames(self) -> dict[str, int]:
        """Mode-agnostic selector (works for stair, levelground, ramp, treadmill)."""
        qdeg = np.rad2deg(self._data["coordinate_values"])
        kr = qdeg[:, self.coord_names.index("knee_angle_r")]
        kl = qdeg[:, self.coord_names.index("knee_angle_l")]
        hr = qdeg[:, self.coord_names.index("hip_flexion_r")]
        hl = qdeg[:, self.coord_names.index("hip_flexion_l")]
        # Knee flexion is negative in Gait2392
        flex_idx = int(np.argmax(np.maximum(hr - kr, hl - kl)))
        mid_idx = self.num_frames // 2
        return {
            "start": 0,
            "mid": mid_idx,
            "peak_flexion": flex_idx,
            "end": self.num_frames - 1,
        }
