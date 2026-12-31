"""Estimate straight walking terrain from SMPL-H ankle and toe support events."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .scene import Terrain


@dataclass(frozen=True)
class _Event:
    probe: int  # right ankle, left ankle, right toe, left toe
    start: int
    stop: int
    xyz: np.ndarray


def _smplh_probes(source: Path, models: Path) -> tuple[np.ndarray, float]:
    """Forward kinematics of the first twelve SMPL-H joints, without mesh skinning."""
    with np.load(source, allow_pickle=False) as motion:
        gender = motion["gender"].item()
        if isinstance(gender, bytes):
            gender = gender.decode()
        if gender not in ("male", "female", "neutral"):
            raise ValueError(f"Unsupported SMPL-H gender {gender!r}")
        poses = motion["poses"][:, :36]
        trans = motion["trans"]
        betas = motion.get("betas", np.zeros(16)).ravel()
        fps = float(motion["mocap_framerate"].item())
    if poses.shape != (len(poses), 36) or trans.shape != (len(poses), 3):
        raise ValueError("Expected SMPL-H joint poses and a matching [T,3] translation array")
    if not all(np.isfinite(x).all() for x in (poses, trans, betas)):
        raise ValueError("Non-finite SMPL-H motion or body shape")
    if len(poses) < 2 or not np.isfinite(fps) or fps <= 0:
        raise ValueError("A motion with at least two frames and a positive frame rate is required")
    with np.load(models / "smplh" / gender / "model.npz", allow_pickle=False) as body:
        shape = body["shapedirs"]
        count = min(len(betas), shape.shape[-1])
        rest = body["v_template"] + shape[..., :count] @ betas[:count]
        joints = body["J_regressor"][:12] @ rest
        parents = body["kintree_table"][0, :12]
    rot = Rotation.from_rotvec(poses.reshape(-1, 3)).as_matrix().reshape(len(poses), 12, 3, 3)
    xyz = np.empty((len(poses), 12, 3))
    xyz[:, 0] = trans + joints[0]
    for child, parent in enumerate(parents[1:], 1):
        xyz[:, child] = xyz[:, parent] + rot[:, parent] @ (joints[child] - joints[parent])
        rot[:, child] = rot[:, parent] @ rot[:, child]
    return xyz[:, [8, 7, 11, 10]], fps


def _support_events(probes: np.ndarray, fps: float) -> list[_Event]:
    """Use slow intervals near local height minima so a raised landing can support a foot."""
    events = []
    window = max(1, round(0.30 * fps))
    for probe, points in enumerate(probes.transpose(1, 0, 2)):
        speed = np.linalg.norm(np.diff(points, axis=0), axis=1) * fps
        slow = np.r_[speed[0], speed] < 0.30
        edges = np.flatnonzero(np.diff(np.r_[False, slow, False]))
        for start, stop in edges.reshape(-1, 2):
            if stop - start < round(0.05 * fps):
                continue
            mid = (start + stop) // 2
            xyz = np.median(points[start:stop], axis=0)
            if xyz[2] <= points[max(0, mid - window) : mid + window, 2].min() + 0.05:
                events.append(_Event(probe, int(start), int(stop), xyz))
    if not events:
        raise ValueError("No SMPL-H ankle or toe support detected")
    return events


def _stance(events: list[_Event], samples: np.ndarray) -> tuple[np.ndarray, int]:
    mask = np.zeros((len(samples), 2), dtype=bool)
    for event in events:
        mask[(samples >= event.start) & (samples < event.stop), event.probe % 2] = True
    good = np.flatnonzero(mask.any(axis=1))
    if not len(good):
        raise ValueError("No support remains at the requested sampling rate")
    missing = np.flatnonzero(~mask.any(axis=1))
    next_index = np.searchsorted(good, missing)
    before = good[np.maximum(0, next_index - 1)]
    after = good[np.minimum(len(good) - 1, next_index)]
    mask[missing] = mask[np.where(missing - before <= after - missing, before, after)]
    return mask, len(missing)


def _center(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Remove the unknown ankle and toe offsets above the supporting surface."""
    out = values.astype(float, copy=True)
    for group in np.unique(groups):
        selected = groups == group
        out[..., selected] -= out[..., selected].mean(axis=-1, keepdims=True)
    return out


def _rms(residual: np.ndarray) -> float:
    return float(np.sqrt(np.mean(residual**2)))


def _ramp(s: np.ndarray, dz: np.ndarray, groups: np.ndarray) -> tuple[float, float, float, dict]:
    # Fit a clipped line: two horizontal landings joined by a constant grade.
    # Beyond the outermost support observations, the breakpoints are unidentifiable.
    grid = np.unique(np.r_[np.arange(s.min(), s.max(), max(0.02, np.ptp(s) / 400)), s.max()])
    i, j = np.where(grid[None, :] - grid[:, None] >= 0.80)
    if not len(i):
        raise ValueError("Insufficient travel to fit a slope")
    x = _center(np.clip(s[None], grid[i, None], grid[j, None]), groups)
    grade = (x @ dz) / np.maximum(np.sum(x * x, axis=1), 1e-12)
    errors = np.mean((dz - grade[:, None] * x) ** 2, axis=1)
    best = int(np.argmin(errors))
    start, end = float(grid[i[best]]), float(grid[j[best]])
    slope = float(grade[best])
    rise = slope * (end - start)
    degrees = float(np.degrees(np.arctan(slope)))
    if abs(rise) < 0.10 or not 2 <= abs(degrees) <= 40:
        raise ValueError("Support heights do not describe a plausible ramp")
    return (
        start,
        end,
        rise,
        {
            "method": "support_clipped_line",
            "slope_deg": degrees,
            "grade": slope,
            "fit_rms_m": float(np.sqrt(errors[best])),
        },
    )


def _stairs(
    events: list[_Event],
    samples: np.ndarray,
    centers: np.ndarray,
    axis: np.ndarray,
    z: np.ndarray,
    dz: np.ndarray,
    groups: np.ndarray,
) -> tuple[float, float, float, int, dict]:
    # Cluster on relative heights before fitting a common riser across both probe types.
    relative = z.copy()
    for group in np.unique(groups):
        relative[groups == group] -= z[groups == group].min()
    order = relative.argsort()
    levels = np.zeros(len(z), dtype=int)
    levels[order[1:]] = np.cumsum(np.diff(relative[order]) > 0.07)
    steps = int(levels.max())
    if steps < 3:
        raise ValueError("At least two interior treads are needed to estimate stair spacing")
    index = _center(levels, groups)
    height = float((index @ dz) / (index @ index))
    # Register horizontal positions using the supplied feet. Landings do not fix tread depth.
    position = centers[..., :2] @ axis
    supports = np.full((len(samples), 2), -1, dtype=int)
    for event, level in zip(events, levels):
        supports[(samples >= event.start) & (samples < event.stop), event.probe % 2] = level
    if len(np.unique(supports[supports >= 0])) != steps + 1:
        raise ValueError("Missing target foot support for a stair level")
    s = np.array([np.median(position[supports == level]) for level in range(steps + 1)])
    ascending = s[-1] > s[0]
    if not ascending:
        s = s[::-1]
    if np.any(np.diff(s) <= 0):
        raise ValueError("Support levels are not monotone along the travel axis")
    tread = np.arange(1, steps)
    depth, offset = np.polyfit(tread, s[1:-1], 1)
    direction = 1 if ascending else -1
    # Shift vertical faces slightly toward the higher landing for toe clearance.
    start = float(offset + depth * 0.5 + direction * 0.02)
    end = float(start + depth * (steps - 1))
    return (
        start,
        end,
        direction * steps * height,
        steps,
        {
            "method": "support_height_levels",
            "step_height_m": height,
            "tread_depth_m": float(depth),
            "fit_rms_m": _rms(dz - index * height),
            "tread_rms_m": _rms(s[1:-1] - (offset + tread * depth)),
            "riser_shift_m": direction * 0.02,
        },
    )


def fit_terrain(
    source: Path,
    models: Path,
    kind: str,
    foot_centers: np.ndarray | None = None,
    measured: Terrain | None = None,
) -> tuple[Terrain, np.ndarray, dict]:
    """Return a world profile, right/left stance mask and JSON diagnostics.

    Without target feet the mask is at native SMPL-H rate. Target foot centers
    [T,2,3] must follow right/left order and GMR's trimmed sampling convention.
    """
    if kind not in ("flat", "slope", "stairs"):
        raise ValueError(f"Unknown terrain kind {kind!r}")
    probes, fps = _smplh_probes(source, models)
    events = _support_events(probes, fps)
    if foot_centers is None:
        centers = (probes[:, :2] + probes[:, 2:]) / 2
        samples = np.arange(len(probes))
    else:
        centers = np.asarray(foot_centers)
        if centers.ndim != 3 or centers.shape[1:] != (2, 3) or not np.isfinite(centers).all():
            raise ValueError("Foot centers must be finite [T, 2, 3] coordinates")
        samples = np.rint(np.linspace(0, len(probes) - 1, len(centers) + 2)[1:-1]).astype(int)
    stance, filled = _stance(events, samples)
    diagnostics = {"source_fps": fps, "support_events": len(events), "filled_frames": filled}
    if measured is not None:
        return measured, stance, {**diagnostics, "method": "measured"}

    xyz = np.array([event.xyz for event in events])
    groups = np.array([event.probe // 2 for event in events])
    dz = _center(xyz[:, 2], groups)
    travel = (centers[-1, :, :2] - centers[0, :, :2]).mean(axis=0)
    if kind == "stairs":
        if np.linalg.norm(travel) < 1e-6:
            raise ValueError("Cannot determine stair travel direction")
        axis = travel / np.linalg.norm(travel)
    else:
        xy = xyz[:, :2] - xyz[:, :2].mean(axis=0)
        axis = np.linalg.svd(xy, full_matrices=False)[2][0]
        if axis @ travel < 0:
            axis = -axis
    lateral = float(np.mean(centers[..., :2] @ [-axis[1], axis[0]]))
    s = xyz[:, :2] @ axis
    steps = 0
    if kind == "flat":
        start, end, rise = float(s.min()), float(s.max()), 0.0
        fit = {"method": "support_plane", "fit_rms_m": _rms(dz)}
    elif kind == "slope":
        start, end, rise, fit = _ramp(s, dz, groups)
    else:
        start, end, rise, steps, fit = _stairs(events, samples, centers, axis, xyz[:, 2], dz, groups)
    terrain = Terrain(
        kind, tuple(map(float, axis)), start, end, max(0.0, -rise), max(0.0, rise), steps, lateral
    )
    return terrain, stance, {**diagnostics, **fit, "rise_m": rise}
