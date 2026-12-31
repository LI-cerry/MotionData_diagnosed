"""Measure MyoLegs80 motion against the compiled MuJoCo terrain."""

import mujoco
import numpy as np

from .diagnostics import COUNT_TOLERANCE, evaluate

CONTACT_TOLERANCE_M = 0.005


def _foot_pairs(model: mujoco.MjModel, side: str) -> list[tuple[int, int]]:
    """Enumerate foot and static geometry pairs allowed by the collision masks."""
    bodies = [model.body(f"{part}_{side}").id for part in ("calcn", "toes")]
    feet = np.flatnonzero(np.isin(model.geom_bodyid, bodies))
    world = np.flatnonzero(model.geom_bodyid == 0)
    kind, mask = model.geom_contype, model.geom_conaffinity
    pairs = [
        (int(foot), int(surface))
        for foot in feet
        for surface in world
        if (kind[foot] & mask[surface]) or (kind[surface] & mask[foot])
    ]
    if not pairs:
        raise ValueError(f"No collidable terrain for foot {side}")
    return pairs


def _closest_point(
    model: mujoco.MjModel, data: mujoco.MjData, pairs: list[tuple[int, int]]
) -> tuple[float, int, np.ndarray, np.ndarray]:
    """Minimum signed distance [m], moving body ID and world contact point and normal."""
    segment = np.empty(6)
    best = mujoco.mjMAXVAL
    for foot, surface in pairs:
        distance = mujoco.mj_geomDistance(model, data, foot, surface, mujoco.mjMAXVAL, segment)
        if distance < best:
            best = distance
            body = model.geom_bodyid[foot]
            point = segment[:3].copy()
            # For coincident witnesses the normal is indeterminate. Assume a level support.
            normal = (
                (point - segment[3:]) / distance if abs(distance) > 1e-10 else np.array([0.0, 0.0, 1.0])
            )
    if best == mujoco.mjMAXVAL:
        raise ValueError("MuJoCo could not measure foot-to-terrain distances")
    return best, body, point, normal


def measure(
    model: mujoco.MjModel, qpos: np.ndarray, qvel: np.ndarray, stance: np.ndarray, fps: float
) -> tuple[dict[str, float | int | None], dict[str, np.ndarray]]:
    """Return JSON-ready statistics and frame diagnostics in right, left order.

    Stance is a boolean [T, 2] array independent of the measured distances.
    Negative distances mean penetration. Speed [m/s] measures the same foot
    material point in world 3D at two consecutive stance frames. Other speed
    entries are zero and excluded from aggregates. Gap statistics use absolute
    distances [m] to the closest surface, including stair risers.
    """
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Expected positive finite fps")
    stance = np.asarray(stance)
    if stance.dtype != np.bool_ or stance.shape != (len(qpos), 2):
        raise ValueError("Expected boolean stance with shape [frames, 2]")
    summary = evaluate(model, qpos, qvel)
    feet = [_foot_pairs(model, side) for side in ("r", "l")]
    distances = np.empty(stance.shape)
    normal_z = np.empty(stance.shape)
    speed = np.zeros(stance.shape)
    consecutive = np.zeros_like(stance)
    consecutive[1:] = stance[1:] & stance[:-1]
    terrain_depth = np.empty(len(qpos))
    self_depth = np.empty(len(qpos))

    data = mujoco.MjData(model)
    previous_pos = np.empty_like(data.xpos)
    previous_rot = np.empty_like(data.xmat)
    for i, pose in enumerate(qpos):
        data.qpos[:] = pose
        mujoco.mj_fwdPosition(model, data)
        moving = model.geom_bodyid[data.contact.geom] != 0
        external = moving[:, 0] ^ moving[:, 1]
        terrain_depth[i] = -data.contact.dist[external].min(initial=0.0)
        self_depth[i] = -data.contact.dist[moving.all(axis=1)].min(initial=0.0)

        for j, pairs in enumerate(feet):
            distances[i, j], body, point, normal = _closest_point(model, data, pairs)
            normal_z[i, j] = normal[2]
            if consecutive[i, j]:
                # Reuse the current witness in body coordinates. Two independent
                # nearest points can jump from heel to toe even in pure rolling.
                local = data.xmat[body].reshape(3, 3).T @ (point - data.xpos[body])
                before = previous_pos[body] + previous_rot[body].reshape(3, 3) @ local
                speed[i, j] = np.linalg.norm(point - before) * fps
        previous_pos[:] = data.xpos
        previous_rot[:] = data.xmat

    gaps = np.abs(distances[stance])
    speeds = speed[consecutive]
    summary.update(
        terrain_penetration_frames=int(np.count_nonzero(terrain_depth > COUNT_TOLERANCE)),
        max_terrain_penetration_m=float(terrain_depth.max()),
        stance_coverage=float(stance.any(axis=1).mean()),
        stance_samples=int(gaps.size),
        min_stance_normal_z=float(normal_z[stance].min()) if gaps.size else None,
        stance_contact_tolerance_m=CONTACT_TOLERANCE_M,
        stance_contact_ratio=float((gaps <= CONTACT_TOLERANCE_M).mean()) if gaps.size else None,
        max_stance_gap_m=float(gaps.max()) if gaps.size else None,
        mean_stance_gap_m=float(gaps.mean()) if gaps.size else None,
        stance_speed_samples=int(speeds.size),
        mean_stance_speed_m_s=float(speeds.mean()) if speeds.size else None,
        p95_stance_speed_m_s=float(np.percentile(speeds, 95)) if speeds.size else None,
        max_stance_speed_m_s=float(speeds.max()) if speeds.size else None,
    )
    return summary, {
        "foot_distance_m": distances,
        "foot_normal_z": normal_z,
        "stance_speed_m_s": speed,
        "terrain_penetration_m": terrain_depth,
        "self_penetration_m": self_depth,
    }
