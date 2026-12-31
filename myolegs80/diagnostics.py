"""Read-only kinematic diagnostics for exported MyoLegs80 trajectories."""

import mujoco
import numpy as np

# Keep raw maxima. Frame counts exclude solver roundoff below 1 µm or 1 µrad.
COUNT_TOLERANCE = 1e-6


def _foot_geoms(model: mujoco.MjModel) -> np.ndarray:
    bodies = [model.body(f"{part}_{side}").id for side in "rl" for part in ("calcn", "toes")]
    collidable = (model.geom_contype | model.geom_conaffinity) != 0
    ids = np.flatnonzero(np.isin(model.geom_bodyid, bodies) & collidable)
    supported = (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_ELLIPSOID)
    if not ids.size or not np.isin(model.geom_type[ids], supported).all():
        raise ValueError("Expected MyoLegs80 capsule and ellipsoid foot collision geoms")
    return ids


def evaluate(model: mujoco.MjModel, qpos: np.ndarray, qvel: np.ndarray) -> dict[str, float | int]:
    """Measure [frames, nq] poses without integration or correction.

    Validate [frames, nv] velocities and poses before calling MuJoCo. Distances
    use metres and angles use radians. Count a frame once per violation type.
    """
    qpos, qvel = np.asarray(qpos, dtype=np.float64), np.asarray(qvel)
    if qpos.ndim != 2 or not len(qpos) or qpos.shape[1] != model.nq:
        raise ValueError(f"Expected nonempty qpos with shape [frames, {model.nq}]")
    if qvel.shape != (len(qpos), model.nv):
        raise ValueError(f"Expected qvel with shape [{len(qpos)}, {model.nv}]")
    for name, values in (("qpos", qpos), ("qvel", qvel)):
        invalid = np.flatnonzero(~np.isfinite(values).all(axis=1))
        if invalid.size:
            raise ValueError(f"Non-finite {name} at frame {invalid[0]}")

    limited = model.jnt_limited
    angles = model.jnt_type[limited] == mujoco.mjtJoint.mjJNT_HINGE
    coords = qpos[:, model.jnt_qposadr[limited]]
    low, high = model.jnt_range[limited].T
    excess = np.maximum(low - coords, coords - high)

    floor = model.geom("floor").id
    feet = _foot_geoms(model)
    capsule = model.geom_type[feet] == mujoco.mjtGeom.mjGEOM_CAPSULE
    sizes = model.geom_size[feet]
    min_height = np.inf
    max_penetration = max_self_penetration = 0.0
    ground_frames = self_frames = 0
    max_residual = np.zeros(model.neq)
    data = mujoco.MjData(model)
    for pose in qpos:
        data.qpos[:] = pose
        mujoco.mj_fwdPosition(model, data)

        # Raw equality errors include each knee's polynomial and reference offset.
        eq = data.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY
        np.maximum.at(max_residual, data.efc_id[eq], np.abs(data.efc_pos[eq]))

        # World vertical in each geom frame. A capsule extends along local Z.
        vertical = data.geom_xmat[feet, 6:9]
        radius = np.where(
            capsule,
            sizes[:, 0] + sizes[:, 1] * np.abs(vertical[:, 2]),
            np.linalg.norm(vertical * sizes, axis=1),
        )
        min_height = min(min_height, (data.geom_xpos[feet, 2] - radius).min())

        # Contacts inside the solver margin may still have a positive distance.
        pairs = data.contact.geom
        ground = (pairs == floor).any(axis=1)
        internal = (model.geom_bodyid[pairs] != 0).all(axis=1)
        distances = data.contact.dist
        penetration = -distances[ground].min(initial=0.0)
        max_penetration = max(max_penetration, penetration)
        self_penetration = -distances[internal].min(initial=0.0)
        max_self_penetration = max(max_self_penetration, self_penetration)
        ground_frames += int(penetration > COUNT_TOLERANCE)
        self_frames += int(self_penetration > COUNT_TOLERANCE)

    angular_eq = model.jnt_type[model.eq_obj1id] == mujoco.mjtJoint.mjJNT_HINGE
    norm_error = np.abs(np.linalg.norm(qpos[:, 3:7], axis=1) - 1)
    return {
        "frames": len(qpos),
        "max_root_quat_norm_error": float(norm_error.max()),
        "count_tolerance_m_or_rad": COUNT_TOLERANCE,
        "joint_limit_frames": int(np.count_nonzero((excess > COUNT_TOLERANCE).any(axis=1))),
        "max_joint_limit_rad": float(excess[:, angles].max(initial=0.0)),
        "max_joint_limit_m": float(excess[:, ~angles].max(initial=0.0)),
        "max_coupling_residual_rad": float(max_residual[angular_eq].max(initial=0.0)),
        "max_coupling_residual_m": float(max_residual[~angular_eq].max(initial=0.0)),
        "min_foot_height_m": float(min_height),
        "ground_penetration_frames": ground_frames,
        "max_ground_penetration_m": float(max_penetration),
        "self_collision_frames": self_frames,
        "max_self_penetration_m": float(max_self_penetration),
    }
