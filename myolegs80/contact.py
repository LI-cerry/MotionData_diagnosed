"""Kinematic contact refinement of a complete MyoLegs80 GMR-Fit sequence."""

from copy import copy

import mujoco as mj
import numpy as np
import osqp
from scipy import sparse

from terrain_reconstruction import Terrain

from .terrain_metrics import _closest_point, _foot_pairs

# Distances are in metres. The small positive gap leaves room for solver roundoff
# and remains within the 1 mm contact margin of the MyoLegs80 foot geoms.
GAP = 0.0005


def foot_centers(model: mj.MjModel, qpos: np.ndarray) -> np.ndarray:
    """Right and left hindfoot/forefoot midpoints [T,2,3] in world coordinates."""
    bodies = [model.body(f"{part}_{side}").id for side in "rl" for part in ("calcn", "toes")]
    points = np.empty((len(qpos), 2, 3))
    data = mj.MjData(model)
    for i, pose in enumerate(qpos):
        data.qpos[:] = pose
        mj.mj_kinematics(model, data)
        points[i] = data.xpos[bodies].reshape(2, 2, 3).mean(axis=1)
    return points


def velocities(model: mj.MjModel, qpos: np.ndarray, fps: float) -> np.ndarray:
    """MuJoCo tangent velocities, centered inside the clip and one-sided at its ends."""
    segments = np.empty((len(qpos) - 1, model.nv))
    for out, a, b in zip(segments, qpos[:-1], qpos[1:], strict=True):
        mj.mj_differentiatePos(model, out, 1 / fps, a, b)
    return np.vstack((segments[0], (segments[1:] + segments[:-1]) / 2, segments[-1]))


class _Coordinates:
    """Preserve root orientation and eliminate 14 polynomial knee coordinates."""

    def __init__(self, model):
        self.model = model
        dep, driver = model.eq_obj1id, model.eq_obj2id
        active = np.setdiff1d(np.arange(1, model.njnt), dep)
        self.free = np.r_[0:3, model.jnt_qposadr[active]]
        self.limits = np.vstack((np.tile([-np.inf, np.inf], (3, 1)), model.jnt_range[active]))
        self.dep = model.jnt_qposadr[dep]
        self.driver = model.jnt_qposadr[driver]
        self.cols = np.searchsorted(self.free, self.driver)
        self.rows = model.jnt_dofadr[dep]
        self.transform = np.zeros((model.nv, len(self.free)))
        self.transform[np.r_[0:3, model.jnt_dofadr[active]]] = np.eye(len(self.free))

    def project(self, qpos):
        model = self.model
        x = qpos[:, self.driver] - model.qpos0[self.driver]
        coeff = model.eq_data[:, :5].T
        y = np.polynomial.polynomial.polyval(x, coeff, tensor=False) + model.qpos0[self.dep]
        low, high = model.jnt_range[model.eq_obj1id].T
        qpos[:, self.dep] = y.clip(low, high)
        gradient = np.polynomial.polynomial.polyval(
            x, np.polynomial.polynomial.polyder(coeff), tensor=False
        )
        chain = np.broadcast_to(self.transform, (len(qpos), *self.transform.shape)).copy()
        chain[:, self.rows, self.cols] = np.where((y >= low) & (y <= high), gradient, 0)
        return chain


def _support_pairs(model, terrain, stance, centers):
    """Assign a single tread per stance bout to exclude the adjacent vertical wall."""
    pairs = [_foot_pairs(model, side) for side in "rl"]
    result = [pairs.copy() for _ in stance]
    if terrain.kind != "stairs":
        return result
    edges = np.linspace(terrain.start, terrain.end, terrain.steps)
    landings = ["floor", "terrain_platform"]
    if terrain.z0 > 0:
        landings.reverse()
    surfaces = [landings[0], *(f"terrain_step_{i}" for i in range(1, terrain.steps)), landings[1]]
    s = centers[:, :, :2] @ terrain.axis
    for side in (0, 1):
        bouts = np.flatnonzero(np.diff(np.r_[False, stance[:, side], False])).reshape(-1, 2)
        for start, stop in bouts:
            index = np.searchsorted(edges, np.median(s[start:stop, side]))
            surface = model.geom(surfaces[index]).id
            allowed = [pair for pair in pairs[side] if pair[1] == surface]
            for i in range(start, stop):
                result[i][side] = allowed
    return result


def _regularizer(n, dim):
    """Penalize pose changes, and the first and second differences of those changes."""
    scale = np.r_[5.0, 5.0, 3.0, np.ones(dim - 3)]
    eye = sparse.eye(n, format="csr")
    d1 = eye[1:] - eye[:-1]
    d2 = d1[1:] - d1[:-1]
    return sparse.kron(eye + 8 * (d1.T @ d1) + 100 * (d2.T @ d2), sparse.diags(scale**2), format="csr")


def _linearize(model, qpos, chain, stance, pairs, data, previous):
    """Linearize signed clearance and the velocity of the same material point."""
    dim = chain.shape[-1]
    values, columns, residuals, collisions = [], [], [], []
    jac = np.empty((3, model.nv))
    indices = np.arange(dim)

    def point_jac(d, point, body, i):
        mj.mj_jac(model, d, jac, None, point, body)
        return jac @ chain[i]

    def add(i, deriv, residual, weight):
        values.append(deriv * weight)
        columns.append(indices + i * dim)
        residuals.append(residual * weight)

    for i, pose in enumerate(qpos):
        data.qpos[:] = pose
        mj.mj_fwdPosition(model, data)
        for c in data.contact:
            if c.dist >= 0.015:
                continue
            a, b = model.geom_bodyid[c.geom]
            relative = point_jac(data, c.pos, b, i) - point_jac(data, c.pos, a, i)
            collisions.append(len(residuals))
            pad = 0.003 if (not a or not b) and abs(c.frame[2]) < 0.5 else 0.00025
            add(i, c.frame[:3] @ relative, c.dist - pad, 1.0)
        for side in np.flatnonzero(stance[i]):
            gap, body, point, normal = _closest_point(model, data, pairs[i][side])
            current = point_jac(data, point, body, i)
            add(i, normal @ current, gap - GAP, 300.0)
            if i and stance[i - 1, side]:
                local = data.xmat[body].reshape(3, 3).T @ (point - data.xpos[body])
                before = previous.xpos[body] + previous.xmat[body].reshape(3, 3) @ local
                earlier = point_jac(previous, before, body, i - 1)
                for k in range(3):
                    values.append(np.r_[-earlier[k], current[k]] * 180.0)
                    columns.append(np.r_[indices + (i - 1) * dim, indices + i * dim])
                    residuals.append((point[k] - before[k]) * 180.0)
        data, previous = previous, data

    indptr = np.r_[0, np.cumsum([len(x) for x in values])]
    matrix = sparse.csr_matrix(
        (np.concatenate(values), np.concatenate(columns), indptr),
        shape=(len(residuals), len(qpos) * dim),
    )
    return matrix, np.asarray(residuals), collisions


def _step(prior, matrix, error, collisions, x, delta, limits, it):
    obstacle = np.zeros(len(error), bool)
    obstacle[collisions] = True
    jac = matrix[~obstacle]
    damp = 50 if it < 3 else 5
    hessian = jac.T @ jac + prior + damp * sparse.eye(x.size)
    grad = jac.T @ error[~obstacle] + prior @ delta.ravel()
    # Box bounds on independent coordinates and separating planes for contacts.
    a = sparse.vstack((sparse.eye(x.size), matrix[obstacle]), format="csc")
    lo = np.r_[(limits[:, 0] - x).ravel(), -error[obstacle]]
    hi = np.r_[(limits[:, 1] - x).ravel(), np.full(len(collisions), np.inf)]
    qp = osqp.OSQP()
    qp.setup(
        P=sparse.triu(hessian, format="csc"),
        q=grad,
        A=a,
        l=lo,
        u=hi,
        verbose=False,
        eps_abs=3e-5,
        eps_rel=1e-4,
        max_iter=6000,
        polishing=True,
    )
    solution = qp.solve(raise_error=False)
    if solution.info.status_val not in (1, 2):
        raise RuntimeError(solution.info.status)
    return (x + solution.x.reshape(x.shape)).clip(*limits.T) - x


def refine(
    model: mj.MjModel, terrain: Terrain, original: np.ndarray, stance: np.ndarray, iterations: int = 18
) -> np.ndarray:
    """Solve across frames without changing the original GMR-Fit archive or time grid."""
    if original.ndim != 2 or original.shape[1] != model.nq or len(original) < 2:
        raise ValueError("Expected a trajectory of at least two poses")
    if stance.shape != (len(original), 2) or stance.dtype != np.bool_ or not stance.any():
        raise ValueError("Expected right/left stance labels with at least one support")
    # Explicit leg-to-leg pairs have their own margins. Enlarge both search
    # distances only on the optimization copy, leaving the evaluation scene intact.
    model = copy(model)
    model.geom_margin[:] = 0.015
    model.pair_margin[:] = 0.015
    coordinates = _Coordinates(model)
    free, limits = coordinates.free, coordinates.limits
    qpos = original.copy()
    qpos[:, free] = qpos[:, free].clip(*limits.T)
    pairs = _support_pairs(model, terrain, stance, foot_centers(model, original))
    prior = _regularizer(len(qpos), len(free))
    data, previous = mj.MjData(model), mj.MjData(model)
    for it in range(iterations):
        chain = coordinates.project(qpos)
        matrix, error, collisions = _linearize(model, qpos, chain, stance, pairs, data, previous)
        x = qpos[:, free]
        delta = _step(prior, matrix, error, collisions, x, x - original[:, free], limits, it)
        qpos[:, free] += (0.8 if it < 6 else 0.5 if it < 12 else 0.22) * delta
        if np.max(np.abs(delta)) < 1e-6:
            break
    coordinates.project(qpos)
    return qpos
