"""Independent OpenSim 4.6 FK cross-validation worker on sampled frames.

Loads raw .osim (temp copy) and raw numeric coordinates, runs fresh initSystem/assemble/realizePosition,
and outputs world transforms, joint centers, and virtual markers for direct comparison against NPZ.
"""

import json
import sys
from pathlib import Path

import numpy as np


def _rot_mat(r):
    return [[float(r.get(i, j)) for j in range(3)] for i in range(3)]


def run(model_file: str, input_npz: str, out_npz: str) -> None:
    import opensim as osim

    osim.Logger.removeFileSink()
    osim.Logger.setLevelString("warn")

    model = osim.Model(str(model_file))
    state = model.initSystem()
    coords = [model.getCoordinateSet().get(i) for i in range(model.getCoordinateSet().getSize())]
    bodies = [model.getBodySet().get(i) for i in range(model.getBodySet().getSize())]
    joints = [model.getJointSet().get(i) for i in range(model.getJointSet().getSize())]
    markers = [model.getMarkerSet().get(i) for i in range(model.getMarkerSet().getSize())]

    coord_names = [c.getName() for c in coords]
    is_rot = np.array([c.getMotionType() == osim.Coordinate.Rotational for c in coords], dtype=bool)

    with np.load(input_npz, allow_pickle=False) as inp:
        frame_indices = inp["frame_indices"].astype(int)
        timestamps = inp["timestamps"].astype(np.float64)
        ik_names = inp["ik_names"].tolist()
        ik_raw = inp["ik_values_raw"].astype(np.float64)

    order = [ik_names.index(n) for n in coord_names]
    q_si = ik_raw[:, order].copy()
    q_si[:, is_rot] = np.deg2rad(q_si[:, is_rot])

    n = len(frame_indices)
    body_pos = np.empty((n, len(bodies), 3), dtype=np.float64)
    body_rot = np.empty((n, len(bodies), 3, 3), dtype=np.float64)
    joint_pos = np.empty((n, len(joints), 3), dtype=np.float64)
    marker_pos = np.empty((n, len(markers), 3), dtype=np.float64)
    max_assembly_diff = 0.0

    for row, t in enumerate(timestamps):
        state.setTime(float(t))
        for c, val in zip(coords, q_si[row], strict=True):
            c.setValue(state, float(val), False)
        model.assemble(state)
        model.realizePosition(state)
        actual = np.array([c.getValue(state) for c in coords], dtype=np.float64)
        max_assembly_diff = max(max_assembly_diff, float(np.max(np.abs(actual - q_si[row]))))
        for k, b in enumerate(bodies):
            tf = b.getTransformInGround(state)
            body_pos[row, k] = tf.p().to_numpy()
            body_rot[row, k] = _rot_mat(tf.R())
        joint_pos[row] = [j.getChildFrame().getPositionInGround(state).to_numpy() for j in joints]
        marker_pos[row] = [m.getLocationInGround(state).to_numpy() for m in markers]

    np.savez(
        out_npz,
        frame_indices=frame_indices,
        body_names=np.array([b.getName() for b in bodies]),
        joint_names=np.array([j.getName() for j in joints]),
        marker_names=np.array([m.getName() for m in markers]),
        body_positions=body_pos,
        body_rotations=body_rot,
        joint_center_positions=joint_pos,
        predicted_markers=marker_pos,
        max_assembly_diff=np.array(max_assembly_diff, dtype=np.float64),
        opensim_version=np.array(str(osim.GetVersionAndDate())),
    )


if __name__ == "__main__":
    run(*sys.argv[1:4])
