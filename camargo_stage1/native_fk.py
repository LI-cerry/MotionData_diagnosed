"""Native OpenSim subprocess. No IK, sensor filtering, or source file writes."""

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def convert_coordinates(raw, types):
    """Camargo readMOT -> SI, following the dataset's +Osim/FK.m."""
    if not set(types) <= {"rotational", "translational"}:
        raise ValueError("Unsupported motion type")
    values = np.array(raw, dtype=float, copy=True)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite IK coordinates")
    angular = np.asarray(types) == "rotational"
    values[:, angular] = np.deg2rad(values[:, angular])
    return values


def rotation(r):
    return [[r.get(i, j) for j in range(3)] for i in range(3)]


def frame_info(frame):
    transform = frame.findTransformInBaseFrame()
    return {
        "path": frame.getAbsolutePathString(),
        "body": frame.findBaseFrame().getName(),
        "local_translation_m": transform.p().to_numpy().tolist(),
        "local_rotation": rotation(transform.R()),
    }


def members(collection):
    return [collection.get(i) for i in range(collection.getSize())]


def run(model_file, source_file):
    import opensim as osim

    osim.Logger.removeFileSink()
    osim.Logger.setLevelString("warn")
    xml = ET.parse(model_file)
    if xml.findtext(".//length_units") != "meters":
        raise ValueError("Expected an OpenSim model in meters")
    model = osim.Model(str(model_file))
    state = model.initSystem()
    coords = members(model.getCoordinateSet())
    markers = members(model.getMarkerSet())
    joints = members(model.getJointSet())
    bodies = members(model.getBodySet())
    names = [c.getName() for c in coords]
    with np.load(source_file, allow_pickle=False) as source:
        times = source["timestamps"]
        columns = source["ik_names"].tolist()
        raw = source["ik_values"]
    audit = {
        "opensim": osim.GetVersionAndDate(),
        "python_executable": sys.executable,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "numpy_module": np.__file__,
        "opensim_module": osim.__file__,
        "model": model.getName(),
        "xml_version": xml.getroot().get("Version"),
        "length_units": xml.findtext(".//length_units"),
        "gravity_m_s2": model.getGravity().to_numpy().tolist(),
        "body_masses_kg": {b.getName(): b.getMass() for b in bodies},
        "constraints": [c.getName() for c in members(model.getConstraintSet())],
        "coordinates": {},
        "joints": {},
        "markers": {},
        "unmatched_ik": sorted(set(columns) - set(names)),
        "joint_center_convention": "Child joint frame origin in ground. For CustomJoint knees this follows the tibial frame, including the angle-dependent translation. It is not a measured instantaneous center of rotation.",
    }
    types = []
    independent = []
    kinds = {osim.Coordinate.Rotational: "rotational", osim.Coordinate.Translational: "translational"}
    for name, c in zip(names, coords, strict=True):
        kind = kinds[c.getMotionType()]
        types.append(kind)
        flags = {
            "locked": c.getLocked(state),
            "prescribed": c.isPrescribed(state),
            "dependent": c.isDependent(state),
            "constrained": c.isConstrained(state),
        }
        if not any(flags.values()):
            independent.append(name)
        audit["coordinates"][name] = dict(
            type=kind,
            joint=c.getJoint().getName(),
            **flags,
            independent=name in independent,
            clamped=c.getClamped(state),
            default_si=c.getDefaultValue(),
            range_si=[c.getRangeMin(), c.getRangeMax()],
            in_ik=name in columns,
        )
    audit["independent"] = independent
    missing = sorted(set(independent) - set(columns))
    if missing:
        raise ValueError(f"Missing independent coordinates: {missing}")
    # An override for constrained coordinates requires a separate model-specific policy.
    if audit["constraints"] or len(independent) != len(coords):
        raise ValueError(
            "This model has explicit constraints or non-independent coordinates. Review before FK."
        )
    ordered = raw[:, [columns.index(n) for n in names]]
    target = convert_coordinates(ordered, types)
    parents = {}
    for j in joints:
        parent, child = frame_info(j.getParentFrame()), frame_info(j.getChildFrame())
        parents[child["body"]] = parent["body"]
        axes = xml.findall(f".//JointSet/objects/*[@name='{j.getName()}']/SpatialTransform/TransformAxis")
        audit["joints"][j.getName()] = {
            "type": j.getConcreteClassName(),
            "parent": parent,
            "child": child,
            "spatial_transform": [
                {
                    "axis": node.get("name"),
                    "direction": node.findtext("axis").strip(),
                    "coordinates": node.findtext("coordinates", "").split(),
                    "functions": [
                        x.tag
                        for x in node.iter()
                        if x.get("name") == "function" or x.tag.endswith("Spline")
                    ],
                }
                for node in axes
            ],
        }
    for marker in markers:
        parent = marker.getParentFrame()
        audit["markers"][marker.getName()] = {
            "frame": parent.getAbsolutePathString(),
            "body": parent.findBaseFrame().getName(),
            "offset_m": marker.get_location().to_numpy().tolist(),
        }

    n = len(times)
    positions = np.empty((n, len(bodies), 3))
    rotations = np.empty((n, len(bodies), 3, 3))
    centers = np.empty((n, len(joints), 3))
    parent_origins = np.empty_like(centers)
    predicted = np.empty((n, len(markers), 3))
    actual = np.empty_like(target)
    child_frames = [j.getChildFrame() for j in joints]
    parent_frames = [j.getParentFrame() for j in joints]
    for i, t in enumerate(times):
        state.setTime(float(t))
        for c, value in zip(coords, target[i], strict=True):
            c.setValue(state, float(value), False)
        model.assemble(state)
        model.realizePosition(state)
        actual[i] = [c.getValue(state) for c in coords]
        for k, b in enumerate(bodies):
            transform = b.getTransformInGround(state)
            positions[i, k] = transform.p().to_numpy()
            rotations[i, k] = rotation(transform.R())
        centers[i] = [f.getPositionInGround(state).to_numpy() for f in child_frames]
        parent_origins[i] = [f.getPositionInGround(state).to_numpy() for f in parent_frames]
        predicted[i] = [m.getLocationInGround(state).to_numpy() for m in markers]
    if not np.allclose(target, actual, atol=1e-10, rtol=0):
        raise ValueError("Assembled state changed input coordinates")
    for k, name in enumerate(names):
        a = audit["coordinates"][name]
        lo, hi = a["range_si"]
        q = actual[:, k]
        a.update(
            observed_si=[float(q.min()), float(q.max())],
            constant=bool(np.ptp(q) == 0),
            outside_declared_range_frames=int(((q < lo) | (q > hi)).sum()),
        )
    for k, joint in enumerate(joints):
        delta = np.linalg.norm(centers[:, k] - parent_origins[:, k], axis=1)
        audit["joints"][joint.getName()]["frame_separation_m"] = [float(delta.min()), float(delta.max())]
    audit["assembly_max_abs_difference_si"] = float(np.max(np.abs(target - actual)))
    Path("model.json").write_text(json.dumps(audit, indent=2, allow_nan=False))
    np.savez(
        "fk.npz",
        timestamps=times,
        coordinate_names=names,
        coordinate_types=types,
        coordinate_values=actual,
        coordinate_values_raw=ordered,
        body_names=[b.getName() for b in bodies],
        body_parents=[parents[b.getName()] for b in bodies],
        body_positions=positions,
        body_rotations=rotations,
        joint_center_names=[j.getName() for j in joints],
        joint_center_positions=centers,
        joint_parent_positions=parent_origins,
        marker_names=list(audit["markers"]),
        marker_bodies=[m["body"] for m in audit["markers"].values()],
        predicted_markers=predicted,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
