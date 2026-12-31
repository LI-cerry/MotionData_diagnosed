"""OpenSim subprocess worker: extract Mesh metadata, PolygonalMesh checks, and default state.

Runs under an ABI-compatible Python interpreter with OpenSim bindings (via camargo_stage1.fk.runtime).
Read-only: loads a temporary copy of the .osim file and never modifies dataset files.
"""

import json
import sys
from pathlib import Path

import numpy as np


def _rotation_matrix(r):
    return [[float(r.get(i, j)) for j in range(3)] for i in range(3)]


def _members(collection):
    return [collection.get(i) for i in range(collection.getSize())]


def _validate_mesh_with_simbody(osim, vtp_path: Path) -> dict:
    pm = osim.simbody.PolygonalMesh()
    pm.loadFile(str(vtp_path))
    n_verts = int(pm.getNumVertices())
    n_faces = int(pm.getNumFaces())
    if n_verts == 0 or n_faces == 0:
        raise ValueError(f"Empty PolygonalMesh loaded from {vtp_path}")
    verts = np.empty((n_verts, 3), dtype=np.float64)
    for i in range(n_verts):
        p = pm.getVertexPosition(i)
        verts[i, 0] = p.get(0)
        verts[i, 1] = p.get(1)
        verts[i, 2] = p.get(2)
    arities: dict[str, int] = {}
    for fi in range(n_faces):
        k = int(pm.getNumVerticesForFace(fi))
        key = str(k)
        arities[key] = arities.get(key, 0) + 1
    return {
        "osim_num_vertices": n_verts,
        "osim_num_faces": n_faces,
        "osim_face_arities": arities,
        "osim_has_normals": bool(pm.hasNormals()),
        "osim_has_vertex_normals": bool(pm.hasNormalsAtVertices()),
        "osim_has_face_normals": bool(pm.hasNormalsAtFaces()),
        "osim_bounds_min_m": verts.min(axis=0).tolist(),
        "osim_bounds_max_m": verts.max(axis=0).tolist(),
    }


def run(model_file: str, geometry_dir: str, out_json: str, out_npz: str) -> None:
    import opensim as osim

    osim.Logger.removeFileSink()
    osim.Logger.setLevelString("warn")

    geom_dir = Path(geometry_dir).resolve(strict=True)
    osim.ModelVisualizer.addDirToGeometrySearchPaths(str(geom_dir))

    model = osim.Model(str(model_file))
    state = model.initSystem()
    model.realizePosition(state)

    meshes = []
    for comp in model.getComponentsList():
        mesh = osim.Mesh.safeDownCast(comp)
        if mesh is None:
            continue
        mesh_file = str(mesh.get_mesh_file()).strip()
        app = mesh.get_Appearance()
        visible = bool(app.get_visible())
        frame = mesh.getFrame()
        base_frame = frame.findBaseFrame()
        tf_base_attach = frame.findTransformInBaseFrame()
        tf_ground_attach = frame.getTransformInGround(state)
        tf_ground_base = base_frame.getTransformInGround(state)

        scale = [float(x) for x in mesh.get_scale_factors().to_numpy().tolist()]
        entry = {
            "name": str(mesh.getName()),
            "component_path": str(mesh.getAbsolutePathString()),
            "mesh_file": mesh_file,
            "scale_factors": scale,
            "visible": visible,
            "opacity": float(app.get_opacity()),
            "color": [float(x) for x in app.get_color().to_numpy().tolist()],
            "attach_frame_path": str(frame.getAbsolutePathString()),
            "base_body": str(base_frame.getName()),
            "local_translation_m": [float(x) for x in tf_base_attach.p().to_numpy().tolist()],
            "local_rotation": _rotation_matrix(tf_base_attach.R()),
            "default_attach_translation_m": [float(x) for x in tf_ground_attach.p().to_numpy().tolist()],
            "default_attach_rotation": _rotation_matrix(tf_ground_attach.R()),
            "default_base_translation_m": [float(x) for x in tf_ground_base.p().to_numpy().tolist()],
            "default_base_rotation": _rotation_matrix(tf_ground_base.R()),
        }

        if visible:
            resolved = geom_dir / mesh_file
            if not resolved.is_file():
                raise FileNotFoundError(
                    f"Missing required visible geometry file '{mesh_file}' in {geom_dir}. "
                    "Refusing silent substitution."
                )
            entry["resolved_path"] = str(resolved)
            entry.update(_validate_mesh_with_simbody(osim, resolved))
        else:
            entry["resolved_path"] = str(geom_dir / mesh_file) if (geom_dir / mesh_file).is_file() else None

        meshes.append(entry)

    # Export OpenSim default state (positions, rotations, joint centers, virtual markers)
    bodies = _members(model.getBodySet())
    joints = _members(model.getJointSet())
    markers = _members(model.getMarkerSet())
    coords = _members(model.getCoordinateSet())

    body_positions = np.array([b.getTransformInGround(state).p().to_numpy() for b in bodies], dtype=np.float64)
    body_rotations = np.array([_rotation_matrix(b.getTransformInGround(state).R()) for b in bodies], dtype=np.float64)
    joint_centers = np.array([j.getChildFrame().getPositionInGround(state).to_numpy() for j in joints], dtype=np.float64)
    joint_parents = np.array([j.getParentFrame().getPositionInGround(state).to_numpy() for j in joints], dtype=np.float64)
    marker_positions = np.array([m.getLocationInGround(state).to_numpy() for m in markers], dtype=np.float64)
    marker_bodies = [str(m.getParentFrame().findBaseFrame().getName()) for m in markers]
    coord_defaults = np.array([float(c.getValue(state)) for c in coords], dtype=np.float64)

    metadata = {
        "opensim_version": str(osim.GetVersionAndDate()),
        "python_executable": sys.executable,
        "model_name": str(model.getName()),
        "length_units": str(model.get_length_units()),
        "gravity_m_s2": [float(x) for x in model.getGravity().to_numpy().tolist()],
        "geometry_dir": str(geom_dir),
        "meshes": meshes,
    }
    Path(out_json).write_text(json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    np.savez(
        out_npz,
        body_names=np.array([b.getName() for b in bodies]),
        body_positions=body_positions,
        body_rotations=body_rotations,
        joint_center_names=np.array([j.getName() for j in joints]),
        joint_center_positions=joint_centers,
        joint_parent_positions=joint_parents,
        marker_names=np.array([m.getName() for m in markers]),
        marker_bodies=np.array(marker_bodies),
        predicted_markers=marker_positions,
        coordinate_names=np.array([c.getName() for c in coords]),
        coordinate_values=coord_defaults,
    )


if __name__ == "__main__":
    run(*sys.argv[1:5])
