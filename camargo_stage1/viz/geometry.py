"""OpenSim VTP geometry loader, OpenSim API attachment parser, and transform verification.

Loads raw VTP files once, applies Mesh scale_factors and static frame attachment transform
(T_base_from_attach) exactly once in body-local coordinates, and cross-validates both geometry
topology and world transform chain against OpenSim 4.6 API outputs.
"""

from dataclasses import dataclass
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np

from camargo_stage1.fk import runtime as fk_runtime
from .config import DEFAULT_GEOMETRY_DIR, TORSO_BODIES


@dataclass(frozen=True)
class RawMesh:
    """Raw triangle mesh parsed from a VTP PolyData file (unscaled, local coordinates)."""

    vertices: np.ndarray  # [N, 3] float64
    faces: np.ndarray  # [F, 3] int32 (after fan triangulation)
    normals: np.ndarray  # [N, 3] float64 unit smooth vertex normals
    n_polys_raw: int
    face_arities: dict[str, int]
    has_file_normals: bool
    vtk_format: dict[str, str | None]


@dataclass(frozen=True)
class BoneMeshAsset:
    """Single anatomical mesh baked into its base Body local frame (scale + static attach applied once)."""

    name: str
    component_path: str
    mesh_file: str
    source_path: Path
    base_body: str
    attach_frame_path: str
    scale_factors: np.ndarray  # [3] float64
    local_translation_m: np.ndarray  # [3] float64 (t_base_from_attach)
    local_rotation: np.ndarray  # [3, 3] float64 (R_base_from_attach)
    default_attach_translation_m: np.ndarray  # [3] float64
    default_attach_rotation: np.ndarray  # [3, 3] float64
    default_base_translation_m: np.ndarray  # [3] float64
    default_base_rotation: np.ndarray  # [3, 3] float64
    visible_in_model: bool
    is_torso: bool
    raw_bounds_min_m: np.ndarray  # [3] float64
    raw_bounds_max_m: np.ndarray  # [3] float64
    body_bounds_min_m: np.ndarray  # [3] float64
    body_bounds_max_m: np.ndarray  # [3] float64
    vertices_body: np.ndarray  # [N, 3] float32 (baked into base_body frame)
    normals_body: np.ndarray  # [N, 3] float32 (baked into base_body frame, normalized)
    faces: np.ndarray  # [F, 3] int32
    transform_chain_err_m: float
    vertex_world_err_m: float
    osim_vertex_count_match: bool
    osim_face_count_match: bool
    osim_bounds_err_m: float


@dataclass(frozen=True)
class LoadedModelGeometries:
    """All loaded anatomical meshes plus metadata and OpenSim default state."""

    model_name: str
    opensim_version: str
    geometry_dir: Path
    assets: tuple[BoneMeshAsset, ...]
    excluded_hidden: tuple[dict, ...]
    default_state: dict[str, np.ndarray]
    max_transform_chain_err_m: float
    max_vertex_world_err_m: float
    max_osim_bounds_err_m: float


def compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute area-weighted smooth vertex normals from triangle geometry."""
    normals = np.zeros_like(vertices, dtype=np.float64)
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)  # magnitude = 2 * triangle area
    np.add.at(normals, faces[:, 0], face_normals)
    np.add.at(normals, faces[:, 1], face_normals)
    np.add.at(normals, faces[:, 2], face_normals)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    safe = np.where(lengths > 1e-12, lengths, 1.0)
    normals = normals / safe
    # Fallback for any degenerate isolated vertex
    bad = lengths[:, 0] <= 1e-12
    if np.any(bad):
        normals[bad] = np.array([0.0, 1.0, 0.0])
    return normals


def load_vtp(path: Path) -> RawMesh:
    """Parse an ASCII XML VTK PolyData (.vtp) file into a triangulated RawMesh.

    Explicitly rejects binary, appended, or compressed encodings instead of guessing.
    """
    raw_bytes = path.read_bytes()
    if not raw_bytes:
        raise ValueError(f"Empty VTP file: {path}")
    head = raw_bytes[:512].decode("utf-8", errors="ignore").lower()
    if "<html" in head or "<!doctype html" in head:
        raise ValueError(f"Invalid VTP (HTML document detected): {path}")
    if "git-lfs.github.com" in head or head.startswith("version https://git-lfs"):
        raise ValueError(f"Invalid VTP (Git LFS pointer detected): {path}")

    root = ET.fromstring(raw_bytes)
    if root.tag != "VTKFile" or root.attrib.get("type") != "PolyData":
        raise ValueError(f"Expected <VTKFile type='PolyData'> in {path}, got {root.tag} {root.attrib}")

    poly = root.find("PolyData")
    pieces = poly.findall("Piece") if poly is not None else []
    if len(pieces) != 1:
        raise ValueError(f"Expected exactly 1 Piece in {path}, found {len(pieces)}")
    piece = pieces[0]
    n_points = int(piece.attrib.get("NumberOfPoints", 0))
    n_polys = int(piece.attrib.get("NumberOfPolys", 0))
    n_strips = int(piece.attrib.get("NumberOfStrips", 0))
    if n_strips != 0:
        raise ValueError(f"Unsupported TriangleStrips ({n_strips}) in {path}")
    if n_points <= 0 or n_polys <= 0:
        raise ValueError(f"Expected positive points/polys in {path}, got {n_points}/{n_polys}")

    pts_da = piece.find("Points/DataArray")
    if pts_da is None or pts_da.attrib.get("format") != "ascii":
        fmt = pts_da.attrib.get("format") if pts_da is not None else None
        raise ValueError(f"Unsupported Points encoding {fmt!r} in {path}; only ASCII is supported")
    ncomp = int(pts_da.attrib.get("NumberOfComponents", 3))
    if ncomp != 3:
        raise ValueError(f"Expected 3-component Points in {path}, got {ncomp}")
    pts_vals = np.fromstring(pts_da.text or "", sep=" ", dtype=np.float64)
    if pts_vals.size != n_points * 3:
        raise ValueError(f"Point count mismatch in {path}: expected {n_points * 3}, got {pts_vals.size}")
    vertices = pts_vals.reshape(n_points, 3)

    polys_node = piece.find("Polys")
    if polys_node is None:
        raise ValueError(f"Missing <Polys> element in {path}")
    conn_da = polys_node.find("DataArray[@Name='connectivity']")
    off_da = polys_node.find("DataArray[@Name='offsets']")
    if conn_da is None or off_da is None:
        raise ValueError(f"Missing connectivity/offsets DataArray in {path}")
    if conn_da.attrib.get("format") != "ascii" or off_da.attrib.get("format") != "ascii":
        raise ValueError(f"Unsupported Polys encoding in {path}; only ASCII is supported")

    conn = np.fromstring(conn_da.text or "", sep=" ", dtype=np.int64)
    offsets = np.fromstring(off_da.text or "", sep=" ", dtype=np.int64)
    if offsets.size != n_polys:
        raise ValueError(f"Offset count mismatch in {path}: expected {n_polys}, got {offsets.size}")
    if offsets[-1] != conn.size:
        raise ValueError(f"Connectivity length mismatch in {path}: last offset {offsets[-1]} != {conn.size}")
    if np.any(conn < 0) or np.any(conn >= n_points):
        raise ValueError(f"Out-of-range vertex index in {path}")

    triangles: list[tuple[int, int, int]] = []
    arities: dict[str, int] = {}
    prev = 0
    for end in offsets.tolist():
        k = end - prev
        if k < 3:
            raise ValueError(f"Degenerate polygon with {k} vertices in {path}")
        arities[str(k)] = arities.get(str(k), 0) + 1
        i0 = int(conn[prev])
        for j in range(1, k - 1):
            triangles.append((i0, int(conn[prev + j]), int(conn[prev + j + 1])))
        prev = end
    faces = np.asarray(triangles, dtype=np.int32)

    pd_norm = piece.find("PointData/DataArray[@Name='Normals']")
    has_file_normals = False
    if pd_norm is not None and pd_norm.attrib.get("format") == "ascii" and pd_norm.text:
        n_vals = np.fromstring(pd_norm.text, sep=" ", dtype=np.float64)
        if n_vals.size == n_points * 3:
            normals = n_vals.reshape(n_points, 3)
            lens = np.linalg.norm(normals, axis=1, keepdims=True)
            normals = normals / np.where(lens > 1e-12, lens, 1.0)
            has_file_normals = True
        else:
            normals = compute_vertex_normals(vertices, faces)
    else:
        normals = compute_vertex_normals(vertices, faces)

    return RawMesh(
        vertices=vertices,
        faces=faces,
        normals=normals,
        n_polys_raw=n_polys,
        face_arities=arities,
        has_file_normals=has_file_normals,
        vtk_format={
            "version": root.attrib.get("version"),
            "byte_order": root.attrib.get("byte_order"),
            "compressor": root.attrib.get("compressor"),
            "points_format": pts_da.attrib.get("format"),
            "polys_format": conn_da.attrib.get("format"),
        },
    )


def _as_homogeneous(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def _run_osim_geom_worker(
    model_path: Path,
    geometry_dir: Path,
    python: Path | None = None,
    module_paths: tuple[Path, ...] = (),
) -> tuple[dict, dict[str, np.ndarray]]:
    executable, paths = fk_runtime(python, module_paths)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
    if paths:
        env["PYTHONPATH"] = os.pathsep.join(str(Path(p).resolve()) for p in paths)
    worker = Path(__file__).with_name("_osim_geom_worker.py").resolve()
    with TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        model_copy = tmp_dir / "model.osim"
        shutil.copyfile(model_path, model_copy)
        out_json = tmp_dir / "geom_meta.json"
        out_npz = tmp_dir / "default_state.npz"
        proc = subprocess.run(
            [executable, "-B", str(worker), str(model_copy), str(geometry_dir), str(out_json), str(out_npz)],
            cwd=tmp_dir,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode:
            raise RuntimeError(
                f"OpenSim geometry worker failed (exit {proc.returncode}):\n{proc.stderr}\n{proc.stdout}"
            )
        meta = json.loads(out_json.read_text(encoding="utf-8"))
        with np.load(out_npz, allow_pickle=False) as archive:
            default_state = {k: archive[k] for k in archive.files}
        return meta, default_state


def _cache_key(model_path: Path, geometry_dir: Path) -> str:
    h = hashlib.sha256()
    h.update(model_path.read_bytes())
    h.update(str(geometry_dir.resolve()).encode("utf-8"))
    manifest = geometry_dir / "manifest.json"
    if manifest.is_file():
        h.update(manifest.read_bytes())
    return h.hexdigest()[:16]


def inspect_and_load_model_geometries(
    model_path: Path,
    geometry_dir: Path = DEFAULT_GEOMETRY_DIR,
    *,
    verify_manifest: bool = True,
    python: Path | None = None,
    module_paths: tuple[Path, ...] = (),
) -> LoadedModelGeometries:
    """Resolve OpenSim Mesh attachments via OpenSim 4.6 API and load all visible VTP meshes once.

    Refuses silent substitution when any visible mesh file is missing.
    Cross-validates vertex/face counts, bounds, and the full coordinate transform chain.
    """
    model_path = Path(model_path).resolve(strict=True)
    geometry_dir = Path(geometry_dir).resolve(strict=True)

    # Optional manifest SHA-256 verification
    manifest_hashes: dict[str, str] = {}
    manifest_path = geometry_dir / "manifest.json"
    if verify_manifest and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for item in manifest.get("files", []):
            manifest_hashes[item["filename"]] = item["sha256"]

    meta, default_state = _run_osim_geom_worker(model_path, geometry_dir, python, module_paths)

    assets: list[BoneMeshAsset] = []
    excluded: list[dict] = []
    max_chain_err = 0.0
    max_vert_err = 0.0
    max_bounds_err = 0.0

    for entry in meta["meshes"]:
        if not entry["visible"]:
            excluded.append(entry)
            continue

        filename = entry["mesh_file"]
        source_path = geometry_dir / filename
        if not source_path.is_file():
            raise FileNotFoundError(
                f"Missing required anatomical mesh {filename!r} in {geometry_dir}. "
                "Silent substitution is prohibited."
            )
        if filename in manifest_hashes:
            actual_sha = hashlib.sha256(source_path.read_bytes()).hexdigest()
            if actual_sha != manifest_hashes[filename]:
                raise ValueError(
                    f"SHA-256 mismatch for {filename}: expected {manifest_hashes[filename]}, got {actual_sha}"
                )

        raw = load_vtp(source_path)

        # Cross-validate against OpenSim Simbody PolygonalMesh
        osim_n_verts = int(entry["osim_num_vertices"])
        osim_n_faces = int(entry["osim_num_faces"])
        v_match = raw.vertices.shape[0] == osim_n_verts
        f_match = raw.n_polys_raw == osim_n_faces
        if not (v_match and f_match):
            raise ValueError(
                f"Mesh topology mismatch for {filename}: VTP loader=({raw.vertices.shape[0]}, {raw.n_polys_raw}) "
                f"vs OpenSim=({osim_n_verts}, {osim_n_faces})"
            )
        raw_min = raw.vertices.min(axis=0)
        raw_max = raw.vertices.max(axis=0)
        osim_min = np.asarray(entry["osim_bounds_min_m"], dtype=np.float64)
        osim_max = np.asarray(entry["osim_bounds_max_m"], dtype=np.float64)
        bounds_err = float(max(np.max(np.abs(raw_min - osim_min)), np.max(np.abs(raw_max - osim_max))))
        if bounds_err > 1e-6:
            raise ValueError(f"Bounds mismatch for {filename}: max abs diff {bounds_err:.3e} m")
        max_bounds_err = max(max_bounds_err, bounds_err)

        # Apply Mesh scale_factors and static frame attachment transform EXACTLY ONCE
        scale = np.asarray(entry["scale_factors"], dtype=np.float64)
        if np.any(scale <= 0) or not np.all(np.isfinite(scale)):
            raise ValueError(f"Invalid scale_factors for {entry['name']}: {scale}")
        t_local = np.asarray(entry["local_translation_m"], dtype=np.float64)
        R_local = np.asarray(entry["local_rotation"], dtype=np.float64)
        t_att_def = np.asarray(entry["default_attach_translation_m"], dtype=np.float64)
        R_att_def = np.asarray(entry["default_attach_rotation"], dtype=np.float64)
        t_base_def = np.asarray(entry["default_base_translation_m"], dtype=np.float64)
        R_base_def = np.asarray(entry["default_base_rotation"], dtype=np.float64)

        T_base_from_attach = _as_homogeneous(R_local, t_local)
        T_ground_from_base_def = _as_homogeneous(R_base_def, t_base_def)
        T_ground_from_attach_def = _as_homogeneous(R_att_def, t_att_def)

        # Verify transform chain equivalence: T_g_b @ T_b_a == T_g_a
        chain_err = float(np.max(np.abs((T_ground_from_base_def @ T_base_from_attach) - T_ground_from_attach_def)))
        if chain_err > 1e-12:
            raise ValueError(
                f"Transform chain mismatch for {entry['name']} on {entry['attach_frame_path']}: {chain_err:.3e}"
            )
        max_chain_err = max(max_chain_err, chain_err)

        # Bake scale + static local attachment into Base Body coordinates (ONCE)
        v_attach = raw.vertices * scale
        v_body = (R_local @ v_attach.T).T + t_local

        # Cross-verify world vertices on default pose: two independent paths must match
        v_world_via_body = (R_base_def @ v_body.T).T + t_base_def
        v_world_via_attach = (R_att_def @ v_attach.T).T + t_att_def
        vert_err = float(np.max(np.abs(v_world_via_body - v_world_via_attach)))
        if vert_err > 1e-12:
            raise ValueError(f"World vertex transform mismatch for {entry['name']}: {vert_err:.3e} m")
        max_vert_err = max(max_vert_err, vert_err)

        # Transform normals with inverse-transpose of (R_local @ diag(scale)) = R_local @ diag(1/scale)
        n_scaled = raw.normals / scale
        n_body = (R_local @ n_scaled.T).T
        n_len = np.linalg.norm(n_body, axis=1, keepdims=True)
        n_body = n_body / np.where(n_len > 1e-12, n_len, 1.0)

        body_min = v_body.min(axis=0)
        body_max = v_body.max(axis=0)
        base_body = entry["base_body"]

        assets.append(
            BoneMeshAsset(
                name=entry["name"],
                component_path=entry["component_path"],
                mesh_file=filename,
                source_path=source_path,
                base_body=base_body,
                attach_frame_path=entry["attach_frame_path"],
                scale_factors=scale,
                local_translation_m=t_local,
                local_rotation=R_local,
                default_attach_translation_m=t_att_def,
                default_attach_rotation=R_att_def,
                default_base_translation_m=t_base_def,
                default_base_rotation=R_base_def,
                visible_in_model=True,
                is_torso=base_body in TORSO_BODIES,
                raw_bounds_min_m=raw_min,
                raw_bounds_max_m=raw_max,
                body_bounds_min_m=body_min,
                body_bounds_max_m=body_max,
                vertices_body=v_body.astype(np.float32),
                normals_body=n_body.astype(np.float32),
                faces=raw.faces.astype(np.int32),
                transform_chain_err_m=chain_err,
                vertex_world_err_m=vert_err,
                osim_vertex_count_match=v_match,
                osim_face_count_match=f_match,
                osim_bounds_err_m=bounds_err,
            )
        )

    return LoadedModelGeometries(
        model_name=meta["model_name"],
        opensim_version=meta["opensim_version"],
        geometry_dir=geometry_dir,
        assets=tuple(assets),
        excluded_hidden=tuple(excluded),
        default_state=default_state,
        max_transform_chain_err_m=max_chain_err,
        max_vertex_world_err_m=max_vert_err,
        max_osim_bounds_err_m=max_bounds_err,
    )
