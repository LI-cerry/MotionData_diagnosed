"""Stage 2 static rendering verification and numerical consistency audit."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from camargo_stage1.metrics import evaluate, marker_errors
from camargo_stage1.source import discover, reconstruct
from .config import (
    BACKGROUND_HEX,
    BONE_HEX,
    DEFAULT_GEOMETRY_DIR,
    MARKER_COLORS_HEX,
    RESIDUAL_HIGHLIGHT_HEX,
    WORKSPACE_ROOT,
)
from .geometry import inspect_and_load_model_geometries
from .kinematics import KinematicsProvider, frame_state_from_default
from .renderer import RenderOptions, StaticBoneRenderer


def _load_font(size: int, bold: bool = False):
    candidates = (
        ["DejaVuSans-Bold.ttf", "NotoSansCJK-Bold.ttc"]
        if bold
        else ["DejaVuSans.ttf", "NotoSansCJK-Regular.ttc"]
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _compose_panel(
    panels: list[tuple[str, Image.Image]],
    title: str,
    subtitle: str,
    legend: str | None = None,
) -> Image.Image:
    pad = 16
    header_h = 74 if legend is None else 96
    label_h = 28
    w = max(img.width for _, img in panels)
    h = max(img.height for _, img in panels)
    total_w = len(panels) * w + (len(panels) + 1) * pad
    total_h = header_h + h + label_h + pad

    canvas = Image.new("RGB", (total_w, total_h), "#FFFFFF")
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(22, bold=True)
    f_sub = _load_font(14, bold=False)
    f_lbl = _load_font(15, bold=True)

    draw.text((pad, 14), title, fill="#1E293B", font=f_title)
    draw.text((pad, 44), subtitle, fill="#52606D", font=f_sub)
    if legend:
        draw.text((pad, 68), legend, fill="#475569", font=f_sub)

    for i, (label, img) in enumerate(panels):
        x = pad + i * (w + pad)
        y = header_h
        draw.rectangle((x - 1, y - 1, x + w, y + h), outline="#DCE3EA", width=1)
        canvas.paste(img, (x, y))
        draw.text((x + w // 2, y + h + 14), label, fill="#334155", font=f_lbl, anchor="mm")
    return canvas


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_numerical_consistency(dataset_root: Path, run_dir: Path, subject: str, mode: str, trial: str, model: str) -> dict:
    """Re-run existing Stage 1.1 reconstruction in a temp folder and compare every array & metric."""
    baseline_npz = run_dir / "source_kinematics.npz"
    baseline_overall = run_dir / "overall_metrics.csv"
    baseline_frame = run_dir / "frame_metrics.csv"

    files = discover(dataset_root, subject, mode, trial, model)
    with np.load(baseline_npz, allow_pickle=False) as b_arch:
        baseline = {k: b_arch[k] for k in b_arch.files}
    with baseline_overall.open(encoding="utf-8") as f:
        base_ov = next(csv.DictReader(f))
    with baseline_frame.open(encoding="utf-8") as f:
        base_fr = list(csv.DictReader(f))

    with TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        fresh, _, _ = reconstruct(dataset_root, files, tmp_dir)
        fresh_scores = evaluate(fresh, tmp_dir)

    pelvis_idx = baseline["body_names"].tolist().index("pelvis")
    diffs = {
        "pelvis_position_max_abs_m": float(np.max(np.abs(fresh["body_positions"][:, pelvis_idx] - baseline["body_positions"][:, pelvis_idx]))),
        "pelvis_rotation_max_abs": float(np.max(np.abs(fresh["body_rotations"][:, pelvis_idx] - baseline["body_rotations"][:, pelvis_idx]))),
        "all_body_positions_max_abs_m": float(np.max(np.abs(fresh["body_positions"] - baseline["body_positions"]))),
        "all_body_rotations_max_abs": float(np.max(np.abs(fresh["body_rotations"] - baseline["body_rotations"]))),
        "joint_centers_max_abs_m": float(np.max(np.abs(fresh["joint_center_positions"] - baseline["joint_center_positions"]))),
        "measured_markers_max_abs_m": float(np.max(np.abs(fresh["measured_markers"] - baseline["measured_markers"]))),
        "predicted_markers_max_abs_m": float(np.max(np.abs(fresh["predicted_markers"] - baseline["predicted_markers"]))),
        "overall_rmse_diff_mm": abs(float(fresh_scores["overall"]["rms_mm"]) - float(base_ov["rms_mm"])),
        "overall_max_error_diff_mm": abs(float(fresh_scores["overall"]["max_mm"]) - float(base_ov["max_mm"])),
        "overall_max_frame_match": int(fresh_scores["overall"]["max_frame"]) == int(base_ov["max_frame"]),
        "overall_max_marker_match": str(fresh_scores["overall"]["max_marker"]) == str(base_ov["max_marker"]),
        "frame_metrics_row_count_match": len(base_fr) == len(fresh["timestamps"]),
    }

    # Verify Viz KinematicsProvider exact match on errors
    errs_fresh = marker_errors(fresh["measured_markers"], fresh["predicted_markers"], fresh["valid_mask"])
    errs_base = marker_errors(baseline["measured_markers"], baseline["predicted_markers"], baseline["valid_mask"])
    diffs["marker_errors_matrix_max_abs_mm"] = float(np.nanmax(np.abs(errs_fresh - errs_base)))

    all_pass = (
        diffs["all_body_positions_max_abs_m"] <= 1e-12
        and diffs["all_body_rotations_max_abs"] <= 1e-12
        and diffs["joint_centers_max_abs_m"] <= 1e-12
        and diffs["measured_markers_max_abs_m"] <= 1e-12
        and diffs["predicted_markers_max_abs_m"] <= 1e-12
        and diffs["overall_rmse_diff_mm"] <= 1e-12
        and diffs["overall_max_error_diff_mm"] <= 1e-12
        and diffs["marker_errors_matrix_max_abs_mm"] <= 1e-12
        and diffs["overall_max_frame_match"]
        and diffs["overall_max_marker_match"]
        and diffs["frame_metrics_row_count_match"]
    )
    return {
        "passed": bool(all_pass),
        "baseline_overall_rms_mm": float(base_ov["rms_mm"]),
        "fresh_overall_rms_mm": float(fresh_scores["overall"]["rms_mm"]),
        "baseline_overall_max_mm": float(base_ov["max_mm"]),
        "fresh_overall_max_mm": float(fresh_scores["overall"]["max_mm"]),
        "baseline_overall_max_marker": str(base_ov["max_marker"]),
        "baseline_overall_max_frame": int(base_ov["max_frame"]),
        "max_abs_diffs": diffs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=WORKSPACE_ROOT / "data/Camargo_Dataset")
    parser.add_argument("--geometry-dir", type=Path, default=DEFAULT_GEOMETRY_DIR)
    parser.add_argument("--run-dir", type=Path, default=WORKSPACE_ROOT / "runs/camargo_stage1/AB06/stair/stair_1_l_01_01")
    parser.add_argument("--subject", default="AB06")
    parser.add_argument("--mode", default="stair")
    parser.add_argument("--trial", default="stair_1_l_01_01.mat")
    parser.add_argument("--model", default="AB06.osim")
    args = parser.parse_args()

    out_dir = args.run_dir / "stage2_static"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.dataset / args.subject / "osimxml" / args.model
    npz_path = args.run_dir / "source_kinematics.npz"

    model_sha_before = _sha256(model_path)
    npz_sha_before = _sha256(npz_path)

    print("Loading model geometries via OpenSim 4.6 API + VTP loader...", flush=True)
    geoms = inspect_and_load_model_geometries(model_path, args.geometry_dir)
    provider = KinematicsProvider(npz_path)
    kf = provider.select_stage2_keyframes()

    frames = {
        "default": frame_state_from_default(geoms.default_state, label="default"),
        "start": provider.get_frame(kf["start"], label="start"),
        "flexion": provider.get_frame(kf["flexion"], label="flexion"),
        "stance": provider.get_frame(kf["stance"], label="stance"),
    }

    qnames = list(provider.coord_names)
    qdeg = np.rad2deg(provider.raw_array("coordinate_values"))
    keyframe_summary = {}
    for tag, st in frames.items():
        if st.frame_index is None:
            info = {"condition": st.condition_label, "frame_index": None, "timestamp_s": None}
        else:
            i = st.frame_index
            info = {
                "condition": st.condition_label,
                "frame_index": i,
                "timestamp_s": st.timestamp_s,
                "hip_flexion_r_deg": float(qdeg[i, qnames.index("hip_flexion_r")]),
                "knee_angle_r_deg": float(qdeg[i, qnames.index("knee_angle_r")]),
                "ankle_angle_r_deg": float(qdeg[i, qnames.index("ankle_angle_r")]),
                "hip_flexion_l_deg": float(qdeg[i, qnames.index("hip_flexion_l")]),
                "knee_angle_l_deg": float(qdeg[i, qnames.index("knee_angle_l")]),
                "ankle_angle_l_deg": float(qdeg[i, qnames.index("ankle_angle_l")]),
                "frame_rmse_mm": st.frame_rmse_mm,
                "frame_max_error_mm": st.frame_max_error_mm,
                "frame_max_marker": st.frame_max_marker,
            }
        keyframe_summary[tag] = info
        print(f"  Keyframe {tag:8s}: {info}", flush=True)

    print("Rendering Stage 2 static verification views via PyOpenGL 3.3 + GLFW...", flush=True)
    with StaticBoneRenderer(geoms, width=640, height=840, samples=4) as renderer:
        base_opts = RenderOptions(show_bones=True, show_torso=False, bone_opacity=1.0, show_skeleton=False, show_markers=False, show_residuals=False)
        torso_opts = RenderOptions(show_bones=True, show_torso=True, bone_opacity=1.0, show_skeleton=False, show_markers=False, show_residuals=False)
        skel_only_opts = RenderOptions(show_bones=False, show_torso=False, show_skeleton=True, show_markers=False, show_residuals=False)
        translucent_opts = RenderOptions(show_bones=True, show_torso=False, bone_opacity=0.45, show_skeleton=True, show_markers=False, show_residuals=False)
        overlay_opts = RenderOptions(show_bones=True, show_torso=False, bone_opacity=1.0, show_skeleton=False, show_markers=True, show_residuals=True)

        # 1. Default state views (lower limbs default)
        img = _compose_panel(
            [
                ("Front", renderer.render(frames["default"], "front", base_opts)),
                ("Lateral (Right)", renderer.render(frames["default"], "side", base_opts)),
                ("3/4 View", renderer.render(frames["default"], "three_quarter", base_opts)),
            ],
            "AB06.osim  |  OpenSim Default State (Lower Limbs)",
            f"Background {BACKGROUND_HEX}  |  Bone {BONE_HEX}  |  Torso layer hidden by default  |  Ortho projection",
        )
        img.save(out_dir / "default_views.png")

        # 1b. Optional torso layer verification
        img = _compose_panel(
            [
                ("Front (Torso ON)", renderer.render(frames["default"], "front", torso_opts)),
                ("Lateral (Torso ON)", renderer.render(frames["default"], "side", torso_opts)),
                ("3/4 View (Torso ON)", renderer.render(frames["default"], "three_quarter", torso_opts)),
            ],
            "AB06.osim  |  OpenSim Default State (Optional Torso Layer Enabled)",
            "Verifies hat_spine.vtp, hat_jaw.vtp, hat_skull.vtp, hat_ribs.vtp attachment & scaling",
        )
        img.save(out_dir / "default_with_torso.png")

        # 2. Motion keyframes: start, flexion, stance
        for tag, fname in [
            ("start", f"frame_{kf['start']:04d}_start_views.png"),
            ("flexion", f"frame_{kf['flexion']:04d}_flexion_views.png"),
            ("stance", f"frame_{kf['stance']:04d}_stance_views.png"),
        ]:
            st = frames[tag]
            info = keyframe_summary[tag]
            sub = (
                f"Frame #{st.frame_index}  |  Header {st.timestamp_s:.3f} s  |  Condition: {st.condition_label}  |  "
                f"Hip R/L: {info['hip_flexion_r_deg']:+.1f}/{info['hip_flexion_l_deg']:+.1f} deg  |  "
                f"Knee R/L: {info['knee_angle_r_deg']:+.1f}/{info['knee_angle_l_deg']:+.1f} deg"
            )
            img = _compose_panel(
                [
                    ("Front", renderer.render(st, "front", base_opts)),
                    ("Lateral (Right)", renderer.render(st, "side", base_opts)),
                    ("3/4 View", renderer.render(st, "three_quarter", base_opts)),
                ],
                f"AB06 Stair Trial  |  {tag.capitalize()} Frame",
                sub,
            )
            img.save(out_dir / fname)

        # 3. Stick skeleton vs Bone Mesh vs Translucent Mesh + Skeleton overlay (flexion & stance)
        flex_st = frames["flexion"]
        bounds_flex = renderer.visible_bounds(flex_st, base_opts)
        img_flex_cmp = _compose_panel(
            [
                ("Original Skeleton", renderer.render(flex_st, "side", skel_only_opts, focus_bounds=bounds_flex)),
                ("Anatomical Mesh", renderer.render(flex_st, "side", base_opts, focus_bounds=bounds_flex)),
                ("Mesh (45%) + Skeleton", renderer.render(flex_st, "side", translucent_opts, focus_bounds=bounds_flex)),
            ],
            f"Skeleton vs Bone Mesh Alignment  |  Flexion Frame #{flex_st.frame_index} (Lateral)",
            "Same OpenSim body transforms and joint centers — verifies CustomJoint knee spline tracking",
        )
        stance_st = frames["stance"]
        bounds_stance = renderer.visible_bounds(stance_st, base_opts)
        img_stance_cmp = _compose_panel(
            [
                ("Original Skeleton", renderer.render(stance_st, "three_quarter", skel_only_opts, focus_bounds=bounds_stance)),
                ("Anatomical Mesh", renderer.render(stance_st, "three_quarter", base_opts, focus_bounds=bounds_stance)),
                ("Mesh (45%) + Skeleton", renderer.render(stance_st, "three_quarter", translucent_opts, focus_bounds=bounds_stance)),
            ],
            f"Skeleton vs Bone Mesh Alignment  |  Stance Frame #{stance_st.frame_index} (3/4 View)",
            "Same OpenSim body transforms and joint centers — no artificial bone offsets",
        )
        cmp_combined = Image.new("RGB", (max(img_flex_cmp.width, img_stance_cmp.width), img_flex_cmp.height + img_stance_cmp.height + 16), "#FFFFFF")
        cmp_combined.paste(img_flex_cmp, (0, 0))
        cmp_combined.paste(img_stance_cmp, (0, img_flex_cmp.height + 16))
        cmp_combined.save(out_dir / "compare_skeleton_vs_mesh.png")

        # 4. Bone Mesh + Measured (solid 5mm) & Virtual (hollow 7mm) Markers + Residual lines
        legend_txt = (
            f"Measured: solid 5 mm sphere  |  Virtual: hollow 7 mm rings  |  "
            f"Left {MARKER_COLORS_HEX['L']}  |  Right {MARKER_COLORS_HEX['R']}  |  "
            f"High error (>40 mm) {RESIDUAL_HIGHLIGHT_HEX}"
        )
        rows = []
        for tag in ("start", "flexion", "stance"):
            st = frames[tag]
            sub = (
                f"Frame #{st.frame_index} ({st.timestamp_s:.3f} s, {st.condition_label})  |  "
                f"RMSE: {st.frame_rmse_mm:.2f} mm  |  Max: {st.frame_max_error_mm:.2f} mm ({st.frame_max_marker})"
            )
            row_img = _compose_panel(
                [
                    ("Front", renderer.render(st, "front", overlay_opts)),
                    ("Lateral (Right)", renderer.render(st, "side", overlay_opts)),
                    ("3/4 View", renderer.render(st, "three_quarter", overlay_opts)),
                ],
                f"Bone Mesh + Marker Overlay  |  {tag.capitalize()} Frame",
                sub,
                legend=legend_txt,
            )
            rows.append(row_img)
        ov_combined = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows) + 16 * (len(rows) - 1)), "#FFFFFF")
        y_off = 0
        for r in rows:
            ov_combined.paste(r, (0, y_off))
            y_off += r.height + 16
        ov_combined.save(out_dir / "overlay_bones_markers.png")

        # 5. Also save a dedicated knee/foot close-up overlay on the flexion frame
        jc = flex_st.joint_centers
        knee_r = jc["knee_r"]
        close_lo = knee_r - np.array([0.24, 0.36, 0.20])
        close_hi = knee_r + np.array([0.24, 0.28, 0.20])
        img_close = _compose_panel(
            [
                ("Knee-Ankle (Opaque)", renderer.render(flex_st, "side", overlay_opts, focus_bounds=(close_lo, close_hi))),
                ("Knee-Ankle (45% + Skel)", renderer.render(flex_st, "side", RenderOptions(show_bones=True, bone_opacity=0.45, show_skeleton=True, show_markers=True, show_residuals=True), focus_bounds=(close_lo, close_hi))),
                ("Foot & Ankle (3/4)", renderer.render(flex_st, "three_quarter", overlay_opts, focus_bounds=(jc["ankle_r"] - np.array([0.16, 0.14, 0.16]), jc["ankle_r"] + np.array([0.22, 0.18, 0.16])))),
            ],
            f"Close-Up Anatomical & Marker Verification  |  Flexion Frame #{flex_st.frame_index}",
            "Unmodified marker coordinates relative to bone surfaces (skin-offset distance is physically expected)",
            legend=legend_txt,
        )
        img_close.save(out_dir / "closeup_flexion_markers.png")

    print("Verifying numerical consistency against Stage 1.1 baseline...", flush=True)
    consistency = verify_numerical_consistency(args.dataset, args.run_dir, args.subject, args.mode, args.trial, args.model)
    model_sha_after = _sha256(model_path)
    npz_sha_after = _sha256(npz_path)

    report = {
        "model_name": geoms.model_name,
        "opensim_version": geoms.opensim_version,
        "geometry_dir": str(geoms.geometry_dir),
        "loaded_mesh_count": len(geoms.assets),
        "excluded_hidden_meshes": [e["mesh_file"] for e in geoms.excluded_hidden],
        "max_transform_chain_err_m": geoms.max_transform_chain_err_m,
        "max_vertex_world_err_m": geoms.max_vertex_world_err_m,
        "max_osim_bounds_err_m": geoms.max_osim_bounds_err_m,
        "model_file_unchanged": model_sha_before == model_sha_after,
        "baseline_npz_unchanged": npz_sha_before == npz_sha_after,
        "keyframes": keyframe_summary,
        "bone_local_bounds_m": [
            {
                "name": a.name,
                "body": a.base_body,
                "mesh_file": a.mesh_file,
                "is_torso": a.is_torso,
                "scale_factors": a.scale_factors.tolist(),
                "n_vertices": int(len(a.vertices_body)),
                "n_triangles": int(len(a.faces)),
                "body_bounds_min_m": a.body_bounds_min_m.tolist(),
                "body_bounds_max_m": a.body_bounds_max_m.tolist(),
                "body_extents_m": (a.body_bounds_max_m - a.body_bounds_min_m).tolist(),
                "transform_chain_err_m": a.transform_chain_err_m,
                "osim_bounds_err_m": a.osim_bounds_err_m,
            }
            for a in geoms.assets
        ],
        "numerical_consistency": consistency,
        "outputs": sorted(p.name for p in out_dir.glob("*.png")),
    }
    (out_dir / "stage2_verification.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Stage 2 verification passed={consistency['passed']} | saved to {out_dir}")


if __name__ == "__main__":
    main()
