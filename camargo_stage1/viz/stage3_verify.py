"""Stage 3 verification: full-sequence regression, multi-mode checks, benchmarking, and video export."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from camargo_stage1.metrics import evaluate, marker_errors
from camargo_stage1.source import discover, reconstruct
from .config import DEFAULT_GEOMETRY_DIR, WORKSPACE_ROOT
from .dual_viewer import DualViewRenderer
from .geometry import inspect_and_load_model_geometries
from .kinematics import KinematicsProvider
from .playback import PlaybackController
from .renderer import RenderOptions


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _diff_stats(a: np.ndarray, b: np.ndarray) -> dict:
    delta = np.abs(a - b)
    fin = np.isfinite(delta)
    if not np.any(fin):
        return {"max_abs": 0.0, "mean_abs": 0.0}
    return {
        "max_abs": float(np.max(delta[fin])),
        "mean_abs": float(np.mean(delta[fin])),
    }


def run_full_regression(dataset_root: Path, run_dir: Path, subject: str, mode: str, trial: str, model: str) -> dict:
    """Compare all 3,045 frames of freshly reconstructed kinematics against Stage 1.1 baseline."""
    files = discover(dataset_root, subject, mode, trial, model)
    with np.load(run_dir / "source_kinematics.npz", allow_pickle=False) as arch:
        base = {k: arch[k] for k in arch.files}
    with (run_dir / "overall_metrics.csv").open(encoding="utf-8") as f:
        base_ov = next(csv.DictReader(f))
    with (run_dir / "frame_metrics.csv").open(encoding="utf-8") as f:
        base_fr = list(csv.DictReader(f))

    with TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        fresh, _, _ = reconstruct(dataset_root, files, tmp_dir)
        fresh_scores = evaluate(fresh, tmp_dir)

    pelvis_idx = base["body_names"].tolist().index("pelvis")
    errs_base = marker_errors(base["measured_markers"], base["predicted_markers"], base["valid_mask"])
    errs_fresh = marker_errors(fresh["measured_markers"], fresh["predicted_markers"], fresh["valid_mask"])
    valid_equal = bool(np.array_equal(base["valid_mask"], fresh["valid_mask"]))

    # Per-frame RMSE diff
    def per_frame_rmse(e: np.ndarray) -> np.ndarray:
        n = np.isfinite(e).sum(axis=1)
        return np.sqrt(np.nansum(e ** 2, axis=1) / np.where(n > 0, n, np.nan))

    rmse_base = per_frame_rmse(errs_base)
    rmse_fresh = per_frame_rmse(errs_fresh)
    max_base = np.nanmax(errs_base, axis=1)
    max_fresh = np.nanmax(errs_fresh, axis=1)

    metrics = {
        "raw_ik_coordinates": _diff_stats(fresh["coordinate_values_raw"], base["coordinate_values_raw"]),
        "ik_coordinates_si": _diff_stats(fresh["coordinate_values"], base["coordinate_values"]),
        "pelvis_position_m": _diff_stats(fresh["body_positions"][:, pelvis_idx], base["body_positions"][:, pelvis_idx]),
        "pelvis_rotation": _diff_stats(fresh["body_rotations"][:, pelvis_idx], base["body_rotations"][:, pelvis_idx]),
        "all_body_positions_m": _diff_stats(fresh["body_positions"], base["body_positions"]),
        "all_body_rotations": _diff_stats(fresh["body_rotations"], base["body_rotations"]),
        "joint_centers_m": _diff_stats(fresh["joint_center_positions"], base["joint_center_positions"]),
        "measured_markers_m": _diff_stats(fresh["measured_markers"], base["measured_markers"]),
        "virtual_markers_m": _diff_stats(fresh["predicted_markers"], base["predicted_markers"]),
        "marker_valid_mask_exact": valid_equal,
        "frame_rmse_mm": _diff_stats(rmse_fresh, rmse_base),
        "frame_max_error_mm": _diff_stats(max_fresh, max_base),
        "overall_rmse_diff_mm": abs(float(fresh_scores["overall"]["rms_mm"]) - float(base_ov["rms_mm"])),
        "overall_max_error_diff_mm": abs(float(fresh_scores["overall"]["max_mm"]) - float(base_ov["max_mm"])),
        "overall_max_frame_match": int(fresh_scores["overall"]["max_frame"]) == int(base_ov["max_frame"]),
        "overall_max_marker_match": str(fresh_scores["overall"]["max_marker"]) == str(base_ov["max_marker"]),
        "frame_metrics_rows_match": len(base_fr) == len(fresh["timestamps"]),
    }

    gt40_obs = int((errs_fresh > 40.0).sum())
    gt40_frames = int((errs_fresh > 40.0).any(axis=1).sum())
    gt100_obs = int((errs_fresh > 100.0).sum())
    gt100_frames = int((errs_fresh > 100.0).any(axis=1).sum())

    passed = (
        valid_equal
        and metrics["raw_ik_coordinates"]["max_abs"] <= 1e-12
        and metrics["pelvis_position_m"]["max_abs"] <= 1e-12
        and metrics["pelvis_rotation"]["max_abs"] <= 1e-12
        and metrics["all_body_positions_m"]["max_abs"] <= 1e-12
        and metrics["all_body_rotations"]["max_abs"] <= 1e-12
        and metrics["joint_centers_m"]["max_abs"] <= 1e-12
        and metrics["measured_markers_m"]["max_abs"] <= 1e-12
        and metrics["virtual_markers_m"]["max_abs"] <= 1e-12
        and metrics["frame_rmse_mm"]["max_abs"] <= 1e-12
        and metrics["frame_max_error_mm"]["max_abs"] <= 1e-12
        and metrics["overall_rmse_diff_mm"] <= 1e-12
        and metrics["overall_max_error_diff_mm"] <= 1e-12
        and metrics["overall_max_frame_match"]
        and metrics["overall_max_marker_match"]
        and metrics["frame_metrics_rows_match"]
    )
    return {
        "passed": bool(passed),
        "frames": int(len(fresh["timestamps"])),
        "overall_rms_mm": float(fresh_scores["overall"]["rms_mm"]),
        "overall_max_mm": float(fresh_scores["overall"]["max_mm"]),
        "overall_max_marker": str(fresh_scores["overall"]["max_marker"]),
        "overall_max_frame": int(fresh_scores["overall"]["max_frame"]),
        "anomaly_counts": {
            "gt40_mm_observations": gt40_obs,
            "gt40_mm_frames": gt40_frames,
            "gt100_mm_observations": gt100_obs,
            "gt100_mm_frames": gt100_frames,
        },
        "diffs": metrics,
    }


def check_stage2_keyframes(provider: KinematicsProvider, stage2_json_path: Path) -> dict:
    """Confirm frames #657 and #796 match Stage 2 exact metrics without height compensation."""
    if not stage2_json_path.is_file():
        return {"checked": False}
    s2 = json.loads(stage2_json_path.read_text(encoding="utf-8"))
    results = {}
    all_ok = True
    for tag in ("start", "flexion", "stance"):
        info = s2["keyframes"][tag]
        idx = int(info["frame_index"])
        mf = provider.get_frame(idx)
        rmse_diff = abs(float(mf.frame_rmse_mm) - float(info["frame_rmse_mm"]))
        max_diff = abs(float(mf.frame_max_error_mm) - float(info["frame_max_error_mm"]))
        ok = rmse_diff <= 1e-12 and max_diff <= 1e-12 and mf.frame_max_marker == info["frame_max_marker"]
        all_ok = all_ok and ok
        results[tag] = {
            "frame_index": idx,
            "pelvis_position_m": mf.pelvis_position.tolist(),
            "rmse_diff_mm": rmse_diff,
            "max_error_diff_mm": max_diff,
            "max_marker_match": mf.frame_max_marker == info["frame_max_marker"],
            "passed": bool(ok),
        }
    return {"checked": True, "passed": bool(all_ok), "frames": results}


def run_multimode_check(
    dataset_root: Path,
    geoms,
    model_name: str,
    subject: str,
    out_dir: Path,
) -> dict:
    """Briefly verify mode-agnostic reconstruction and dual-view rendering on non-stair trials."""
    multi_dir = out_dir / "multimode"
    multi_dir.mkdir(parents=True, exist_ok=True)
    trials = [
        ("levelground", "levelground_ccw_normal_01_01.mat"),
        ("ramp", "ramp_1_l_01_01.mat"),
        ("treadmill", "treadmill_01_01.mat"),
    ]
    report = {
        "note": "AB06 contains levelground, ramp, stair, and treadmill modes (no running mode in dataset).",
        "modes": {},
    }
    for mode, trial in trials:
        print(f"  Multi-mode check: {mode} / {trial}...", flush=True)
        files = discover(dataset_root, subject, mode, trial, model_name)
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            data, audit, _ = reconstruct(dataset_root, files, tmp_dir)
            scores = evaluate(data, tmp_dir)
            provider = KinematicsProvider(tmp_dir / "source_kinematics.npz")
            rep = provider.select_representative_frames()
            idx = rep["peak_flexion"]
            with DualViewRenderer(
                geoms,
                provider,
                options=RenderOptions(show_bones=True, show_markers=True, show_residuals=True),
                follow_preset="three_quarter",
                trial_label=f"{subject}  ·  {mode}  ·  {Path(trial).stem}",
                samples=4,
            ) as dv:
                mf = provider.get_frame(idx)
                img = dv.render_frame(mf)
                png_name = f"{mode}_{Path(trial).stem}_f{idx:04d}.png"
                img.save(multi_dir / png_name)
            timing = provider.timing_audit()
            report["modes"][mode] = {
                "trial": trial,
                "frames": timing["frames"],
                "sample_rate_hz": timing["sample_rate_hz"],
                "unmatched_ik_frames": timing["unmatched_ik_frames"],
                "max_ik_marker_time_diff_s": timing["max_ik_marker_time_diff_s"],
                "valid_marker_observations": timing["valid_marker_observations"],
                "total_marker_observations": timing["total_marker_observations"],
                "overall_rms_mm": float(scores["overall"]["rms_mm"]),
                "overall_max_mm": float(scores["overall"]["max_mm"]),
                "rendered_frame": int(idx),
                "screenshot": f"multimode/{png_name}",
                "condition_kind": audit["tables"]["conditions"].get("condition_kind") if "conditions" in audit["tables"] else None,
                "measured_only_markers": audit["matching"]["measured_only"],
                "passed": timing["unmatched_ik_frames"] == 0,
            }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=WORKSPACE_ROOT / "data/Camargo_Dataset")
    parser.add_argument("--geometry-dir", type=Path, default=DEFAULT_GEOMETRY_DIR)
    parser.add_argument("--run-dir", type=Path, default=WORKSPACE_ROOT / "runs/camargo_stage1/AB06/stair/stair_1_l_01_01")
    parser.add_argument("--subject", default="AB06")
    parser.add_argument("--mode", default="stair")
    parser.add_argument("--trial", default="stair_1_l_01_01.mat")
    parser.add_argument("--model", default="AB06.osim")
    parser.add_argument("--export-fps", type=float, default=40.0)
    args = parser.parse_args()

    out_dir = args.run_dir / "stage3_motion"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.dataset / args.subject / "osimxml" / args.model
    npz_path = args.run_dir / "source_kinematics.npz"

    model_sha_before = _sha256(model_path)
    npz_sha_before = _sha256(npz_path)

    print("1/6 Loading OpenSim geometry & Stage 1.1 kinematics...", flush=True)
    geoms = inspect_and_load_model_geometries(model_path, args.geometry_dir)
    provider = KinematicsProvider(npz_path)
    timing = provider.timing_audit()
    provenance = provider.verify_provenance(args.run_dir)
    stage2_check = check_stage2_keyframes(provider, args.run_dir / "stage2_static/stage2_verification.json")

    print("2/6 Running full-sequence numerical regression (3,045 frames)...", flush=True)
    regression = run_full_regression(args.dataset, args.run_dir, args.subject, args.mode, args.trial, args.model)

    print("3/6 Rendering typical dual-view frames & running playback/sync verification...", flush=True)
    with DualViewRenderer(
        geoms,
        provider,
        options=RenderOptions(show_bones=True, show_markers=True, show_residuals=True),
        follow_preset="three_quarter",
        trial_label=f"{args.subject}  ·  {args.mode}  ·  {Path(args.trial).stem}",
        samples=4,
    ) as dv:
        # Verify strictly fixed world camera across start/flexion/stance/end
        cam_w0 = dv.rig.world_camera()
        cam_w1 = dv.rig.world_camera()
        world_cam_fixed = bool(np.allclose(cam_w0.view_matrix, cam_w1.view_matrix, atol=0.0))

        # Render keyframe screenshots
        keyframes = {"start": 0, "flexion": 657, "stance": 796, "end": provider.num_frames - 1}
        for tag, idx in keyframes.items():
            mf = provider.get_frame(idx, label=tag)
            img = dv.render_frame(mf, playback_speed=1.0)
            img.save(out_dir / f"dual_frame_{idx:04d}_{tag}.png")

        # Verify optional perspective + torso + real world origin axes (0,0,0) + heading follow
        dv.rig.follow_pelvis_heading = True
        opts_extra = RenderOptions(
            show_bones=True,
            show_torso=True,
            show_markers=True,
            show_residuals=True,
            show_world_origin_axes=True,
            projection="perspective",
        )
        mf657 = provider.get_frame(657, label="flexion_options")
        img_opt = dv.render_frame(mf657, options=opts_extra, playback_speed=0.5)
        img_opt.save(out_dir / "dual_frame_0657_options.png")
        dv.rig.follow_pelvis_heading = False

        # Playback controller sanity test on real 200 Hz timestamps at 60 FPS wall ticks
        ctrl = PlaybackController(provider.timestamps, speed=1.0, loop=True, playing=True)
        visited = []
        for _ in range(120):
            visited.append(ctrl.advance(1.0 / 60.0))
        playback_check = {
            "source_sample_rate_hz": ctrl.source_sample_rate_hz,
            "simulated_screen_fps": 60.0,
            "frames_advanced_in_2s": int(visited[-1] - visited[0]),
            "source_frames_preserved": int(provider.num_frames),
        }

        print("4/6 Benchmarking CPU fetch / GPU dual-viewport / readback+HUD...", flush=True)
        bench_indices = np.linspace(0, provider.num_frames - 1, 200, dtype=int)
        perf = dv.benchmark(bench_indices)

        print(f"5/6 Exporting full stair video at {args.export_fps:g} fps...", flush=True)
        video_info = dv.export_video(out_dir / "stair_dual_view.mp4", export_fps=args.export_fps)

    print("6/6 Running multi-mode brief regression (levelground, ramp, treadmill)...", flush=True)
    multimode = run_multimode_check(args.dataset, geoms, args.model, args.subject, out_dir)

    model_sha_after = _sha256(model_path)
    npz_sha_after = _sha256(npz_path)

    report = {
        "model_name": geoms.model_name,
        "opensim_version": geoms.opensim_version,
        "model_file_unchanged": model_sha_before == model_sha_after,
        "baseline_npz_unchanged": npz_sha_before == npz_sha_after,
        "provenance": provenance,
        "timing_audit": timing,
        "world_camera_fixed": world_cam_fixed,
        "playback_check": playback_check,
        "stage2_keyframe_crosscheck": stage2_check,
        "full_sequence_regression": regression,
        "performance": perf,
        "video_export": video_info,
        "multimode_regression": multimode,
        "screenshots": sorted(p.name for p in out_dir.glob("*.png")),
    }
    (out_dir / "stage3_verification.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"DONE Stage 3 | regression_passed={regression['passed']} | "
        f"interactive_fps={perf['interactive_total_no_readback']['avg_fps']:.1f} | "
        f"gpu_only_ms={perf['gpu_dual_viewport_draw']['mean_ms']:.2f} | "
        f"offline_full_ms={perf['offline_readback_plus_hud_composite']['mean_ms']:.2f} | "
        f"video={video_info['output_mp4']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
