"""Stage 4.1 CLI runner: AB06 4-trial source motion quality audit & anomaly diagnosis."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from camargo_stage1.metrics import evaluate
from camargo_stage1.source import discover, reconstruct
from camargo_stage1.viz.config import DEFAULT_GEOMETRY_DIR, WORKSPACE_ROOT
from camargo_stage1.viz.geometry import inspect_and_load_model_geometries
from camargo_stage1.viz.renderer import StaticBoneRenderer
from .independent_fk import cross_validate_trial
from .plots import generate_cross_mode_summary, generate_trial_plots
from .quality import DIAGNOSTIC_THRESHOLDS_MM, analyze_trial, audit_video_time_mapping

TRIALS = (
    ("stair", "stair_1_l_01_01.mat"),
    ("levelground", "levelground_ccw_normal_01_01.mat"),
    ("ramp", "ramp_1_l_01_01.mat"),
    ("treadmill", "treadmill_01_01.mat"),
)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _ensure_stage1_cache(dataset_root: Path, runs_root: Path, subject: str, mode: str, trial: str, model: str) -> tuple[Path, dict]:
    folder = (runs_root / subject / mode / Path(trial).stem).resolve()
    files = discover(dataset_root, subject, mode, trial, model)
    npz_path = folder / "source_kinematics.npz"
    audit_path = folder / "source_audit.json"
    # Reuse existing Stage 1.1 cache read-only when complete and conditions field matches current schema
    if npz_path.is_file() and audit_path.is_file():
        if mode != "treadmill":
            return folder, files
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if audit.get("tables", {}).get("conditions", {}).get("condition_kind") == "speed":
            return folder, files
    folder.mkdir(parents=True, exist_ok=True)
    print(f"  Reconstructing Stage 1.1 cache for {mode}/{trial} -> {folder}", flush=True)
    data, _, _ = reconstruct(dataset_root, files, folder)
    evaluate(data, folder)
    return folder, files


def _write_peak_window_csv(path: Path, result: dict) -> None:
    arr = result["_arrays"]
    data = arr["data"]
    e = arr["errors_mm"]
    derivs = arr["derivs"]
    ts = data["timestamps"]
    win = arr["window_indices"]
    peak = result["peak_diagnosis"]
    pm_idx = list(data["marker_names"]).index(peak["peak_marker"])
    pelvis_idx = list(data["body_names"]).index("pelvis")
    cnames = list(data["coordinate_names"])
    rows = []
    for f in win:
        fi = int(f)
        meas = data["measured_markers"][fi, pm_idx] * 1000.0
        virt = data["predicted_markers"][fi, pm_idx] * 1000.0
        diff = meas - virt
        row = {
            "frame": fi,
            "time_s": float(ts[fi]),
            "condition": str(arr["cond_labels"][fi]),
            "meas_x_mm": float(meas[0]), "meas_y_mm": float(meas[1]), "meas_z_mm": float(meas[2]),
            "virt_x_mm": float(virt[0]), "virt_y_mm": float(virt[1]), "virt_z_mm": float(virt[2]),
            "err_x_mm": float(diff[0]), "err_y_mm": float(diff[1]), "err_z_mm": float(diff[2]),
            "err_norm_mm": float(e[fi, pm_idx]),
            "pelvis_x_m": float(data["body_positions"][fi, pelvis_idx, 0]),
            "pelvis_y_m": float(data["body_positions"][fi, pelvis_idx, 1]),
            "pelvis_z_m": float(data["body_positions"][fi, pelvis_idx, 2]),
            "pelvis_step_mm": float(derivs["body_step_mm"][fi, pelvis_idx]),
            "pelvis_rot_step_deg": float(derivs["body_rotation_step_deg"][fi, pelvis_idx]),
            "pelvis_accel_mm_s2": float(derivs["body_acceleration_mm_s2"][fi, pelvis_idx]),
            "hip_flexion_r_deg": float(np.rad2deg(data["coordinate_values"][fi, cnames.index("hip_flexion_r")])),
            "hip_flexion_l_deg": float(np.rad2deg(data["coordinate_values"][fi, cnames.index("hip_flexion_l")])),
            "knee_angle_r_deg": float(np.rad2deg(data["coordinate_values"][fi, cnames.index("knee_angle_r")])),
            "knee_angle_l_deg": float(np.rad2deg(data["coordinate_values"][fi, cnames.index("knee_angle_l")])),
            "ankle_angle_r_deg": float(np.rad2deg(data["coordinate_values"][fi, cnames.index("ankle_angle_r")])),
            "ankle_angle_l_deg": float(np.rad2deg(data["coordinate_values"][fi, cnames.index("ankle_angle_l")])),
        }
        rows.append(row)
    _write_csv(path, rows)


def _write_markdown_report(out_root: Path, results: list[dict], video_audit: dict) -> None:
    lines = [
        "# Stage 4.1 源人体运动质量审计与异常 Marker 诊断报告（AB06）",
        "",
        "本报告仅执行客观质量评估与异常现象诊断，**不修改原始 IK、Marker 或模型文件，不删除任何异常帧，也不设定最终训练准入标准**。",
        "",
        "## 1. 四条固定评价试次总览",
        "",
        "| 模态 | 试次 | 帧数 | 时长 (s) | 采样率 IK/MK/CD (Hz) | 全局 Pooled RMSE (mm) | 帧 RMSE 均值 (mm) | Mean (mm) | P50 / P95 / P99 (mm) | Max (mm) | 峰值 Marker / 帧 |",
        "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: | --- |",
    ]
    for r in results:
        ov = r["overall"]
        it = r["integrity"]
        pk = r["peak_diagnosis"]
        lines.append(
            f"| {r['mode']} | `{r['trial']}` | {it['frames']} | {it['duration_s']:.2f} | "
            f"{it['ik_sample_rate_hz']:.0f}/{it['marker_sample_rate_hz']:.0f}/{it['conditions_sample_rate_hz']:.0f} | "
            f"{ov['rms_mm']:.2f} | {ov['mean_of_frame_rmse_mm']:.2f} | {ov['mean_mm']:.2f} | "
            f"{ov['median_mm']:.2f} / {ov['p95_mm']:.2f} / {ov['p99_mm']:.2f} | "
            f"{pk['peak_error_mm']:.2f} | `{pk['peak_marker']}` / `#{pk['peak_frame']}` |"
        )
    lines.extend([
        "",
        "> 统计口径区分：**全局 Pooled RMSE** 对所有有效点帧等权求均方根（用于主评价）；**帧 RMSE 均值**为每帧 RMSE 的算术平均（单独列示，不混用）。",
        "",
        "## 2. 描述性阈值统计（20 / 40 / 100 mm，仅用于诊断）",
        "",
        "| 模态 | 阈值 (mm) | 超阈值观测数 | 涉及帧数 | 多点同帧数 | 连续事件数 | 最长单事件 (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in results:
        for thr in DIAGNOSTIC_THRESHOLDS_MM:
            st = r["thresholds"][str(thr)]
            longest = max((ev["longest_frames"] for ev in st["by_marker"].values()), default=0) * 5.0
            lines.append(
                f"| {r['mode']} | {thr} | {st['observations']} | {st['frames']} | "
                f"{st['simultaneous_frames']} | {st['events']} | {longest:.0f} |"
            )
    lines.extend([
        "",
        "## 3. 独立 OpenSim 4.6 FK 抽样交叉验证",
        "",
        "| 模态 | 抽样帧 | 骨段位置最大差 (m) | 骨段姿态最大差 | 关节中心最大差 (m) | 虚拟 Marker 最大差 (m) | 结论 |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ])
    for r in results:
        fk = r["independent_fk"]
        lines.append(
            f"| {r['mode']} | `{fk['sampled_frames']}` | {fk['body_positions_max_abs_diff_m']:.2e} | "
            f"{fk['body_rotations_max_abs_diff']:.2e} | {fk['joint_centers_max_abs_diff_m']:.2e} | "
            f"{fk['virtual_markers_max_abs_diff_m']:.2e} | {'PASS' if fk['passed'] else 'FAIL'} |"
        )
    lines.extend([
        "",
        "## 4. 高误差峰值专项诊断",
        "",
    ])
    for r in results:
        pk = r["peak_diagnosis"]
        lines.extend([
            f"### {r['mode']} — `{pk['peak_marker']}` @ Frame `#{pk['peak_frame']}` ({pk['peak_time_s']:.3f} s)",
            f"- 误差模长：`{pk['peak_error_mm']:.3f} mm`（XYZ 矢量 `{[round(v, 2) for v in pk['peak_error_xyz_mm']]} mm`），所属节段 `{pk['peak_body']}`，条件 `{pk['peak_condition']}`。",
            f"- 时间形态（>40 mm）：`{pk['pattern_at_40mm']}`（连续 `{pk['span_frames_gt40']}` 帧，>100 mm 连续 `{pk['span_frames_gt100']}` 帧）。",
            f"- 空间范围（>40 mm）：`{pk['scope_at_40mm']}`；其他节段同帧最大误差：`{pk['other_body_max_error_mm']:.2f} mm`（`{pk['other_body_max_marker']}`）。",
            f"- 邻近 `[peak-1, peak+2]` 运动学导数超全程 P99 项数：`{len(pk['kinematics_gt_p99_near_peak'])}`。",
            "",
        ])
    lines.extend([
        "## 5. 视频时间映射审计（只读审计）",
        "",
        f"- CSV：`{video_audit['frame_map_csv']}`，导出帧率 `{video_audit['export_fps']:g} fps`，总帧数 `{video_audit['total_video_frames']}`，唯一源帧 `{video_audit['unique_source_frames']}`（重复 `{video_audit['duplicate_source_frames']}`）。",
        f"- 最大局部时间偏移：`{video_audit['max_local_time_offset_ms']:.2f} ms`；非均匀步长处：`{video_audit['non_uniform_steps']}`。",
        f"- 建议：{video_audit['recommendation']}",
        "",
    ])
    (out_root / "stage4_1_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=WORKSPACE_ROOT / "data/Camargo_Dataset")
    parser.add_argument("--runs", type=Path, default=WORKSPACE_ROOT / "runs/camargo_stage1")
    parser.add_argument("--out", type=Path, default=WORKSPACE_ROOT / "runs/camargo_stage4_1/AB06")
    parser.add_argument("--geometry-dir", type=Path, default=DEFAULT_GEOMETRY_DIR)
    args = parser.parse_args()

    subject, model = "AB06", "AB06.osim"
    model_path = args.dataset / subject / "osimxml" / model
    model_sha_before = _sha256(model_path)
    args.out.mkdir(parents=True, exist_ok=True)
    summary_dir = args.out / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    print("Loading OpenSim geometry once for 3D anomaly overlay renders...", flush=True)
    geoms = inspect_and_load_model_geometries(model_path, args.geometry_dir)
    results = []

    with StaticBoneRenderer(geoms, width=540, height=640, samples=4) as renderer:
        for mode, trial in TRIALS:
            print(f"\n=== Auditing {mode} / {trial} ===", flush=True)
            run_dir, files = _ensure_stage1_cache(args.dataset, args.runs, subject, mode, trial, model)
            res = analyze_trial(mode, trial, run_dir, files["markers"])

            # Independent OpenSim 4.6 FK cross-validation on 5 representative frames
            arr = res["_arrays"]
            data = arr["data"]
            n = len(data["timestamps"])
            cnames = list(data["coordinate_names"])
            kr = np.rad2deg(data["coordinate_values"][:, cnames.index("knee_angle_r")])
            flex_idx = int(np.argmin(kr))
            sample_frames = [0, res["peak_diagnosis"]["peak_frame"], flex_idx, n // 2, n - 1]
            res["independent_fk"] = cross_validate_trial(model_path, files["ik"], run_dir / "source_kinematics.npz", sample_frames)
            print(f"  Independent FK passed={res['independent_fk']['passed']} (max pos diff={res['independent_fk']['body_positions_max_abs_diff_m']:.2e} m)", flush=True)

            # Per-trial output folder & CSV exports
            t_out = args.out / mode
            t_out.mkdir(parents=True, exist_ok=True)
            _write_csv(t_out / "marker_stats.csv", res["markers"])
            _write_csv(t_out / "segment_stats.csv", res["segments"])
            _write_csv(t_out / "condition_stats.csv", res["conditions_agg"])
            _write_csv(t_out / "condition_segments.csv", res["conditions_segments"])
            _write_csv(t_out / "threshold_events.csv", arr["all_events"])
            _write_peak_window_csv(t_out / "peak_window.csv", res)

            # All 9 diagnostic figures
            figs = generate_trial_plots(res, t_out, renderer)
            res["figures"] = figs
            print(f"  Generated {len(figs)} diagnostic figures in {t_out / 'figures'}", flush=True)
            results.append(res)

    # Cross-mode summary chart & CSV
    generate_cross_mode_summary(results, summary_dir / "cross_mode_comparison.png")
    summary_rows = []
    for r in results:
        ov, it, pk = r["overall"], r["integrity"], r["peak_diagnosis"]
        summary_rows.append({
            "mode": r["mode"],
            "trial": r["trial"],
            "frames": it["frames"],
            "duration_s": it["duration_s"],
            "ik_hz": it["ik_sample_rate_hz"],
            "marker_hz": it["marker_sample_rate_hz"],
            "conditions_hz": it["conditions_sample_rate_hz"],
            "conditions_kind": it["conditions_kind"],
            "valid_ratio": ov["valid_ratio"],
            "pooled_rmse_mm": ov["rms_mm"],
            "mean_of_frame_rmse_mm": ov["mean_of_frame_rmse_mm"],
            "mean_mm": ov["mean_mm"],
            "p50_mm": ov["median_mm"],
            "p95_mm": ov["p95_mm"],
            "p99_mm": ov["p99_mm"],
            "max_mm": pk["peak_error_mm"],
            "max_marker": pk["peak_marker"],
            "max_frame": pk["peak_frame"],
            "max_time_s": pk["peak_time_s"],
            "max_condition": pk["peak_condition"],
            "gt20_obs": r["thresholds"]["20"]["observations"],
            "gt40_obs": r["thresholds"]["40"]["observations"],
            "gt100_obs": r["thresholds"]["100"]["observations"],
            "indep_fk_passed": r["independent_fk"]["passed"],
        })
    _write_csv(summary_dir / "trial_summary.csv", summary_rows)

    # Video time-mapping audit (read-only on Stage 3 stair video map)
    stair_res = results[0]
    video_csv = args.runs / "AB06/stair/stair_1_l_01_01/stage3_motion/stair_dual_view_frames.csv"
    video_audit = audit_video_time_mapping(
        video_csv,
        stair_res["_arrays"]["data"]["timestamps"],
        stair_res["_arrays"]["errors_mm"],
        export_fps=40.0,
    )

    # Strip internal arrays before JSON serialization
    json_results = [{k: v for k, v in r.items() if k != "_arrays"} for r in results]
    full_json = {
        "subject": subject,
        "model": model,
        "model_sha256": model_sha_before,
        "model_unchanged": model_sha_before == _sha256(model_path),
        "video_time_mapping_audit": video_audit,
        "trials": json_results,
    }
    def _json_default(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

    (args.out / "stage4_1_audit.json").write_text(
        json.dumps(full_json, indent=2, ensure_ascii=False, allow_nan=False, default=_json_default) + "\n",
        encoding="utf-8",
    )
    _write_markdown_report(args.out, results, video_audit)
    print(f"\nDONE Stage 4.1 | report={args.out / 'stage4_1_report.md'}", flush=True)


if __name__ == "__main__":
    main()
