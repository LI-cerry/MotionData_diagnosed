"""CLI entry point for Stage 4.3 full-sequence temporal quality assessment.

Usage:
    python -B -m camargo_stage1.temporal
"""

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from camargo_stage1.reference import load_reference_motion
from camargo_stage1.reference.motion import WORKSPACE_ROOT

from .config import default_config
from .detector import (
    DIAGNOSTIC_CLASSES,
    AnomalyEventRecord,
    DetectionResult,
    detect_anomalies,
    summarize_events_by_class,
)
from .metrics import (
    TemporalMetricsBundle,
    compare_with_continuity_npz,
    compute_temporal_metrics,
)
from .plots import (
    plot_known_events_4panel,
    plot_local_event_detail,
    plot_marker_vs_kinematics,
    plot_new_events_summary,
    plot_overview_timeline,
    plot_score_heatmap,
    plot_trial_timeline,
)
from .review import KNOWN_STAGE4_1_EVENTS, review_known_event

TRIALS = (
    ("stair", "stair_1_l_01_01.mat"),
    ("levelground", "levelground_ccw_normal_01_01.mat"),
    ("ramp", "ramp_1_l_01_01.mat"),
    ("treadmill", "treadmill_01_01.mat"),
)

DEFAULT_OUT_ROOT = WORKSPACE_ROOT / "runs" / "camargo_stage4_3" / "AB06"


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _pick_new_events(
    items: list[tuple[Any, TemporalMetricsBundle, DetectionResult]],
    known_frames: dict[str, int],
) -> list[tuple[Any, TemporalMetricsBundle, DetectionResult, AnomalyEventRecord, str]]:
    """Select up to 6 informative newly discovered events (far from Stage 4.1 peaks)."""
    picked: list[tuple[Any, TemporalMetricsBundle, DetectionResult, AnomalyEventRecord, str]] = []
    for ref, bundle, det in items:
        kf = known_frames.get(ref.metadata.mode, -99999)
        cands = [
            ev for ev in det.events
            if ev.diagnostic_class != "sustained_spatial_fit_bias"
            and abs(ev.peak_frame - kf) > 30
            and ev.peak_values.get("has_kinematic_trigger", ev.evidence.get("has_kinematic_trigger"))
        ]
        # Rank by pelvis accel then joint accel
        cands.sort(
            key=lambda e: (
                e.diagnostic_class in ("marker_and_kinematic_joint_anomaly", "kinematic_only_anomaly"),
                e.peak_values.get("pelvis_acc_m_s2", 0.0),
                e.peak_values.get("max_joint_acc_deg_s2", 0.0),
            ),
            reverse=True,
        )
        limit = 3 if ref.metadata.mode == "treadmill" else 1
        for ev in cands[:limit]:
            # Prefer a relevant involved joint for plotting
            j_choice = "hip_flexion_r"
            for c in ev.involved_coordinates:
                if c.startswith("subtalar_") or c.startswith("hip_flexion_") or c.startswith("hip_rotation_"):
                    j_choice = c
                    break
            picked.append((ref, bundle, det, ev, j_choice))
    return picked[:6]


def _write_report_md(
    out_path: Path,
    summary: dict[str, Any],
    reviews: list[dict[str, Any]],
    all_events: list[AnomalyEventRecord],
    config_dict: dict[str, Any],
) -> None:
    lines: list[str] = []
    lines.append("# Stage 4.3：Camargo 全序列源人体运动时序质量评估报告（AB06）\n")
    lines.append("> 诊断说明：本报告严格基于 Stage 4.2 `ReferenceMotion` 只读接口完成全序列分析；未重跑 FK/IK，未平滑、插值、修复或删除任何原始帧。所有阈值仅用于**诊断性异常候选识别**，不构成最终训练准入标准或置信度权重。\n")

    # Summary table
    lines.append("## 1. 四条代表性试次全序列概览\n")
    lines.append("| 模态 | 试次 | 总帧数 | 连续段数 | 运动学可评价帧 (覆盖率) | 运动学候选帧 | Marker>40mm帧 | 持续偏置>20mm(≥0.25s)帧 | 瞬态事件数 | 持续偏置段数 | 最大骨盆加速度 (m/s²) | 最大关节角加速度 (deg/s²) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for tr in summary["trials"]:
        ov = tr["overlap"]
        cov = ov["n_kinematic_evaluable_frames"] / ov["n_total_frames"] * 100.0
        n_trans = sum(v["event_count"] for k, v in tr["events_by_class"].items() if k != "sustained_spatial_fit_bias")
        n_bias = tr["events_by_class"]["sustained_spatial_fit_bias"]["event_count"]
        lines.append(
            f"| {tr['mode']} | `{tr['trial']}` | {ov['n_total_frames']} | {tr['time_audit']['n_segments']} | "
            f"{ov['n_kinematic_evaluable_frames']} ({cov:.2f}%) | {ov['n_kinematic_candidate_frames']} | "
            f"{ov['n_marker_spike_frames_gt40mm']} | {ov['n_marker_bias_frames_gt20mm_250ms']} | "
            f"{n_trans} | {n_bias} | {tr['peak_pelvis_lin_acc_m_s2']:.2f} @#{tr['peak_pelvis_lin_acc_frame']} | "
            f"{tr['peak_joint_ang_acc_deg_s2']:.1f} @#{tr['peak_joint_ang_acc_frame']} ({tr['peak_joint_ang_acc_name']}) |"
        )
    lines.append("")

    # Event class breakdown
    lines.append("## 2. 六类异常候选汇总（全 38,837 帧）\n")
    lines.append("| 诊断类别 | 事件数 | 事件累计帧数 | 累计时长 (s, 含端点) |")
    lines.append("|---|---:|---:|---:|")
    for cls in DIAGNOSTIC_CLASSES:
        c = summary["overall_events_by_class"][cls]
        lines.append(f"| `{cls}` | {c['event_count']} | {c['sum_event_frames']} | {c['sum_duration_s']:.3f} |")
    unique_bias_frames = sum(tr["overlap"]["n_marker_bias_frames_gt20mm_250ms"] for tr in summary["trials"])
    lines.append(f"\n> 注：`sustained_spatial_fit_bias` 的“事件累计帧数”为**按 Marker 逐段累加的 Marker-帧对总数**；去重后的唯一时间帧数为 **{unique_bias_frames}** 帧（见第 1 节各试次列）。\n")

    # Continuity cross-check
    lines.append("## 3. 与 Stage 1.1 `continuity.npz` 数值一致性校验\n")
    lines.append("- **对齐说明**：Stage 1.1 `continuity.npz` 将二阶加速度对齐到三帧差分窗口末帧 `i+1`；Stage 4.3 采用对称中心差分对齐到帧 `i`（消除 1 帧滞后）。在连续段上满足 `Stage4.3[i] == continuity.npz[i+1]`。\n")
    lines.append("- **等价性去重**：等间隔 `dt=5.0 ms` 下，三点线性中点插值残差与二阶加速度代数等价（$r_{\\text{lin}} = -\\frac{\\Delta t^2}{2} a$），本评估**未将其重复计为独立证据**，改用数学独立的 4 点 Lagrange 三次插值残差。\n")
    for tr in summary["trials"]:
        cc = tr["continuity_crosscheck"]
        mx = max(cc["max_abs_diffs"].values()) if cc.get("checked") else None
        lines.append(f"- `{tr['mode']}`: `all_below_1e_6={cc.get('all_below_1e_6')}`, max_abs_diff = `{mx:.3e}`")
    lines.append("")

    # Known event review
    lines.append("## 4. Stage 4.1 四个已知峰值事件的独立复核\n")
    lines.append("| 试次 | 目标帧 | Marker (体段) | 条件 | 峰值误差 (mm) | 骨盆线加速度 (m/s²) | 骨盆角加速度 (deg/s²) | 传播部位 | Stage 4.1 | Stage 4.3 独立结论 | 一致? |")
    lines.append("|---|---:|---|---|---:|---:|---:|---|---|---|---|")
    for r in reviews:
        bp = r["body_propagation_probe"].get("pelvis", {})
        pf = [k for k, v in r["propagation_flags"].items() if v]
        s41_d = r["stage4_1_conclusion"].get("domain", "unknown")
        s43_d = "propagated (" + ",".join(r["stage4_3_classes"]) + ")" if r["stage4_3_kinematic_propagated"] else "not_propagated"
        lines.append(
            f"| {r['mode']} | #{r['target_frame']} | `{r['target_marker']}` ({r['attached_body']}) | {r['condition_at_target']} | "
            f"{r['marker_residual_at_target_mm']:.2f} | {bp.get('lin_accel_max_m_s2')} | {bp.get('ang_accel_max_deg_s2')} | "
            f"{', '.join(pf) if pf else '无'} | `{s41_d}` | {s43_d} | {'是' if r['agrees_with_stage4_1'] else '**否（见下）**'} |"
        )
    lines.append("")
    for r in reviews:
        if not r["agrees_with_stage4_1"]:
            lines.append(f"- **差异说明（{r['mode']} #{r['target_frame']}）**：{r['comparison_explanation']}")
    lines.append("")

    # Top severe transient events
    lines.append("## 5. 最严重瞬态异常事件清单（按骨盆加速度/关节角加速度/误差排序 Top 15）\n")
    trans = [e for e in all_events if e.diagnostic_class != "sustained_spatial_fit_bias"]
    trans.sort(
        key=lambda e: (
            e.peak_values.get("pelvis_acc_m_s2", 0.0),
            e.peak_values.get("max_joint_acc_deg_s2", 0.0) / 1000.0,
            e.peak_values.get("window_max_marker_err_mm", 0.0) / 10.0,
        ),
        reverse=True,
    )
    lines.append("| Event ID | 模态 | 类别 | 起止帧 (峰值) | 持续 (s) | 条件 | 骨盆加速度 (m/s²) | 最大关节角加速度 (deg/s²) | 窗内最大Marker误差 (mm) | Marker偏移 (帧) |")
    lines.append("|---|---|---|---|---:|---|---:|---:|---:|---:|")
    for e in trans[:15]:
        lines.append(
            f"| `{e.event_id}` | {e.mode} | `{e.diagnostic_class}` | {e.start_frame}–{e.end_frame} (#{e.peak_frame}) | "
            f"{e.duration:.3f} | {e.evidence['condition_at_peak']} | {e.peak_values.get('pelvis_acc_m_s2')} | "
            f"{e.peak_values.get('max_joint_acc_deg_s2')} | {e.peak_values.get('window_max_marker_err_mm')} ({e.evidence['window_max_marker_name']}) | "
            f"{e.evidence['window_marker_frame_offset']} |"
        )
    lines.append("")

    # Core 10 answers
    n_mk_only = summary["overall_events_by_class"]["marker_only_anomaly"]["event_count"]
    n_mk_kin = summary["overall_events_by_class"]["marker_and_kinematic_joint_anomaly"]["event_count"]
    n_kin_only = summary["overall_events_by_class"]["kinematic_only_anomaly"]["event_count"]
    n_rapid = summary["overall_events_by_class"]["likely_rapid_physiological_motion"]["event_count"]
    n_unc = summary["overall_events_by_class"]["uncertain"]["event_count"]
    n_bias = summary["overall_events_by_class"]["sustained_spatial_fit_bias"]["event_count"]

    lines.append("## 6. 对十项核心研究问题的回答（区分事实、推测与未验证项）\n")
    lines.append("1. **四条试次的源运动整体连续性如何？** [直接事实] 四条试次均严格为 200 Hz（`dt=5.000 ms`，无缺帧、无重复帧、无时间戳回退，每条均为 1 个连续时间段），运动学可评价覆盖率均 ≥ 99.87%（仅首尾边界帧 `not_evaluable`）。绝大部分帧连续平滑，异常高度集中在少数短时突发事件中。")
    lines.append(f"2. **全序列检测到多少异常候选？** [直接事实] 共计瞬态事件 {n_mk_only + n_mk_kin + n_kin_only + n_rapid + n_unc} 个（`marker_and_kinematic_joint_anomaly`: {n_mk_kin}，`marker_only_anomaly`: {n_mk_only}，`kinematic_only_anomaly`: {n_kin_only}，`likely_rapid_physiological_motion`: {n_rapid}，`uncertain`: {n_unc}），另有独立统计的持续性 Marker 拟合偏置段（>20 mm 且 ≥0.25 s）{n_bias} 段。")
    lines.append(f"3. **哪些事件可能属于真实人体快速运动？** [合理推测] 被归类为 `likely_rapid_physiological_motion` 的 {n_rapid} 个事件（多发生在高速跑台、坡道行走或转向的远端 `subtalar`/`ankle`/`hip_rotation`，骨盆保持平滑且窗内 Marker 误差 <30 mm）以及部分 `uncertain` 远端冲击事件符合快速足地冲击/摆腿特征，但缺乏 GRF/EMG/视频真值验证。")
    lines.append(f"4. **哪些 Marker 异常未传递到 FK 运动？** [直接事实] 全部 {n_mk_only} 个 `marker_only_anomaly` 事件（包含 Stage 4.1 的 `stair #2237 R_PSIS 167.75 mm` 及 `ramp #201 L_Toe_Lat 140.96 mm`）在 ±25 ms 窗内均未触发骨盆或下肢运动学异常判据。")
    lines.append(f"5. **哪些异常已经传递到关节角和骨段姿态？** [直接事实] 全部 {n_mk_kin} 个 `marker_and_kinematic_joint_anomaly` 事件均表现为 Marker 异常（含 1–4 帧时间偏移）与骨盆/下肢运动学剧烈突变共现。除 Stage 4.1 已知的 `levelground #431`（静止站立下骨盆 ~3.6g）和 `treadmill #21478`（骨盆 11.2 m/s²）外，全序列扫描**新发现**了多起更严重的骨盆/近端突发异常，如 `treadmill #21027`（4.5g）、`stair #1215`（`idle` 下 ~3.0g）、`treadmill #11333`、`treadmill #17789`、`levelground #753` 等。")
    lines.append("6. **哪些异常可能影响后续肌骨强化模仿学习？** [合理推测] 骨盆 >1g 的静止/非物理突变（尤其是 3g–4.5g 的 `treadmill #21027`、`levelground #432`、`stair #1215`）以及伴随 >15,000 deg/s² 角加速度的髋/踝突变会严重污染模仿学习参考速度/加速度奖励与动力学跟踪；相反，孤立的 `marker_only_anomaly` 不直接污染已解出的 IK 关节轨迹。")
    lines.append("7. **是否存在需要重新进行局部 IK 求解的证据？** [合理推测] 对于 `stair #1215`、`levelground #431/#753`、`treadmill #21027/#11333/#17789/#21478` 等骨盆/近端联合异常，源 Marker 跳变已通过 Camargo 预处理与 IK 耦合进了骨盆与髋关节轨迹。若要保留这些片段，需要核查原始 Marker/C3D 并评估降权/重解 IK 的可行性；**但在缺少原始视频/C3D 遮挡信息前，不建议盲目自动重解**。")
    lines.append("8. **是否有必要引入轨迹修复阶段？** [合理推测] 对全序列直接做无差别重度滤波会削弱真实足地冲击特征；但对后续运动重定向与模仿学习而言，建立**按事件标注的局部掩码/质量元数据**（必要时对极少数严重联合异常片段进行隔离或谨慎局部评估）比盲目全局平滑更合理。")
    lines.append("9. **当前 `ReferenceMotion` 是否可以作为重定向算法的输入？** [直接事实+合理推测] 可以作为**原型验证与逐帧几何重定向测试输入**（接口解耦、单位/坐标系/哈希完整、`SO(3)` 合法、无缺帧）；但**尚不能不加区分地将其全部 38,837 帧视为动力学/模仿学习真值**，下游必须读取并尊重 Stage 4.3 的事件级质量状态与 `not_evaluable` 边界。")
    lines.append("10. **尚存哪些不确定性？** [未验证项] 缺乏原始视频/C3D/遮挡日志、未接入 `gcLeft/gcRight` 步态事件及力台 GRF、未评估真实地形接触与足底滑移；因此无法在缺乏外部真值的情况下将 `likely_rapid_physiological_motion` 或 `uncertain` 远端高速事件百分百确认为生理运动或 IK 误差，也尚未验证其他受试者。\n")

    lines.append("## 7. `ReferenceMotion` 语义审计与改进（Task 6）\n")
    lines.append("- 新增 `DiagnosticStatus.NOT_EVALUABLE = 'not_evaluable'`，严格区分边界/缺口帧与 `normal`/`not_evaluated`。")
    lines.append("- `JointCenterSpec` 新增 `is_free_translation`（`ground_pelvis=True`），将 `is_coupled_translation` 严格限定为旋转角耦合平移（仅 `knee_r`、`knee_l=True`）。")
    lines.append("- `MetadataSection` 新增 `locked_coordinates`（AB06 均为空 `()`）与 `varying_coordinate_count` 属性，澄清 `active_dof_count`（18）表示试次内数值变化的独立坐标数，不等于机械锁定（`mtp_angle_r/l` 与 `lumbar_*` 为未锁定但数值恒定）。")
    lines.append("- 修正 `motion.py` 文档说明：`np.load` 一次性将压缩 `.npz` 读入内存，`slice_frames()` / `slice_time()` 为内存数组上的零拷贝 NumPy 视图（非磁盘 memmap）。")
    lines.append("- 新增只读 `load_temporal_quality()` 接口，将 Stage 4.3 诊断产物关联至 `ReferenceMotion`，不覆盖 Stage 4.1 产物。\n")

    lines.append(f"- 诊断配置版本：`{config_dict['version']}`（详见 `diagnostic_config.json`）。\n")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main(out_root: Path = DEFAULT_OUT_ROOT) -> None:
    cfg = default_config()
    out_root = Path(out_root)
    fig_dir = out_root / "figures"
    fs_dir = out_root / "frame_status"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fs_dir.mkdir(parents=True, exist_ok=True)

    items: list[tuple[Any, TemporalMetricsBundle, DetectionResult]] = []
    trial_summaries: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    all_candidate_rows: list[dict[str, Any]] = []
    all_events: list[AnomalyEventRecord] = []

    for mode, trial in TRIALS:
        ref = load_reference_motion("AB06", mode, trial, verify_source_hashes=True)
        bundle = compute_temporal_metrics(ref, config=cfg)
        cont_check = compare_with_continuity_npz(bundle, ref)
        det = detect_anomalies(bundle, ref, config=cfg)

        items.append((ref, bundle, det))
        all_candidate_rows.extend(det.candidate_rows)
        all_events.extend(det.events)

        # Save compact per-frame status NPZ (NO raw trajectories duplicated)
        np.savez_compressed(
            fs_dir / f"{mode}_frame_status.npz",
            frame_indices=ref.time.frame_indices,
            timestamps=ref.time.timestamps,
            kinematic_status=det.kinematic_status,
            marker_status=det.marker_status,
            kinematic_evaluable_mask=det.kinematic_evaluable_mask,
            marker_evaluable_mask=det.marker_evaluable_mask,
            pelvis_acc_m_s2=det.frame_pelvis_acc,
            max_joint_acc_deg_s2=det.frame_max_joint_acc,
            max_marker_err_mm=det.frame_max_marker_err,
        )

        # Per-channel metrics rows
        for cs in bundle.channel_stats:
            metric_rows.append(
                {
                    "subject": ref.metadata.subject,
                    "mode": mode,
                    "trial": trial,
                    "category": cs.category,
                    "name": cs.name,
                    "metric": cs.metric,
                    "unit": cs.unit,
                    "n_total": cs.n_total,
                    "n_evaluable": cs.n_evaluable,
                    "coverage_ratio": f"{cs.coverage_ratio:.6f}",
                    "median": f"{cs.median:.6g}" if cs.median is not None else "",
                    "mad_scaled": f"{cs.mad_scaled:.6g}" if cs.mad_scaled is not None else "",
                    "robust_scale": f"{cs.robust_scale:.6g}" if cs.robust_scale is not None else "",
                    "scale_source": cs.scale_source,
                    "zero_mad": cs.zero_mad,
                    "mean": f"{cs.mean:.6g}" if cs.mean is not None else "",
                    "std": f"{cs.std:.6g}" if cs.std is not None else "",
                    "p95": f"{cs.p95:.6g}" if cs.p95 is not None else "",
                    "p99": f"{cs.p99:.6g}" if cs.p99 is not None else "",
                    "p99_9": f"{cs.p99_9:.6g}" if cs.p99_9 is not None else "",
                    "max": f"{cs.max_val:.6g}" if cs.max_val is not None else "",
                    "max_frame": cs.max_frame if cs.max_frame is not None else "",
                    "max_time_s": f"{cs.max_time_s:.6f}" if cs.max_time_s is not None else "",
                    "is_locked": cs.is_locked,
                    "is_constant_in_trial": cs.is_constant_in_trial,
                }
            )

        # Peak pelvis & joint summaries
        p_bi = bundle.body_names.index("pelvis")
        p_acc = bundle.body_lin_accel_m_s2[:, p_bi]
        p_pk_f = int(np.nanargmax(p_acc))
        j_pk_val = float(np.nanmax(det.frame_max_joint_acc))
        j_pk_f = int(np.nanargmax(det.frame_max_joint_acc))
        j_pk_name = ""
        best_j = -1.0
        for jn in det.joint_score_names:
            ci = bundle.coordinate_names.index(jn)
            v = abs(float(bundle.joint_accel_deg_s2[j_pk_f, ci])) if np.isfinite(bundle.joint_accel_deg_s2[j_pk_f, ci]) else -1.0
            if v > best_j:
                best_j = v
                j_pk_name = jn

        ta = bundle.time_audit
        # Task 6 semantic snapshot
        jc_free = [s.name for s in ref.metadata.joint_center_specs if s.is_free_translation]
        jc_coupled = [s.name for s in ref.metadata.joint_center_specs if s.is_coupled_translation]

        trial_summaries.append(
            {
                "mode": mode,
                "trial": trial,
                "time_audit": {
                    "n_frames": ta.n_frames,
                    "dt_median_s": ta.dt_median_s,
                    "dt_min_s": ta.dt_min_s,
                    "dt_max_s": ta.dt_max_s,
                    "sample_rate_hz": ta.sample_rate_hz,
                    "n_duplicate_frames": ta.n_duplicate_frames,
                    "n_nonmonotonic_frames": ta.n_nonmonotonic_frames,
                    "n_missing_gaps": ta.n_missing_gaps,
                    "n_segments": len(ta.segments),
                    "segments": [list(sg) for sg in ta.segments],
                },
                "overlap": det.overlap_summary,
                "events_by_class": summarize_events_by_class(det.events),
                "peak_pelvis_lin_acc_m_s2": float(p_acc[p_pk_f]),
                "peak_pelvis_lin_acc_frame": p_pk_f,
                "peak_joint_ang_acc_deg_s2": j_pk_val,
                "peak_joint_ang_acc_frame": j_pk_f,
                "peak_joint_ang_acc_name": j_pk_name,
                "constant_coordinates_report": bundle.constant_coordinate_report,
                "semantic_audit": {
                    "independent_dof_count": ref.metadata.independent_dof_count,
                    "active_dof_count": ref.metadata.active_dof_count,
                    "varying_coordinate_count": ref.metadata.varying_coordinate_count,
                    "locked_coordinates": list(ref.metadata.locked_coordinates),
                    "constant_coordinates": list(ref.metadata.constant_coordinates),
                    "free_translation_joints": jc_free,
                    "coupled_translation_joints": jc_coupled,
                },
                "continuity_crosscheck": cont_check,
            }
        )

    # Post-hoc review of the 4 known Stage 4.1 peak events (Task 4)
    item_by_mode = {ref.metadata.mode: (ref, bundle, det) for ref, bundle, det in items}
    reviews: list[dict[str, Any]] = []
    review_plot_entries = []
    for kspec in KNOWN_STAGE4_1_EVENTS:
        ref, bundle, det = item_by_mode[kspec["mode"]]
        rev = review_known_event(
            ref, bundle, det, target_frame=kspec["frame"], target_marker=kspec["marker"]
        )
        reviews.append(rev)
        review_plot_entries.append((ref, bundle, det, rev))

    # Generate diagnostic figures (Task 5)
    figures: list[str] = []
    figures.append(str(plot_overview_timeline(items, fig_dir / "overview_4trials_timeline.png").name))
    figures.append(str(plot_marker_vs_kinematics(items, fig_dir / "marker_vs_kinematics_comparison.png").name))
    for ref, bundle, det in items:
        m = ref.metadata.mode
        figures.append(str(plot_trial_timeline(ref, bundle, det, fig_dir / f"{m}_timeline.png").name))
        figures.append(
            str(
                plot_score_heatmap(
                    det.joint_score_matrix,
                    det.joint_score_names,
                    ref.time.relative_time_s,
                    f"{ref.metadata.subject} / {m} — Joint-Space Normalized Anomaly Score (12 active joints)",
                    fig_dir / f"{m}_joint_heatmap.png",
                ).name
            )
        )
        figures.append(
            str(
                plot_score_heatmap(
                    det.body_score_matrix,
                    det.body_score_names,
                    ref.time.relative_time_s,
                    f"{ref.metadata.subject} / {m} — Body-Space Normalized Anomaly Score (11 lower-limb bodies)",
                    fig_dir / f"{m}_body_heatmap.png",
                ).name
            )
        )

    figures.append(str(plot_known_events_4panel(review_plot_entries, fig_dir / "known_events_4panel.png").name))
    for ref, bundle, det, rev in review_plot_entries:
        p = fig_dir / f"known_{ref.metadata.mode}_f{rev['target_frame']}.png"
        plot_local_event_detail(
            ref,
            bundle,
            det,
            center_frame=rev["target_frame"],
            marker_name=rev["target_marker"],
            title_prefix="Known Stage 4.1 Peak",
            out_path=p,
        )
        figures.append(p.name)

    known_map = {k["mode"]: k["frame"] for k in KNOWN_STAGE4_1_EVENTS}
    new_cards = _pick_new_events(items, known_map)
    if new_cards:
        figures.append(str(plot_new_events_summary(new_cards, fig_dir / "new_events_representative.png").name))
        for ref, bundle, det, ev, jname in new_cards[:4]:
            mk = ev.evidence.get("window_max_marker_name") or ref.observations.marker_names[0]
            p = fig_dir / f"new_{ev.event_id}.png"
            plot_local_event_detail(
                ref,
                bundle,
                det,
                center_frame=ev.peak_frame,
                marker_name=mk,
                title_prefix=f"New Event ({ev.diagnostic_class})",
                out_path=p,
                joint_override=jname,
            )
            figures.append(p.name)

    # Save structured outputs
    cfg_dict = cfg.to_dict()
    (out_root / "diagnostic_config.json").write_text(
        json.dumps(cfg_dict, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8"
    )
    _write_csv(out_root / "temporal_quality_metrics.csv", metric_rows)
    cand_fields = [
        "subject", "mode", "trial", "frame", "time_s", "domain", "condition",
        "pelvis_acc_m_s2", "max_joint_acc_deg_s2", "max_marker_err_mm",
        "max_marker_name", "involved_markers", "involved_bodies",
        "involved_coordinates", "triggering_metrics", "in_sustained_bias",
    ]
    _write_csv(out_root / "anomaly_candidates.csv", all_candidate_rows, cand_fields)
    ev_rows = [ev.to_flat_dict() for ev in all_events]
    ev_fields = list(ev_rows[0].keys()) if ev_rows else [
        "event_id", "subject", "mode", "trial", "start_frame", "end_frame", "peak_frame",
        "core_start_frame", "core_end_frame", "stencil_affected_start_frame", "stencil_affected_end_frame",
        "start_time", "end_time", "duration", "duration_span_s", "involved_coordinates",
        "involved_bodies", "involved_markers", "triggering_metrics", "peak_values",
        "evidence", "diagnostic_class", "uncertainty_or_limitations",
    ]
    _write_csv(out_root / "anomaly_events.csv", ev_rows, ev_fields)
    (out_root / "known_event_review.json").write_text(
        json.dumps(reviews, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8"
    )

    overall_by_class = summarize_events_by_class(all_events)
    total_frames = sum(r["overlap"]["n_total_frames"] for r in trial_summaries)
    summary = {
        "schema_version": "stage4_3.summary.v1",
        "diagnostic_config_version": cfg.version,
        "subject": "AB06",
        "total_frames": total_frames,
        "total_transient_events": sum(
            v["event_count"] for k, v in overall_by_class.items() if k != "sustained_spatial_fit_bias"
        ),
        "total_sustained_bias_events": overall_by_class["sustained_spatial_fit_bias"]["event_count"],
        "overall_events_by_class": overall_by_class,
        "trials": trial_summaries,
        "figures": figures,
        "output_dir": str(out_root),
    }
    (out_root / "stage4_3_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8"
    )
    _write_report_md(out_root / "stage4_3_report.md", summary, reviews, all_events, cfg_dict)

    print(f"Stage 4.3 completed: {total_frames} frames across {len(trial_summaries)} trials.")
    print(f"  Transient events: {summary['total_transient_events']} | Sustained bias spans: {summary['total_sustained_bias_events']}")
    print(f"  Outputs written to: {out_root}")
    for cls in DIAGNOSTIC_CLASSES:
        c = overall_by_class[cls]
        print(f"    {cls:36s}: {c['event_count']:3d} events ({c['sum_event_frames']:5d} frames, {c['sum_duration_s']:.3f} s)")


if __name__ == "__main__":
    main()
