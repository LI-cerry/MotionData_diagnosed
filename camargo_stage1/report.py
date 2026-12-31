"""Summarize the measured evidence. No reference errors enter the analysis."""

import csv

import numpy as np


def _table(header, rows):
    def row(entries):
        return "| " + " | ".join(map(str, entries)) + " |"

    return "\n".join([row(header), row(["---"] * len(header)), *(row(r) for r in rows)])


def _error_table(groups):
    fields = ["mean_mm", "rms_mm", "median_mm", "p95_mm", "p99_mm", "max_mm"]
    return _table(
        ["组", "有效 / 总数", "Mean", "RMS", "Median", "P95", "P99", "Max", "峰值点", "帧", "Header (s)"],
        [
            [
                label,
                f"{r['n_valid']} / {r['n_total']}",
                *[f"{r[f]:.2f}" for f in fields],
                r["max_marker"],
                r["max_frame"],
                f"{r['max_time_s']:.3f}",
            ]
            for label, r in groups.items()
            if r["n_valid"]
        ],
    )


def write_report(folder, data, audit, model, scores, findings, fps):
    total = scores["overall"]
    ik = audit["tables"]["ik"]
    match = audit["matching"]
    setup = model["ik_setup"]
    coords = model["coordinates"]
    t = data["timestamps"]
    peak = findings["peak_frame"]
    culprit = findings["peak_marker"]
    impact = findings["impact_frame"]
    motion = findings["motion"]
    dt = ik["dt_median_s"]
    c = {(v["metric"], v["name"]): v for v in scores["continuity"]}
    constant = [k for k, x in coords.items() if x["constant"]]
    out_of_range = [
        f"{k} {v['outside_declared_range_frames']} 帧"
        for k, v in coords.items()
        if v["outside_declared_range_frames"]
    ]
    no_markers = [name for name, g in scores["segments"].items() if not g["n_total"]]
    trials = audit["inputs"]
    markers_by_segment = {
        name: [k for k, x in model["markers"].items() if x["body"] == name] for name in scores["segments"]
    }
    sources = _table(
        ["数据表", "MAT 变量", "行数", "列数", "首帧 (s)", "末帧 (s)", "实测 Hz"],
        [
            [
                k,
                v["table_variable"],
                v["frames"],
                len(v["fields"]),
                f"{v['first_s']:.3f}",
                f"{v['last_s']:.3f}",
                f"{v['sample_rate_hz']:.3f}",
            ]
            for k, v in audit["tables"].items()
        ],
    )
    bodies = _table(
        ["骨段", "父骨段", "关节", "附着标记"],
        [
            [
                x["child"]["body"],
                x["parent"]["body"],
                j,
                ", ".join(markers_by_segment[x["child"]["body"]]) or "无",
            ]
            for j, x in model["joints"].items()
        ],
    )
    joint_rows = []
    angle_rows = []
    for j, definition in model["joints"].items():
        if not j.startswith(("hip_", "knee_", "ankle_")):
            continue
        tr = lambda side, definition=definition: ", ".join(
            f"{v:.5f}" for v in definition[side]["local_translation_m"]
        )
        low, high = definition["frame_separation_m"]
        joint_rows.append(
            [
                j,
                tr("parent"),
                definition["child"]["path"].split("/")[-1],
                tr("child"),
                f"{low:.5f}–{high:.5f}",
            ]
        )
    for name, v in coords.items():
        if not name.startswith(("hip_", "knee_", "ankle_", "subtalar_", "mtp_")):
            continue
        s = c["joint_speed_deg_s", name]
        a = c["joint_acceleration_deg_s2", name]
        step = c["joint_step_deg", name]
        low, high = np.rad2deg(v["observed_si"])
        angle_rows.append(
            [
                name,
                f"{low:.1f} 至 {high:.1f}",
                f"{step['max']:.3f}",
                f"{s['p99']:.1f}",
                f"{s['max']:.1f}",
                f"{a['p99']:.0f}",
                f"{a['max']:.0f}",
                a["max_frame"] if a["max"] else "—",
            ]
        )
    rotations = []
    for name in data["body_names"]:
        rot = c["body_rotation_step_deg", name]
        pos = c["body_step_mm", name]
        rotations.append(
            [
                name,
                f"{pos['max']:.2f}",
                f"{rot['p99']:.3f}",
                f"{rot['max']:.3f}",
                rot["max_frame"],
                f"{rot['max_time_s']:.3f}",
            ]
        )
    extremities = []
    for name in data["marker_names"]:
        if name.endswith(("_Heel", "_Toe_Tip")):
            extremities.append(
                [
                    name,
                    *[
                        f"{c[key, name]['max']:.2f}"
                        for key in (
                            "measured_step_mm",
                            "predicted_step_mm",
                            "measured_speed_mm_s",
                            "predicted_speed_mm_s",
                        )
                    ],
                ]
            )
    detection = []
    for threshold, v in findings["thresholds"].items():
        psis = v["by_marker"]["R_PSIS"]
        detection.append(
            [
                threshold,
                v["observations"],
                v["frames"],
                v["simultaneous_frames"],
                v["max_simultaneous"],
                psis["samples"],
                psis["events"],
                f"{psis['samples'] * dt * 1000:.0f}",
                f"{psis['longest_frames'] * dt * 1000:.0f}",
            ]
        )
    pair_rows = []
    for name, v in findings["pelvis_pairs"].items():
        pair_rows.append(
            [
                name.replace("__", " / "),
                f"{v['median_mm']:.2f}",
                " → ".join(f"{sample:.2f}" for sample in v["peak_neighbors_mm"]),
                f"{v['predicted_mm']:.2f}",
            ]
        )
    neighbors = [
        [
            v["frame"],
            f"{v['time_s']:.3f}",
            f"{v['error_mm']:.2f}",
            f"{v['measured_step_mm']:.2f}",
            f"{v['predicted_step_mm']:.2f}",
        ]
        for v in findings["peak_trajectory"]
    ]
    impacts = []
    for key, label in [
        ("step_mm", "骨盆位移 mm"),
        ("rotation_step_deg", "骨盆转角 °"),
        ("acceleration_mm_s2", "骨盆线加速度 mm/s²"),
        ("angular_acceleration_deg_s2", "骨盆角加速度 °/s²"),
    ]:
        impacts.append((key, label))
    for joint in ("hip_flexion", "knee_angle", "ankle_angle"):
        for side in "rl":
            k = f"{joint}_{side}"
            impacts.extend([(k + "_speed_deg_s", k + " °/s"), (k + "_acceleration_deg_s2", k + " °/s²")])
    impact_rows = [
        [
            label,
            *[f"{abs(motion[key][stat]):.3f}" for stat in ("at_peak", "at_impact", "abs_p99", "abs_max")],
            motion[key]["max_frame"],
        ]
        for key, label in impacts
    ]
    asis = _table(
        ["帧", "Header (s)", "R_ASIS", "L_ASIS", "R_PSIS", "L_PSIS"],
        [
            [
                row["frame"],
                f"{row['time_s']:.3f}",
                *[f"{row[n]:.2f}" for n in ("R_ASIS", "L_ASIS", "R_PSIS", "L_PSIS")],
            ]
            for row in findings["impact_pelvis_markers"]
        ],
    )
    with (folder / "condition_metrics.csv").open() as stream:
        sections = _table(
            ["原始标签", "帧范围", "RMS (mm)", ">40 mm 观测", ">100 mm 观测"],
            [
                [
                    s["condition"],
                    s["start_frame"] + "–" + s["end_frame"],
                    f"{float(s['rms_mm']):.2f}",
                    s["gt40"],
                    s["gt100"],
                ]
                for s in csv.DictReader(stream)
            ],
        )
    examples = {"整体": total, **scores["segments"], **scores["sides"]}
    asym = findings["asymmetry"]
    flags = findings["thresholds"]["40"]["by_marker"]["R_PSIS"]
    psis_coincidences = sum(motion[key]["r_psis_gt40_and_abs_gt_p99_frames"] for key, _ in impacts)
    media = ""
    if fps:
        media = f"""[实测点](videos/measured.mp4) · [FK 骨架](videos/skeleton.mp4) · [叠加](videos/overlay.mp4) · [视频与原帧对应表](videos/source_frames.csv)

回放为 {fps} fps，固定视角与跟随视角均采用等比例正交投影。红橙为右侧，蓝为左侧。跟随参考分别为实测骨盆四点均值或 FK 骨盆原点。最大误差样本保留在最近的视频帧，所有数值分析用原始采样。场景未添加地面或楼梯。"""
    peak_joint = max(
        abs(motion[f"{n}_{s}_speed_deg_s"]["at_peak"])
        for s in "rl"
        for n in ("hip_flexion", "knee_angle", "ankle_angle")
    )
    peak_isolated = (
        findings["peak_other_max_mm"] < 40
        and len(neighbors) == 3
        and all(r["error_mm"] < 40 for r in findings["peak_trajectory"][::2])
    )
    coincidence = all(motion[f"hip_flexion_{s}_acceleration_deg_s2"]["max_frame"] == impact for s in "rl")
    peak_comment = (
        "其余点同时刻均低于 40 mm，相邻两帧该点均低于 40 mm。这是单采样点尖峰。"
        if peak_isolated
        else "需结合相邻样本与其他点判断异常是否局部。"
    )
    peak_interpretation = (
        "峰值与单个观测点异常相符，未见 FK 位置或姿态出现同量级突跳。"
        if (peak_isolated and culprit == "R_PSIS" and psis_coincidences == 0)
        else "需要联合检查多个观测点和姿态时间序列。"
    )
    impact_comment = (
        "双髋屈曲角加速度的绝对最大值与骨盆线加速度最大值落在同一差分结束帧。"
        if coincidence
        else "双髋与骨盆的峰值不完全同步。"
    )
    report = f"""# Stage 1.1　Camargo 源运动重建验证

**{model["model"]} · {trials["ik"]["path"]}**

本试次的个性化模型和原始 IK 可恢复模型定义的完整骨段轨迹。对主要下肢位姿，建议作为后续重定向的**候选输入，附带异常帧标记**。不能从同一组用于 IK 的皮肤标记证明真实骨运动、关节中心或导数全部准确。应重点审查第 {impact} 帧附近的高加速度，在独立评估前不宜直接将原始差分作为控制目标。

{media}

## 1　输入与模型

{sources}

MAT 为 MATLAB v5 的 MCOS table，另外还有实验描述标量。README 要求用 Header 对齐。实际匹配 {match["matched_frames"]} 帧，最大时间差 {match["max_time_difference_s"]:.3g} s，未匹配 IK / Marker 各 {match["unmatched_ik_frames"]} / {match["unmatched_marker_frames"]} 帧。IK 间隔范围 {ik["dt_min_s"] * 1000:.6f}–{ik["dt_max_s"] * 1000:.6f} ms。conditions 的 README 标称为 1000 Hz，分析按实测 Header。保留条件原标签，不将 idle 自动解释为静止。静态表仅核对结构，未作减法。未使用 ik_offset 或重新运行 IK。

[源数据审计](source_audit.json) 给出字段、哈希、脚本与证据。RUN_OSIM.m 将标记表交给 IK.m，readMOT.m 保留数值。writeMOT.m、FK.m 与 writeTRC.m 支持时间为秒、平移为米、转角为度、实测标记为毫米。模型声明 meters，重力 {model["gravity_m_s2"]} m/s²。原样使用 OpenSim Ground XYZ，Y 向上。角度按 OpenSim 坐标类型转为弧度，实测标记除以 1000，与虚拟点直接对比。没有旋转、平移配准或贴地。

模型有 {len(model["body_masses_kg"])} 个骨段、{len(model["joints"])} 个关节、{len(model["independent"])} 个独立坐标，其中 {sum(v["type"] == "rotational" for v in coords.values())} 个旋转、{sum(v["type"] == "translational" for v in coords.values())} 个平移。原始 IK 的 {len(ik["fields"]) - 1} 列覆盖全部独立坐标。没有锁定、指定运动、从属坐标或显式约束。按名称赋值后逐帧 assemble 和 realizePosition，坐标装配前后最大差 {model["assembly_max_abs_difference_si"]:.3g}。模型声明范围以外有 {"、".join(out_of_range) or "无"}。未启用 clamped，因此保留文件中的原始全局位移与角度分支，未按范围截断。

{bodies}

**可观测性限制**　原始数据恒定列为 {", ".join(constant)}。其中双侧跖趾与腰部坐标没有提供有效运动变化。{", ".join(no_markers)} 无直接附着点。足尖点绑定在 calcn，不能用它们单独验证趾骨相对跟骨的运动。个性化模型的缩放和解剖精度也没有独立真值。

[模型审计](model_audit.json) 记录全部关节框架、局部旋转、偏移、CustomJoint 空间变换、坐标状态、标记位置和 IKSetup 权重。关节中心取子侧关节框架原点在 Ground 中的位置。髋、踝关节两侧框架原点重合。膝的平移由屈伸角驱动的样条决定，使用胫骨侧随动原点，不能取股骨原点、两原点中点或外侧皮肤点。这里的膝中心是模型参考点，未测得瞬时旋转中心。

{_table(["关节", "父侧偏移 XYZ (m)", "子框架", "子侧偏移 XYZ (m)", "两原点距离 (m)"], joint_rows)}

## 2　标记一致性

模型和实测各 {len(data["marker_names"])} 个同名点，以名称和 xyz 字段匹配。每个有限三维点对一票，按距离统计，单位 mm。无删帧、平滑、插值或按拟合权重重新加权。左右腿不含骨盆。无标记骨段保留空统计。帧号从 0 起，时间均为原 Header。

{_error_table(examples)}

[每个标记](marker_metrics.csv) · [每个骨段](segment_metrics.csv) · [左右腿](side_metrics.csv) · [逐帧](frame_metrics.csv) · [总表](overall_metrics.csv)

大腿和小腿的左侧逐帧 RMS 高于右侧的比例分别为 {asym["femur"]["fraction_frames_left_higher"]:.1%}、{asym["tibia"]["fraction_frames_left_higher"]:.1%}，配对差值中位数为 {asym["femur"]["median_paired_rms_difference_mm"]:.2f}、{asym["tibia"]["median_paired_rms_difference_mm"]:.2f} mm。足部规律不同，不能把整侧差异直接解释为生理不对称。标记贴附、软组织位移和个性化缩放均可能贡献误差。

IKSetup 启用 {len(setup["enabled"])} 个标记任务，另有 {", ".join(setup["disabled"])} 未启用。R_PSIS 权重 {setup["marker_tasks"]["R_PSIS"]["weight"]:g}，其余骨盆点各 {setup["marker_tasks"]["L_PSIS"]["weight"]:g}，大腿及小腿簇点各 {setup["marker_tasks"]["L_Thigh_Front"]["weight"]:g}，外侧膝踝点各 {setup["marker_tasks"]["L_Knee_Lat"]["weight"]:g}。加权拟合允许不同点保留不同残差。官方 interpret.m 写 TRC 时调用 writeTRC.m，后者默认用 6 Hz 滤波。发布的原始 IK 在历史上是否完全按这版脚本生成无法独立确认。这里比较的是发布的实测 MAT 和原始 IK 的 FK，不能直接等同于 IK 内部残差。

![各点误差](figures/marker_errors.png)

![逐帧骨段误差](figures/segment_errors.png)

## 3　连续性

以相邻帧相对旋转 Rᵢ Rᵀᵢ₋₁ 的主旋转角衡量三维姿态，角速度由世界坐标系旋转向量除以时间间隔得到。单坐标角差取最短有符号分支。四元数按 wxyz 保存，相邻点积最小为 {model["rotation_validation"]["min_adjacent_quaternion_dot"]:.6f}，最大正交误差 {model["rotation_validation"]["max_orthogonality_error"]:.2g}。速度为一阶差分，加速度取相邻区间速度向量之差除以区间中点时间差。所有差分记在最后一个参与样本的帧号，开头未定义值保存 NaN。导数未平滑，容易放大噪声。

{_table(["骨段", "最大帧间位移 mm", "转角 P99 °", "最大转角 °", "最大转角帧", "时间 s"], rotations)}

{_table(["坐标", "角度范围 °", "最大角差 °", "速度 P99 °/s", "峰速 °/s", "加速度 P99 °/s²", "峰加速度 °/s²", "峰加速度帧"], angle_rows)}

{_table(["足部点", "实测最大帧间位移 mm", "虚拟最大帧间位移 mm", "实测峰速 mm/s", "虚拟峰速 mm/s"], extremities)}

[连续性统计](continuity_metrics.csv) · [全帧差分及误差](continuity.npz) · [同帧条件与关节导数](frame_diagnostics.csv)

![骨盆位姿](figures/pelvis.png)

![双侧关节角](figures/joint_angles.png)

## 4　异常与关联

阈值严格取大于，作用是筛查。一个点连续超阈值的区间算一次事件。同一帧多个点可产生多次观测。覆盖时长采用样本数乘以采样间隔，首末时刻之差另存，不能据单帧推断物理异常的精确持续时间。

{_table(["阈值 mm", "点帧数", "涉及帧", "多点同帧", "同帧最多点数", "R_PSIS 点帧", "R_PSIS 事件", "累计 ms", "最长 ms"], detection)}

R_PSIS 超过 40 mm 时另有点同时超过 40 mm 的帧数为 {flags["coincident_frames"]}。在这 {flags["samples"]} 个异常帧上，分别检查骨盆位移、转角、线加速度、角加速度和双侧髋屈曲、膝、踝角速度与角加速度，共 {len(impacts)} 项。各指标绝对值超过自身全程 P99 的同帧计数合计为 {psis_coincidences}。这是描述性对照，不能排除幅值更小或有时间延迟的影响。[按点连续事件](anomaly_events.csv) · [按原标签的连续时段](condition_metrics.csv) · [异常诊断](anomaly_diagnostics.json)

{sections}

### 最大标记误差

{culprit} 在 {t[peak]:.3f} s、帧 {peak} 的误差为 {total["max_mm"]:.3f} mm，条件标签为 {findings["peak_label"]}。其余点最大误差 {findings["peak_other_max_mm"]:.2f} mm。{peak_comment}

{_table(["帧", "Header s", "误差 mm", "实测帧间位移 mm", "虚拟帧间位移 mm"], neighbors)}

{_table(["骨盆点对", "实测全程中位 mm", "峰值前后实测距离 mm", "模型距离 mm"], pair_rows)}

[六组骨盆点间距](pelvis_pair_distances.csv) 直接使用原始空间点，刚体位姿变化不会改变点间距。峰值帧的骨盆帧间位移与相对转角见下表，双侧髋屈伸、膝、踝六个坐标的该帧最大绝对速度为 {peak_joint:.2f} °/s。{peak_interpretation}遮挡、错误重建或标签混淆只是可能解释，需要原始相机记录或追踪质量信息来区分。

![峰值局部](figures/peak_detail.png)

### 骨盆加速度最大区间

线加速度峰值的差分结束帧为 {impact}，时间 {t[impact]:.3f} s，原始标签为 {findings["impact_label"]}。下面列出邻近骨盆各点误差，单位 mm。

{asis}

{_table(["绝对值", "标记峰值帧 " + str(peak), "骨盆加速度峰值帧 " + str(impact), "全程 P99", "全程 Max", "峰值帧"], impact_rows)}

{impact_comment} 该时段存在需要复核的导数扰动，不能由全程位姿连续推出速度、加速度可靠。双侧前骨盆点的异常、转身运动与数值差分对噪声的放大可能同时存在。仅据时间重合无法建立因果，也不能断言标记异常完全未传入关节轨迹。没有重解 IK、修点或改变这些帧。

![骨盆异常与关节导数](figures/impact.png)

## 5　使用范围与复现

推荐保留 [原始时轴 FK](source_kinematics.npz)、[数组约定](array_schema.json) 和异常事件共同使用。主要用途是骨盆与下肢骨段位姿的运动学参考。对异常附近的髋关节导数、未被标记独立观测的自由度和绝对关节中心，现有证据不足。未验证动力学、地面接触、其他受试者或试次。该试次不能代表整个 Camargo 数据集。

主进程为 Python {audit["runtime"]["python"]}，原生求解进程为 Python {model["python"]}，{model["opensim"]}。模型仅复制到临时目录读取，[OpenSim 日志](opensim.log) 中的 VTP 缺失提示涉及显示网格，视频使用骨段和关节框架绘制。输入、环境和输出见 [运行记录](run.json) 和两份审计 JSON。

在项目目录使用 `conda run --no-capture-output -n RL_Lab01 python -B -m camargo_stage1 --subject {model["model"]} --mode {trials["ik"]["path"].split("/")[-3]} --trial {trials["ik"]["path"].split("/")[-1]}` 可重新运行。

数据来源为 Camargo 等人发表于 Journal of Biomechanics 的 [Camargo et al., 2021](https://doi.org/10.1016/j.jbiomech.2021.110320)，处理依据为本地数据集随附的 README 与 MATLAB 脚本。
"""
    (folder / "validation_report.md").write_text(report, encoding="utf-8")
