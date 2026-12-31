# Stage 1.1　Camargo 源运动重建验证

本模块单独验证一名受试者的一条试次。仅执行原生 OpenSim 正向运动学和一致性分析，不调用原项目的重定向、地形或训练模块。

[本次验证报告](../runs/camargo_stage1/AB06/stair/stair_1_l_01_01/validation_report.md) · [叠加回放](../runs/camargo_stage1/AB06/stair/stair_1_l_01_01/videos/overlay.mp4) · [全帧数据](../runs/camargo_stage1/AB06/stair/stair_1_l_01_01/source_kinematics.npz)

## 复现

从工作区 `motion_retargeting` 执行。也可以在 VS Code 选择 `RL_Lab01` 解释器，用“Camargo Stage 1.1 · 单试次源运动验证”启动。

```bash
conda activate RL_Lab01
python -B -m camargo_stage1 --subject AB06 --mode stair \
  --trial stair_1_l_01_01.mat --model AB06.osim
python -B -m unittest discover -s camargo_stage1/tests -v
```

主流程在现有 RL_Lab01 的 Python 3.11 下运行，使用 NumPy、SciPy、Matplotlib、Pillow 和 imageio-ffmpeg。回放中文字体为 Noto Sans CJK。未安装或修改任何包。该环境没有可直接导入的 OpenSim。当前机器已缓存的 OpenSim 4.6 Linux wheel 标记为 cp312，因此只将原生 FK 调用隔离到系统 Python 3.12 子进程，使用缓存中同一 ABI 的 NumPy 2.4.6。子进程读取临时模型副本和纯数值 NPZ，并将数组交回主程序。确切版本、模块位置和路径记入 `source_audit.json` 与 `model_audit.json`。

脚本优先使用本环境已有绑定，否则查找唯一兼容的本地 uv 缓存。若缓存被清除或有多个候选，可以用 `--fk-python` 指向已有的兼容解释器，用重复的 `--fk-path` 指定 OpenSim 和 NumPy 模块所在的父目录。不会联网下载。模型目录中的 VTP 显示资源缺失，日志列出具体文件。三个视频用关节中心、骨段原点和标记绘制，不依赖这些显示资源。

- 默认读取 `data/Camargo_Dataset`，用 `--dataset` 改数据根目录。按受试者、模式与文件名定位原始 `ik` 并查找同次的 `markers`，多个日期匹配时用 `--session` 指定。辅助读取同名 `conditions`、`gcLeft`、`gcRight` 和静态表结构。模型参数是 `osimxml` 下的文件名。
- 输出位置为 `<runs>/<subject>/<mode>/<trial-stem>/`，默认根目录为 `runs/camargo_stage1`。重复运行会更新同名结果，核对不同配置或不同日期时用 `--runs` 指定独立目录。选择 `--no-video` 可仅分析和制图，已有视频不会更新。用 `--fps` 控制回放帧率，默认 40 fps，所有计算均保留原采样。
- 数据表 `Header` 必须单调、唯一、有限。匹配容差为 10⁻⁷ s。实测位置必须有完整同名 XYZ 列。缺失独立坐标、非有限 IK、坐标装配出现偏差或旋转矩阵无效时会终止。当前支持本次 Camargo 的 MATLAB v5 MCOS table 布局和无显式约束的个性化模型。不同的 MAT 序列化形式、受约束模型或不同骨段命名需要单独核查。
- 官方处理代码只读审计。没有使用 `ik_offset`，没有重新求解 IK、对齐标记点云、修复异常、做姿态平滑或生成地形。

## 模块职责

| 模块 | 设计理由 |
|---|---|
| [mat.py](mat.py) | 只读解析 MCOS 表和一对一 Header 匹配，避免按行号假设同步 |
| [source.py](source.py) | 集中管理试次发现、文件指纹、单位证据、字段对应和输出格式 |
| [fk.py](fk.py) 与 [native_fk.py](native_fk.py) | 分离不同 Python ABI，按模型坐标类型赋值，以原生 OpenSim 状态取得世界位姿、局部框架和标记 |
| [metrics.py](metrics.py) | 独立计算欧氏距离、按层级汇总、SO(3) 相对旋转及真实时间差分 |
| [anomalies.py](anomalies.py) | 单独筛查点帧、连续事件、同帧异常、骨盆点对和关节导数，不改变主指标或轨迹 |
| [figures.py](figures.py) 与 [video.py](video.py) | 全采样率制图与视频抽帧分开，保留原始时空尺度 |
| [report.py](report.py) 与 [__main__.py](__main__.py) | 由本次数据整合报告，命令行负责实验对象、路径、运行环境与流程 |

## 结果读取

```python
from pathlib import Path
import numpy as np

run = Path("runs/camargo_stage1/AB06/stair/stair_1_l_01_01")
with np.load(run / "source_kinematics.npz", allow_pickle=False) as d:
    t = d["timestamps"]
    b = d["body_names"].tolist().index("femur_r")
    p = d["body_positions"][:, b]
    R = d["body_rotations"][:, b]
    print(t[[0, -1]], p.shape, R.shape)
```

所有时间均为原始 Header 秒，索引从 0 起。世界坐标为 OpenSim Ground，Y 轴向上。旋转应用于列向量，`p_ground = R @ p_local + p_origin`。四元数取 wxyz，保持符号连续。明细见 `array_schema.json`。

| 文件 | 用途 |
|---|---|
| `source_kinematics.npz` | 全帧骨段位姿、父子关系、关节子侧及父侧框架原点、原始与 SI 坐标、同名标记和有效掩码 |
| `continuity.npz` | 逐点误差 mm、平移步长 mm、相对转角 °、时间导数及其索引标签。差分对齐最后一帧，未定义样本记 NaN |
| `overall_metrics.csv`、`marker_metrics.csv`、`segment_metrics.csv`、`side_metrics.csv`、`frame_metrics.csv` | 直接汇总有效的三维距离。没有附着点的骨段统计留空 |
| `continuity_metrics.csv`、`frame_diagnostics.csv` | 各运动量的绝对值分布、峰值及与条件和异常对应的逐帧信号 |
| `anomaly_events.csv`、`anomaly_diagnostics.json` | 连续超阈值事件、同时出错的标记、局部位移和条件对照。两个阈值分别统计，不能相加 |
| `pelvis_pair_distances.csv`、`condition_metrics.csv` | 原始及虚拟骨盆六组点间距、按原始标签的连续片段误差 |
| `figures/`、`videos/` | 6 张图、3 段静音回放和视频帧到原始帧的映射 |

## 本次结论的边界

AB06 这段试次复现了先前临时检查的帧数、标记数、采样率、峰值位置和按两位小数报告的 RMS、P95、最大误差。代码不读取参考结果，也不会按参考值筛选数据。模型装配、同一坐标系的标记闭合和轨迹连续性可以互相核对，但不构成真实骨运动的独立测量。尤其要区分单个骨盆后标记的瞬态跳点与双侧骨盆前标记异常邻近的髋关节高加速度。后者与控制任务关系更直接。详细的直接证据、推测和未决问题见验证报告。
