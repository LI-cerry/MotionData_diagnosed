# AMASS 到 MyoLegs80 的 GMR-Fit 重定向

## 五段地形重定向

使用被动躯干、80 条肌肉的 MyoLegs80。每段在 [原版 GMR-Fit 输出](outputs/MyoLegs80/gmr/KIT/3/) 之外单独保存修正轨迹、场景和报告。五段 AMASS/KIT 数据均未提供实测地形，表中尺寸为估计值。地形类型来自片段标签。坡度、台阶数量和尺寸由动作估计，上下行分别拟合。

| 动作与视频 | 帧数 | 估计地形 | 最大支撑间距 | 支撑点平均速度，修正前 → 后 | 验证 |
|---|---:|---|---:|---:|---|
| [直行](outputs/MyoLegs80/terrain/KIT/3/walk_6m_straight_line04_poses.mp4) | 245 | 平地 | 1.13 mm | 115.44 → 3.92 mm/s | [报告](outputs/MyoLegs80/terrain/KIT/3/walk_6m_straight_line04_poses.json) |
| [上坡](outputs/MyoLegs80/terrain/KIT/3/slope_up01_poses.mp4) | 204 | +5.24°，上升 16.52 cm | 1.23 mm | 28.21 → 2.08 mm/s | [报告](outputs/MyoLegs80/terrain/KIT/3/slope_up01_poses.json) |
| [下坡](outputs/MyoLegs80/terrain/KIT/3/slope_down01_poses.mp4) | 175 | −5.43°，下降 18.44 cm | 0.78 mm | 48.35 → 2.02 mm/s | [报告](outputs/MyoLegs80/terrain/KIT/3/slope_down01_poses.json) |
| [上楼](outputs/MyoLegs80/terrain/KIT/3/upstairs04_poses.mp4) | 242 | 4 级，高 20.34 cm，深 25.15 cm | 1.17 mm | 35.08 → 2.14 mm/s | [报告](outputs/MyoLegs80/terrain/KIT/3/upstairs04_poses.json) |
| [下楼](outputs/MyoLegs80/terrain/KIT/3/downstairs04_poses.mp4) | 175 | 4 级，高 20.03 cm，深 25.45 cm | 1.13 mm | 65.38 → 3.04 mm/s | [报告](outputs/MyoLegs80/terrain/KIT/3/downstairs04_poses.json) |

[五段验证汇总](outputs/MyoLegs80/terrain/five_clips.csv) · [全部轨迹、XML、视频及报告](outputs/MyoLegs80/terrain/KIT/3/) · [独立重建模块及实测输入说明](terrain_reconstruction/README.md)

### 复现与单独调用

在本目录使用已有的 `RL_Lab01` 环境。以下三条 Python 命令依次展示完整五段、指定单段和独立重建。单独重建无需启动 GMR-Fit。

```bash
conda activate RL_Lab01
python -m myolegs80.terrain
python -m myolegs80.terrain --motion KIT/3/upstairs04_poses --kind stairs
python -m terrain_reconstruction data/AMASS/KIT/3/slope_up01_poses.npz \
  --kind slope --output outputs/profiles/slope_up01.json
```

- [五段入口](myolegs80/terrain.py) 使用原版拟合与求解，优先校验并复用 `outputs/MyoLegs80/gmr` 的缓存。要从头拟合可指定全新的 `--output` 根目录。地形结果写到该根目录下的 `MyoLegs80/terrain`，复跑会更新选定片段的地形结果。用 `--no-video` 跳过编码。VS Code 按 F5 可选“五段地形重定向与视频”或独立重建。
- [独立包](terrain_reconstruction/) 优先读取同名 `.terrain.json` 文件或 NPZ 内的 `terrain_json`。单段还可指定 `--measured`。无实测数据时，参考本机 TERRA 的踝趾支撑、坡面拟合与踏面分层方法。坡道拟合的支撑高度均方根残差为上坡 3.67 mm、下坡 5.14 mm。下楼有 1 帧未检出支撑，按最近支撑时段补齐，其余片段无需补帧。
- [接触修正](myolegs80/contact.py) 保留原始时间轴和根四元数，用 OSQP 联合优化各帧根平移和 14 个独立关节。以原姿态、修正量的时间差分、支撑间距及连续支撑帧间的材料点位移构造目标，并约束关节范围、地形碰撞和腿间自碰撞。按原模型多项式更新 14 个膝部从属坐标，越界时截到关节范围。由 `mj_differentiatePos` 重算速度，内部帧取相邻速度均值，首尾单边差分。
- 同名 `.npz` 含 `qpos`、`qvel`、原时间与关节元数据、`stance`、`foot_distance_m`、`foot_normal_z`、`stance_speed_m_s`、`terrain_penetration_m` 和 `self_penetration_m`。双足数组均为右、左顺序。原始 IK 误差保留在 GMR 目录。回放时 [replay.py](myolegs80/replay.py) 会核对 NPZ 中的 `scene_sha256` 和配套 `.xml`。独立的 `.terrain.json` 是几何剖面，`.json` 给出来源、修正前后诊断与文件哈希。XML 使用本环境的网格和纹理路径。

### 验证范围

[验证代码](myolegs80/terrain_metrics.py) 在同一份导出场景中对比原始与修正轨迹，两者共用源动作支撑标签。间距取足部碰撞几何到场景的最小有符号距离，负值代表穿透。速度用连续支撑两帧间同一足部材料点的三维位移计算，包含竖向分量。无前一支撑帧的样本不计入速度统计。

五段共 1,041 帧，修正后在 1 µm 或 1 µrad 计数阈值下，地形穿透、自碰撞和关节超限均为 0 帧。全部支撑样本距表面不超过 5 mm，最近面法向的竖直分量最小为 0.762，连续支撑点速度的各段第 95 百分位均小于 14 mm/s。最大根位置改变量 45.94 mm，膝部耦合最大残差约 0.040 mm 和 0.000248 rad。视频为 960 × 720 静音 H.264，逐帧回放轨迹。以上是离散帧的运动学检查，未求解承重、接触力、肌肉激活或动力学跟踪。

## 原始 GMR-Fit 流程

[直行回放](outputs/MyoLegs80/gmr/KIT/3/walk_6m_straight_line04_poses.mp4) · [左转回放](outputs/MyoLegs80/gmr/KIT/11/LeftTurn08_poses.mp4) · [六段验证汇总](outputs/MyoLegs80/gmr/six_clips.csv) · [直行诊断](outputs/MyoLegs80/gmr/KIT/3/walk_6m_straight_line04_poses.json)

### 原始轨迹运行方式

在 `motion_retargeting` 目录执行。第一条命令转换直行动作，第二条在 NPZ 旁生成同名 MP4。回放逐帧写入状态并执行 MuJoCo 正向计算，仅对相机做平滑。

```bash
conda activate RL_Lab01
python -m myolegs80 KIT/3/walk_6m_straight_line04_poses
python -m myolegs80.replay outputs/MyoLegs80/gmr/KIT/3/walk_6m_straight_line04_poses.npz
```

VS Code 打开此目录并选择 `RL_Lab01` 解释器。按 F5 可选择单段重定向、KIT 六段验证或导出回放。输入动作名时省略 `.npz`。在未激活环境的终端也可用 `conda run --no-capture-output -n RL_Lab01 python -m myolegs80`。

批处理支持多个动作名、文件和目录。目录递归选取 `*_poses.npz`，按路径排序去重。单段失败会记录异常并继续处理其余动作，存在失败时命令返回非零状态。

```bash
python -m myolegs80 KIT --dry-run
python -m myolegs80 KIT/3/walk_6m_straight_line04_poses KIT/11/LeftTurn08_poses \
  KIT/3/upstairs04_poses KIT/3/downstairs04_poses KIT/3/slope_up01_poses KIT/3/slope_down01_poses
python -m myolegs80 KIT/11 --output outputs/subject11
```

- 默认读取 `data/AMASS` 下的 SMPL-H 动作和 `models/SMPLH_NEUTRAL.pkl`。可用 `--amass-root` 和 `--models` 改目录。源动作需含 `poses[T,156]`、`trans[T,3]`、`gender` 和 `mocap_framerate`。只使用可信的模型和拟合缓存。
- 默认输出在 `outputs/MyoLegs80/gmr/`。相同输入和配置复跑时校验已有文件。用 `--overwrite` 重算指定轨迹并复用体型。要重新拟合、切换模型资源或保留另一套配置，指定新的 `--output` 目录。重新导出视频会替换同名 MP4。
- `--target-fps` 默认为 30。上游按整数步长决定重采样帧数，实际频率以 NPZ 的 `frequency` 为准。对 100 Hz 的 KIT，设为 25 可得到接近 25 Hz 的结果，设为 100 可保留源采样率。禁止将目标频率设得高于源频率。
- `--offset-to-ground` 开启 GMR 逐帧最低目标点对地对齐。默认沿用 MuscleMimic 数据集脚本的关闭设置，保留上下楼的高度变化。两种设置都执行 MuscleMimic 的原生地面穿透处理。

## 原版调用和适配范围

[重定向入口](myolegs80/pipeline.py) 直接调用本地 [MuscleMimic 的 fit_gmr_motion](MuscleMimic/loco_mujoco/smpl/retargeting.py)。该函数增加了独立 MJCF 目标接口和 NumPy 返回类型。JAX、Flax 和训练环境相关导入推迟到相应分支。原有 MyoFullBody 路径继续生成 Trajectory。MyoLegs80 使用本目录的独立入口，未注册为 MuscleMimic 训练环境。

1. [模型导出](myolegs80/model.py) 使用 `myo_sim.load_spec("myolegs")`，保留被动躯干、自由根、80 条肌肉、80 条肌腱和 14 项膝部耦合，移除展示台并将唯一地面置于 z = 0。导出的 XML 引用本环境的网格与纹理。MuJoCo 可能提示空前缀警告，导出后会重新加载 XML 并检查关节、约束、执行器传动和碰撞掩码。
2. [任务映射](myolegs80/mapping.py) 从 MuscleMimic 的 `smplh_to_myofullbody.json` 提取两阶段下肢任务，并保留原权重。骨盆对应 pelvis，左右髋、膝、踝、前足分别对应 femur、tibia、calcn、toes。固定躯干随骨盆运动。原生静态姿态前方为 −Y，左侧为 +X，上方为 +Z。保留 AMASS 世界坐标和行进方向。
3. `ensure_gmr_fitted_shape` 调用原版 `fit_smpl_shape_to_robot` 进行 500 次迭代，拟合中性 SMPL-H 的 16 维体型和缩放并计算局部偏移。原版 `load_smplh_file` 加载对应体型，`get_smplh_data_offline_fast` 处理帧率，`GeneralMotionRetargeting.retarget` 对每帧运行两阶段 IK。默认使用 DAQP 和 0.5 阻尼，保留原始软耦合任务。
4. MuscleMimic 计算地面修正和 `mj_differentiatePos` 速度，平均相邻速度后去掉两端各一帧。适配器按原值写入轨迹，不再投影膝关节或修补自碰撞。诊断使用同一 XML 逐帧执行 `mj_fwdPosition`。

## 环境与产物

本次使用 `RL_Lab01` 的 Python 3.11、myo-sim 0.2.5、MuJoCo 4.2.0、Mink 1.5.0。未安装或变更任何包。[运行时入口](myolegs80/runtime.py) 优先查找已安装模块，仅为当前进程补充本机 uv 缓存中已有的官方 `amathislab/gmr_plus` 提交 `7c3e77b`、`amathislab/smplx` 提交 `a5b8e4a` 及 `musclemimic_models` 1.0.5。当前 GMR 提交与本地 MuscleMimic 的 `uv.lock` 中的 `1b4eb98` 有差异。清理缓存后，缺失模块会导致启动报错，可通过 `PYTHONPATH` 指向相应本地源码根目录。脚本不会自动下载包。

[模型清单](outputs/MyoLegs80/gmr/model.json) 记录解释器、模块路径、版本和文件哈希。`myolegs80_shape.pkl` 和对应的 `_metadata.json` 保存原版拟合结果与偏移，`fit.json` 记录校验值。每段动作按 AMASS 相对目录保存 NPZ 和诊断 JSON。

```python
import numpy as np
with np.load("outputs/MyoLegs80/gmr/KIT/3/walk_6m_straight_line04_poses.npz", allow_pickle=False) as clip:
    print(clip["qpos"].shape, clip["qvel"].shape, clip["frequency"].item())
```

- `qpos[T,35]` 和 `qvel[T,34]` 与导出模型的 MuJoCo 顺序一致。根位置用米，四元数为 wxyz，铰链角用弧度。速度单位为米每秒或弧度每秒。`time` 从首个保留帧起按秒计时。
- `model_name`、`joint_names`、`njnt`、`jnt_type`、`split_points` 描述目标和帧范围。关节名包括 1 个自由根和 28 个标量关节。
- `ik_pos_error_m[T,9]` 对应 `ik_body_names`，表示第二阶段 IK 解与拟合目标的距离，测量于地面修正前。该值反映任务匹配程度，不能作为真实人体关节误差。
- 诊断报告记录关节超限、根四元数、膝部等式残差、足底碰撞体最低点、地面穿透和自碰撞。帧数统计阈值为 1 微米或 1 微弧度，最大值保留原始精度。

## 原始六段基线验证

本地 4,232 段 KIT 动作已完成清单预览，实际运行并复查缓存的 6 段共 1,141 帧。[验证汇总](outputs/MyoLegs80/gmr/six_clips.csv) 记录本次结果。直行 8 帧、下楼 3 帧存在自碰撞。最大膝部平移和转角耦合残差分别为 6.79 mm 和 0.182 rad。全部样例在上述阈值下均无关节超限或平地穿透。

原始 GMR 目录使用共享平地 XML，坡道和上下楼原片仅用于基线对照。带地形的五段结果请使用上方的 `terrain` 目录。

```bash
python -m unittest discover -s tests -v
```

集成测试会在临时目录中重新拟合体型，核对原版拟合与逐帧求解调用、速度差分和缓存复算一致性。需要上述本地模型及 KIT 直行样例。
