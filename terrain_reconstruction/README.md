# 独立地形重建

在 `motion_retargeting` 目录、Conda 环境 `RL_Lab01` 中运行。这个包只依赖 Python、NumPy 和 SciPy。只有导出可碰撞 XML 时才导入 MuJoCo。包内没有 MyoLegs80、MuscleMimic 或 TERRA 的运行时依赖。

## 单独生成

```bash
python -m terrain_reconstruction data/AMASS/KIT/3/slope_up01_poses.npz \
  --kind slope --models models --output outputs/profiles/slope_up01.json
```

生成可编辑的 `slope_up01.json`、原采样率支撑标记 `slope_up01.stance.npz` 和含数据来源、检查过的文件、拟合残差的 `slope_up01.diagnostics.json`。如需同时导出场景，在命令中加 `--base-xml outputs/MyoLegs80/gmr/myolegs80.xml`。重写已有输出需加 `--overwrite`。可在 VS Code 的“独立地形重建 · KIT 上坡示例”中调试。

```python
from pathlib import Path
from terrain_reconstruction import reconstruct, export_scene

terrain, stance, report = reconstruct(
    Path("data/AMASS/KIT/3/upstairs04_poses.npz"), Path("models"), "stairs"
)
print(report["source"], terrain.steps, stance.shape)
print(terrain.height([terrain.start, terrain.end]))
scene = export_scene(
    Path("outputs/MyoLegs80/gmr/myolegs80.xml"), terrain, Path("outputs/profiles/stairs.xml")
)
```

输入为 AMASS SMPL-H 的 `poses`、`trans`、`mocap_framerate`、`gender` 和可选 `betas`，读取 `models/smplh/<gender>/model.npz`。没有体型参数时用零向量。所有位置须以米计，世界 Z 轴朝上。函数也可接收 `foot_centers=T×2×3` 的目标足中心，右脚在前、左脚在后。此时支撑标记按 GMR 的均匀重采样及首尾各裁掉一帧的规则对齐到 T 帧，楼梯水平位置按目标落脚点注册。完全独立运行时用原始踝趾中点，输出的踏面位置和深度会略有差别。

## 使用实测地形

[measured.py](measured.py) 先查动作旁的 `<动作名>_poses.terrain.json`、`<动作名>.terrain.json` 和 NPZ 内的 UTF-8 字符串标量 `terrain_json`。三种来源同时出现时须一致。可通过 `--measured 路径` 或 `measured_path=Path(...)` 明确选择一个实测文件。实测参数保持原值，算法只计算支撑时段。发现冲突、格式无效或未支持的同名地形字段和文件时会提示错误。其他数据集的共享场景网格、点云或高度图需要先转换到下述剖面格式。当前 KIT 五段均没有实测字段或配套文件。

下面用一个假设的四级楼梯说明 JSON 格式。

```json
{
  "kind": "stairs",
  "axis": [1, 0],
  "start": 0.0,
  "end": 0.75,
  "z0": 0.0,
  "z1": 0.8,
  "steps": 4,
  "lateral": 0.0
}
```

- `kind` 由动作标签指定，可选 `flat`、`slope`、`stairs`。上行或下行由沿行进方向的高差确定。
- `axis=[ax,ay]` 是行进方向的水平单位向量，纵向坐标为 `s=x*ax+y*ay`。横向中线 `lateral` 使用坐标 `-x*ay+y*ax`。
- `z0`、`z1` 分别是起始和终止平台的高度，低处为 0。平地两者均为 0。坡道的 `start` 与 `end` 是坡面的起终点，楼梯则是首末立板坐标。楼梯有 `steps` 个等高立板，级高为 `abs(z1-z0)/steps`，相邻立板间距为 `(end-start)/(steps-1)`。单级须指定 `start=end`。非楼梯的 `steps` 为 0。
- [scene.py](scene.py) 负责解析高度函数与 MuJoCo 几何体。场景使用已有的 `floor` 地面，坡道是实心楔形，台阶和高处平台为实体箱体。当前宽度 1.6 m，高处平台长 2 m，可在 `HALF_WIDTH` 和 `LANDING_LENGTH` 调整。解析高度函数将两端平台水平延伸，实际碰撞几何范围有限。基础 XML 需含位于 z=0 的世界地面 `floor`，其资源路径在输出目录也应可解析。
- `--measured` 表示调用者声明输入为实测。复用估计的剖面时请保留配套的来源报告，不要把它放到原始数据的实测文件位置。

## 没有实测数据时

[fit.py](fit.py) 参考本机 `Terra01` 提交 `864aa6a` 中 `src/terra/terrain/stance.py`、`ramps.py` 和 `stairs.py` 的支撑事件与剖面拟合思路。此处按给定动作类型拟合，在现有环境用 NumPy 和 SciPy 实现。未调用 TERRA 整套地形分类和重定向流程。

1. 由原始 SMPL-H 体型和局部旋转做正向运动学，追踪左右踝及脚趾。速度低于 0.30 m/s、持续至少约 0.05 s，且中位高度不超过附近 ±0.30 s 内最低值 5 cm 的区间视为支撑事件。任一探针满足条件即标记该足支撑。按连续走路假设，用最近支撑补全漏帧，数量记录在 `filled_frames`。该逻辑不适用于跑跳腾空段。
2. 踝和趾分别去掉相对地面的固定偏置。平地取 z=0 并报告残差。坡道用水平支撑位置的主方向，在观测范围内搜索“平台、直坡、平台”的两个转折点，以最小二乘拟合坡度。当前要求坡长的水平投影至少 0.8 m，高差至少 0.1 m，坡度绝对值在 2° 至 40° 之间。
3. 楼梯对相邻相对高度相差超过 7 cm 的支撑事件分层，再拟合等高立板和等深踏面。至少需要 3 级和两个中间踏面。将估计立板向较高的一侧平移 2 cm 给足趾留空间，偏移写入 `riser_shift_m`。实测剖面不应用此偏移。
4. `fit_rms_m` 是支撑观测与模型之间的高度拟合均方根残差。它不能衡量真实地形尺寸误差。上下行独立估计，允许坡度或级高不同。当前适用范围为单段直行的平地、单一直坡和规则楼梯。

在工作区运行 `python -m unittest discover -s tests -p 'test_terrain_fit.py' -v` 可验证拟合，用 `test_measured.py` 验证实测发现，用 `test_scene.py` 对照 MuJoCo 射线和真实碰撞。
