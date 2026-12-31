"""Equal-scale orthographic replays of measured markers and OpenSim FK."""

import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_SIZE = (1440, 810)
_INK, _MUTED, _LINE = "#173448", "#526E80", "#D8E4EB"
_SIDES = {"R": "#C34D1C", "L": "#1065AF"}
_ACCENT, _ALERT = "#007A70", "#A91D65"
_TITLES = {"measured": "实测标记点", "skeleton": "OpenSim 正向运动学骨架", "overlay": "实测与模型叠加"}
_CHART = (98, 654, 818, 736)


@lru_cache(maxsize=24)
def _font(size, bold=False, mono=False):
    if mono:
        name = "DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"
    else:
        name = "NotoSansCJK-Bold.ttc" if bold else "NotoSansCJK-Regular.ttc"
    return ImageFont.truetype(name, size * 2, index=0 if mono else 2)


def _text(draw, x, y, msg, size=17, color=_INK, anchor="lm", bold=False, mono=False):
    draw.text((2 * x, 2 * y), msg, fill=color, font=_font(size, bold, mono), anchor=anchor)


def _line(draw, points, color, width=1):
    draw.line((np.asarray(points)[:, :2] * 2).ravel().tolist(), fill=color, width=round(2 * width))


def _dot(draw, point, radius, color, shape="dot"):
    x, y = point[:2]
    r = radius
    if shape == "diamond":
        _line(draw, [(x - r, y), (x, y - r), (x + r, y), (x, y + r), (x - r, y)], color, 2)
    else:
        box = (2 * (x - r), 2 * (y - r), 2 * (x + r), 2 * (y + r))
        if shape == "joint":
            draw.ellipse(box, fill="white", outline=color, width=4)
        else:
            draw.ellipse(box, fill=color, outline="white", width=2)


def _basis(path, yaw, elevation):
    """Use the horizontal principal travel axis, keeping the camera fixed over turns."""
    xy = path[:, [0, 2]]
    direction = np.linalg.svd(xy - np.mean(xy, axis=0), full_matrices=False)[2][0]
    along = (xy - xy[0]) @ direction
    if along[np.argmax(abs(along))] < 0:
        direction = -direction
    a = np.arctan2(direction[1], direction[0]) + np.deg2rad(yaw)
    high = np.deg2rad(elevation)
    horizontal = np.array([np.cos(a), 0, np.sin(a)])
    toward = np.array([-np.sin(a), 0, np.cos(a)])
    vertical = np.array([0, 1, 0])
    up = vertical * np.cos(high) - toward * np.sin(high)
    return np.stack((horizontal, -up, np.cross(horizontal, up)), axis=1)


def _project(points, origin, basis, bounds):
    """Use one scale factor for all three axes, constant for every frame."""
    cloud = (points - origin) @ basis
    lo = np.nanmin(cloud[:, :, :2], axis=(0, 1))
    hi = np.nanmax(cloud[:, :, :2], axis=(0, 1))
    rect = np.array(bounds).reshape(2, 2)
    scale = min((rect[1] - rect[0]) / np.maximum(hi - lo, 1e-6))
    cloud[:, :, :2] = (cloud[:, :, :2] - (hi + lo) / 2) * scale + rect.mean(axis=0)
    return cloud, scale


def _sample_indices(t, fps, errors):
    """Map playback ticks to nearest source frames, retaining the actual peak in its time bin."""
    if fps <= 0 or len(t) < 2 or not np.all(np.diff(t) > 0):
        raise ValueError("Expected increasing timestamps and a positive playback rate")
    duration = t[-1] - t[0] + np.median(np.diff(t))
    ticks = t[0] + np.arange(max(1, round(duration * fps))) / fps
    indices = np.searchsorted((t[:-1] + t[1:]) / 2, ticks)
    if np.isfinite(errors).any():
        peak = np.nanargmax(errors) // errors.shape[1]
        indices[np.argmin(abs(ticks - t[peak]))] = peak
    return indices


def _backdrop(mode, time, ref, bases, scales):
    image = Image.new("RGB", tuple(2 * n for n in _SIZE), "#EEF4F7")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, _SIZE[0] * 2, 182), fill="#112F42")
    _text(draw, 30, 30, "CAMARGO  /  OPENSIM     •     3D", 15, "#8DD9D3", mono=True, bold=True)
    _text(draw, 30, 64, _TITLES[mode], 26, "white", bold=True)
    for j, (key, color) in enumerate(_SIDES.items()):
        x = 475 + j * 110
        _dot(draw, (x, 46), 8, color)
        _text(draw, x + 17, 46, "右侧 R" if key == "R" else "左侧 L", 18, "white")
    for rect in [(24, 112, 852, 542), (24, 558, 852, 786), (871, 112, 1416, 786)]:
        draw.rounded_rectangle(tuple(v * 2 for v in rect), radius=28, fill="white", outline=_LINE, width=2)
    _text(draw, 48, 144, "世界坐标", 21, bold=True)
    _text(draw, 895, 144, "跟随视图", 21, bold=True)
    label = "骨盆标记点均值" if mode == "measured" else "骨盆坐标系原点"
    _text(draw, 827, 145, f"固定相机    /    {label}轨迹", 16, _MUTED, "rm")
    subtitle = {
        "measured": "实心点   实测位置",
        "skeleton": "空心圆   关节中心",
        "overlay": "实心点   实测     /     空心菱形   虚拟",
    }
    _text(draw, 1392, 145, subtitle[mode], 16, _MUTED, "rm")
    for x, y, basis, scale, length, right in zip(
        [108, 945], [510, 752], bases, scales, [0.5, 0.2], [819, 1385], strict=True
    ):
        for axis, key, color in zip(basis, "XYZ", ["#9E4B39", "#227762", "#315A99"], strict=True):
            end = np.array([x, y - 18]) + axis[:2] * 40
            _line(draw, [[x, y - 18], end], color, 2)
            _text(draw, *(end + axis[:2] * 16), key, 14, color, "mm", bold=True)
        left = right - scale * length
        _line(draw, [(left, y - 5), (left, y + 2), (right, y + 2), (right, y - 5)], _INK, 2)
        _text(draw, (left + right) / 2, y - 18, f"{length:g} m", 14, _MUTED, "mm", mono=True)
    x0, y0, x1, y1 = _CHART
    _text(draw, 48, 589, label, 19, bold=True)
    _text(draw, 48, 623, "Y  高度 (m)", 15, _MUTED)
    _text(draw, x1, 623, "Header 时间 (s)", 15, _MUTED, "rm")
    height = ref[:, 1]
    low, high = np.floor(height.min() * 10) / 10, np.ceil(height.max() * 10) / 10
    high = max(low + 0.1, high)
    for y, tick in zip(np.linspace(y0, y1, 3), np.linspace(high, low, 3), strict=True):
        _line(draw, [(x0, y), (x1, y)], _LINE)
        _text(draw, x0 - 12, y, f"{tick:.2f}", 14, _MUTED, "rm", mono=True)
    for x, tick in zip(np.linspace(x0, x1, 5), np.linspace(time[0], time[-1], 5), strict=True):
        _text(draw, x, y1 + 24, f"{tick:.2f}", 14, _MUTED, "mm", mono=True)
    chart = np.column_stack(
        (
            np.interp(time, [time[0], time[-1]], [x0, x1]),
            np.interp(height, [low, high], [y1, y0]),
        )
    )
    _line(draw, chart, _ACCENT, 2)
    return image, chart


def _draw_frame(draw, mode, points, marker_sides, edges, joint_count, close):
    """Draw the two representations without independently fitting either of them."""
    if mode != "measured":
        for i, j, color, width in sorted(edges, key=lambda edge: points[edge[0], 2] + points[edge[1], 2]):
            _line(draw, points[[i, j]], "white", width + 2)
            _line(draw, points[[i, j]], color, width if close else width * 0.63)
        for i, p in enumerate(points[:joint_count]):
            _dot(draw, p, 6 if close else 4, _SIDES["R" if i < joint_count / 2 else "L"], "joint")
    if mode != "skeleton":
        measured, predicted = np.split(points[joint_count + 2 : -1], 2)
        if mode == "overlay":
            for p, q in zip(measured, predicted, strict=True):
                if np.isfinite(p).all():
                    _line(draw, [p, q], "#747889", 1.5)
        for i in np.argsort(measured[:, 2]):
            if np.isfinite(measured[i]).all():
                _dot(draw, measured[i], 5.8 if close else 4.5, marker_sides[i])
        if mode == "overlay":
            for i in np.argsort(predicted[:, 2]):
                _dot(draw, predicted[i], 8 if close else 6, marker_sides[i], "diamond")


def _scene(data, mode):
    model = dict(zip(data["body_names"], data["body_positions"].swapaxes(0, 1), strict=True))
    joints = dict(
        zip(data["joint_center_names"], data["joint_center_positions"].swapaxes(0, 1), strict=True)
    )
    nodes, edges = [], []
    for side in ("r", "l"):
        first = len(nodes)
        nodes.extend(joints[f"{key}_{side}"] for key in ("hip", "knee", "ankle", "subtalar", "mtp"))
        for offset, width in enumerate([12, 10, 6, 7]):
            edges.append((first + offset, first + offset + 1, _SIDES[side.upper()], width))
    joint_count = len(nodes)
    nodes.extend([model["pelvis"], model["torso"]])
    edges.extend([(0, 5, _INK, 6), (0, 10, _INK, 4), (5, 10, _INK, 4), (10, 11, _INK, 5)])
    measured = np.where(data["valid_mask"][:, :, None], data["measured_markers"], np.nan)
    ref = model["pelvis"]
    if mode == "measured":
        names = list(data["marker_names"])
        ids = [names.index(f"{s}_{loc}") for s in "RL" for loc in ("ASIS", "PSIS")]
        ref = np.nanmean(measured[:, ids], axis=1)
        if not np.isfinite(ref).all():
            raise ValueError(
                "Need at least one measured pelvis marker at each frame for close-up tracking"
            )
    points = np.concatenate(
        (np.stack(nodes, axis=1), measured, data["predicted_markers"], ref[:, None]), axis=1
    )
    bases = [_basis(ref, 15, 10), _basis(ref, 42, 16)]
    world, wide_scale = _project(points, 0, bases[0], (64, 176, 815, 430))
    close, zoom_scale = _project(points, ref[:, None], bases[1], (910, 208, 1377, 665))
    return ref, world, close, joint_count, edges, bases, [wide_scale, zoom_scale]


def _frames(data, mode, indices, errors):
    time = data["timestamps"]
    ref, world, close, n, edges, bases, scales = _scene(data, mode)
    background, chart = _backdrop(mode, time, ref, bases, scales)
    _line(ImageDraw.Draw(background), world[:, -1], "#B8CCD3", 1.5)
    colors = [_SIDES.get(name.split("_")[0], _INK) for name in data["marker_names"]]
    for i in indices:
        image = background.copy()
        draw = ImageDraw.Draw(image)
        _text(draw, 800, 45, f"Header {time[i]:8.3f} s", 23, "white", mono=True)
        _text(draw, 1407, 45, f"Frame {i:04d} / {len(time) - 1:04d}", 23, "white", "rm", mono=True)
        _line(draw, [(0, 89), (_SIZE[0] * i / (len(time) - 1), 89)], "#41CBC2", 4)
        xyz = "   ".join(f"{key} {value:+.3f}" for key, value in zip("XYZ", ref[i], strict=True))
        _text(draw, 818, 590, xyz + " m", 18, _INK, "rm", mono=True)
        _line(draw, [(chart[i, 0], _CHART[1]), (chart[i, 0], _CHART[3])], _INK)
        _dot(draw, chart[i], 5, _ACCENT)
        if i:
            _line(draw, world[: i + 1, -1], _ACCENT, 2)
        _draw_frame(draw, mode, world[i], colors, edges, n, False)
        _draw_frame(draw, mode, close[i], colors, edges, n, True)
        if mode == "overlay" and np.isfinite(errors[i]).any():
            k = np.nanargmax(errors[i])
            peak = errors[i, k] * 1000
            if peak > 40:
                observed = close[i, n + 2 + k, :2]
                virtual = close[i, n + 2 + len(colors) + k, :2]
                _line(draw, [observed, virtual], _ALERT, 2)
                for x, y in [observed, virtual]:
                    draw.ellipse(
                        ((x - 11) * 2, (y - 11) * 2, (x + 11) * 2, (y + 11) * 2), outline=_ALERT, width=3
                    )
            _text(
                draw,
                1144,
                693,
                f"帧内最大误差    {data['marker_names'][k]}    {peak:.1f} mm",
                17,
                _ALERT if peak > 40 else _INK,
                "mm",
                bold=True,
            )
        yield image.resize(_SIZE, Image.Resampling.BOX).tobytes()


def render_all(data: dict[str, np.ndarray], folder: Path, fps: float = 40):
    """Render silent MP4s with common source indices and an unmodified time axis."""
    folder.mkdir(parents=True, exist_ok=True)
    errors = np.linalg.norm(data["measured_markers"] - data["predicted_markers"], axis=2)
    errors[~data["valid_mask"]] = np.nan
    indices = _sample_indices(data["timestamps"], fps, errors)
    np.savetxt(
        folder / "source_frames.csv",
        np.column_stack(
            (np.arange(len(indices)), np.arange(len(indices)) / fps, indices, data["timestamps"][indices])
        ),
        header="video_frame,playback_s,source_frame,header_s",
        comments="",
        delimiter=",",
        fmt=["%d", "%.9f", "%d", "%.9f"],
    )
    with TemporaryDirectory(dir=folder) as directory:
        for mode in _TITLES:
            output = Path(directory) / f"{mode}.mp4"
            writer = imageio_ffmpeg.write_frames(
                str(output),
                _SIZE,
                fps=fps,
                codec="libx264",
                macro_block_size=2,
                output_params=["-crf", "16", "-preset", "veryfast", "-movflags", "+faststart"],
                quality=None,
            )
            writer.send(None)
            try:
                for frame in _frames(data, mode, indices, errors):
                    writer.send(frame)
            finally:
                writer.close()
            subprocess.run(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-v",
                    "error",
                    "-xerror",
                    "-i",
                    str(output),
                    "-f",
                    "null",
                    "-",
                ],
                check=True,
            )
        for output in Path(directory).glob("*.mp4"):
            output.replace(folder / output.name)
