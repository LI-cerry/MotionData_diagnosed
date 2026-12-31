"""Stage 3 dual-viewport renderer (fixed world view + pelvis-following view) & interactive viewer.

Both viewports consume the exact same MotionFrame in OpenSim Ground coordinates (m, Y-up).
Camera following shifts ONLY the follow camera eye/target — never bone or marker coordinates.
"""

from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

import glfw
import imageio_ffmpeg
import numpy as np
from OpenGL import GL
from PIL import Image, ImageDraw, ImageFont

from .config import (
    DEFAULT_FOLLOW_PELVIS_HEADING,
    MARKER_COLORS_HEX,
    PELVIS_TRAIL_ACTIVE_HEX,
    RESIDUAL_HIGHLIGHT_HEX,
)
from .geometry import LoadedModelGeometries
from .kinematics import KinematicsProvider, MotionFrame
from .playback import PlaybackController, export_frame_indices
from .renderer import (
    GpuTrajectory,
    RenderOptions,
    StaticBoneRenderer,
    look_at,
    ortho_matrix,
    perspective_matrix,
)

# Composite layout (1440 x 810, matching scientific clean style of Stage 1.1)
CANVAS_W, CANVAS_H = 1440, 810
# OpenGL viewport rectangles (x, y_gl_from_bottom, w, h)
WORLD_RECT_PX = (24, 108, 720, 412)   # top-left in screen space: (24, 108)-(744, 520) -> y_gl = 810 - 520 = 290
WORLD_VP = (24, CANVAS_H - 520, 720, 412)
FOLLOW_TOP_BOTTOM = (764, 108, 1416, 738)
FOLLOW_VP = (764, CANVAS_H - 738, 652, 630)
CHART_BOX = (92, 594, 718, 696)


@lru_cache(maxsize=24)
def _font(size: int, bold: bool = False, mono: bool = False):
    if mono:
        candidates = ["DejaVuSansMono-Bold.ttf", "DejaVuSansMono.ttf"] if bold else ["DejaVuSansMono.ttf"]
    else:
        candidates = ["DejaVuSans-Bold.ttf", "NotoSansCJK-Bold.ttc"] if bold else ["DejaVuSans.ttf", "NotoSansCJK-Regular.ttc"]
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _principal_travel_axis(pelvis_trajectory: np.ndarray) -> np.ndarray:
    """Horizontal principal travel direction (XZ plane, unit vector), invariant to short turns."""
    xz = pelvis_trajectory[:, [0, 2]]
    centered = xz - np.mean(xz, axis=0)
    if float(np.linalg.norm(centered)) < 1e-6:
        return np.array([0.0, 0.0, 1.0])
    direction = np.linalg.svd(centered, full_matrices=False)[2][0]
    along = (xz - xz[0]) @ direction
    if along[int(np.argmax(np.abs(along)))] < 0:
        direction = -direction
    v = np.array([direction[0], 0.0, direction[1]], dtype=np.float64)
    return v / np.linalg.norm(v)


def _heading_from_pelvis(pelvis_rotation: np.ndarray) -> np.ndarray:
    """Forward unit vector from pelvis local +X projected onto XZ plane."""
    fwd = pelvis_rotation[:, 0].copy()
    fwd[1] = 0.0
    n = float(np.linalg.norm(fwd))
    return fwd / n if n > 1e-6 else np.array([1.0, 0.0, 0.0])


@dataclass
class CameraState:
    view_matrix: np.ndarray
    proj_matrix: np.ndarray
    eye: np.ndarray
    target: np.ndarray
    scale_px_per_m: float
    world_rect: tuple[int, int, int, int]


class DualCameraRig:
    """Manages fixed World camera and pelvis-following camera sharing identical world coords."""

    PRESET_ANGLES = {
        "front": (0.0, 4.0),
        "back": (180.0, 4.0),
        "right": (90.0, 4.0),
        "side": (90.0, 4.0),
        "left": (-90.0, 4.0),
        "three_quarter": (38.0, 14.0),
    }

    def __init__(
        self,
        pelvis_trajectory: np.ndarray,
        world_rect: tuple[int, int, int, int] = WORLD_VP,
        follow_rect: tuple[int, int, int, int] = FOLLOW_VP,
        *,
        projection: str = "ortho",
        follow_preset: str = "three_quarter",
        follow_pelvis_heading: bool = DEFAULT_FOLLOW_PELVIS_HEADING,
    ):
        self.pelvis_trajectory = np.asarray(pelvis_trajectory, dtype=np.float64)
        self.world_rect = world_rect
        self.follow_rect = follow_rect
        self.projection = projection
        self.follow_pelvis_heading = bool(follow_pelvis_heading)

        # Stable world travel axis for fixed world camera and default translation-only follow view
        self._travel_axis = _principal_travel_axis(self.pelvis_trajectory)
        self._base_travel_yaw = math.atan2(self._travel_axis[2], self._travel_axis[0])

        # Fixed world view bounds include full pelvis path plus human lower-limb & head margin
        p_lo = self.pelvis_trajectory.min(axis=0) - np.array([0.55, 1.02, 0.55])
        p_hi = self.pelvis_trajectory.max(axis=0) + np.array([0.55, 0.35, 0.55])
        p_lo[1] = min(p_lo[1], -0.05)  # keep y=0 ground grid cleanly framed
        self.world_center = 0.5 * (p_lo + p_hi)
        self.world_grid_center_xz = self.world_center[[0, 2]].copy()
        self.world_grid_half_extent = float(max(0.5 * (p_hi[0] - p_lo[0]), 0.5 * (p_hi[2] - p_lo[2]), 1.25))
        self._world_corners = np.array(
            [[x, y, z] for x in (p_lo[0], p_hi[0]) for y in (p_lo[1], p_hi[1]) for z in (p_lo[2], p_hi[2])],
            dtype=np.float64,
        )
        # Fixed oblique azimuth relative to principal travel axis
        self._world_yaw_rad = self._base_travel_yaw + math.radians(102.0)
        self._world_elev_rad = math.radians(16.0)

        # Follow camera interactive state
        self.follow_preset = follow_preset
        self.follow_yaw_deg = 0.0
        self.follow_elev_deg = 0.0
        self.follow_half_h = 0.68
        self.follow_vertical_offset = -0.36
        self.follow_pan = np.zeros(3, dtype=np.float64)
        self.set_follow_preset(follow_preset)

    def set_follow_preset(self, preset: str) -> None:
        if preset not in self.PRESET_ANGLES:
            raise ValueError(f"Unknown follow preset {preset!r}")
        self.follow_preset = preset
        self.follow_yaw_deg, self.follow_elev_deg = self.PRESET_ANGLES[preset]
        self.follow_pan[:] = 0.0

    def reset(self) -> None:
        self.follow_half_h = 0.68
        self.follow_vertical_offset = -0.36
        self.follow_pan[:] = 0.0
        self.set_follow_preset("three_quarter")

    def set_projection(self, projection: str) -> None:
        if projection not in ("ortho", "perspective"):
            raise ValueError(f"Expected 'ortho' or 'perspective', got {projection!r}")
        self.projection = projection

    def orbit(self, delta_yaw_deg: float, delta_elev_deg: float) -> None:
        self.follow_yaw_deg += float(delta_yaw_deg)
        self.follow_elev_deg = float(np.clip(self.follow_elev_deg + delta_elev_deg, -75.0, 80.0))

    def zoom(self, factor: float) -> None:
        self.follow_half_h = float(np.clip(self.follow_half_h * factor, 0.16, 2.5))

    def world_camera(self, projection: str | None = None) -> CameraState:
        """Strictly fixed camera across all frames (never follows pelvis)."""
        proj = projection or self.projection
        _, _, vw, vh = self.world_rect
        aspect = vw / vh
        world_up = np.array([0.0, 1.0, 0.0])
        horiz = np.array([math.cos(self._world_yaw_rad), 0.0, math.sin(self._world_yaw_rad)])
        cam_dir = math.cos(self._world_elev_rad) * horiz + math.sin(self._world_elev_rad) * world_up
        cam_dir /= np.linalg.norm(cam_dir)

        rot = look_at(self.world_center + cam_dir * 5.0, self.world_center, world_up)[:3, :3]
        cam_pts = (rot @ (self._world_corners - self.world_center).T).T
        span_x = float(np.ptp(cam_pts[:, 0]))
        span_y = float(np.ptp(cam_pts[:, 1]))
        half_h = max(span_y * 0.56, (span_x * 0.56) / aspect, 0.9)
        half_w = half_h * aspect
        radius = 0.5 * float(np.linalg.norm(self._world_corners.max(axis=0) - self._world_corners.min(axis=0)))

        if proj == "ortho":
            dist = max(radius * 3.5, 4.0)
            eye = self.world_center + cam_dir * dist
            V = look_at(eye, self.world_center, world_up)
            P = ortho_matrix(half_w, half_h, 0.1, dist * 3.5)
        else:
            fovy = 32.0
            dist = half_h / math.tan(math.radians(fovy) * 0.5) + radius * 0.6
            eye = self.world_center + cam_dir * dist
            V = look_at(eye, self.world_center, world_up)
            P = perspective_matrix(fovy, aspect, 0.1, dist * 4.0)

        scale_px_per_m = vh / (2.0 * half_h)
        return CameraState(V, P, eye, self.world_center.copy(), float(scale_px_per_m), self.world_rect)

    def follow_camera(self, frame: MotionFrame, projection: str | None = None, *, show_torso: bool = False) -> CameraState:
        """Follow camera shifting ONLY camera target/eye; MotionFrame world coords stay untouched."""
        proj = projection or self.projection
        _, _, vw, vh = self.follow_rect
        aspect = vw / vh
        world_up = np.array([0.0, 1.0, 0.0])

        if self.follow_pelvis_heading:
            fwd = _heading_from_pelvis(frame.pelvis_rotation)
        else:
            # Stable world-aligned orientation (translation-only follow)
            fwd = np.cross(world_up, self._travel_axis)
            fwd /= np.linalg.norm(fwd)

        right = np.cross(fwd, world_up)
        right /= np.linalg.norm(right)
        az = math.radians(self.follow_yaw_deg)
        el = math.radians(self.follow_elev_deg)
        horiz = math.cos(az) * fwd + math.sin(az) * right
        cam_dir = math.cos(el) * horiz + math.sin(el) * world_up
        cam_dir /= np.linalg.norm(cam_dir)

        v_off = -0.04 if show_torso else self.follow_vertical_offset
        half_h = max(self.follow_half_h, 1.02) if show_torso else self.follow_half_h
        half_w = half_h * aspect
        target = frame.pelvis_position + np.array([0.0, v_off, 0.0]) + self.follow_pan

        if proj == "ortho":
            dist = 3.2
            eye = target + cam_dir * dist
            V = look_at(eye, target, world_up)
            P = ortho_matrix(half_w, half_h, 0.05, 12.0)
        else:
            fovy = 30.0
            dist = half_h / math.tan(math.radians(fovy) * 0.5)
            eye = target + cam_dir * dist
            V = look_at(eye, target, world_up)
            P = perspective_matrix(fovy, aspect, 0.05, dist * 4.5)

        scale_px_per_m = vh / (2.0 * half_h)
        return CameraState(V, P, eye, target, float(scale_px_per_m), self.follow_rect)


class DualViewRenderer:
    """Renders synchronized World View + Follow View + Pelvis Y Chart + HUD Diagnostics."""

    def __init__(
        self,
        geometries: LoadedModelGeometries,
        provider: KinematicsProvider,
        *,
        options: RenderOptions | None = None,
        follow_preset: str = "three_quarter",
        follow_pelvis_heading: bool = DEFAULT_FOLLOW_PELVIS_HEADING,
        trial_label: str = "",
        samples: int = 4,
    ):
        self.geometries = geometries
        self.provider = provider
        self.options = options or RenderOptions(show_bones=True, show_markers=True, show_residuals=True)
        self.trial_label = trial_label or provider.npz_path.parent.name
        self.rig = DualCameraRig(
            provider.pelvis_trajectory,
            projection=self.options.projection,
            follow_preset=follow_preset,
            follow_pelvis_heading=follow_pelvis_heading,
        )
        self.gl = StaticBoneRenderer(geometries, width=CANVAS_W, height=CANVAS_H, samples=samples, visible=False)
        self.trail_gpu: GpuTrajectory = self.gl.create_trajectory_buffer(provider.pelvis_trajectory)
        self._backdrop, self._chart_pts = self._build_static_backdrop()

    def __enter__(self) -> "DualViewRenderer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        glfw.make_context_current(self.gl._window)
        self.trail_gpu.delete()
        self.gl.close()

    def _build_static_backdrop(self) -> tuple[Image.Image, np.ndarray]:
        bg = Image.new("RGB", (CANVAS_W, CANVAS_H), "#EEF3F6")
        draw = ImageDraw.Draw(bg)
        # Top header bar
        draw.rectangle((0, 0, CANVAS_W, 74), fill="#13293D")
        draw.text((24, 24), "OPENSIM ANATOMICAL RECONSTRUCTION", fill="#8DD9D3", font=_font(12, bold=True, mono=True), anchor="lm")
        draw.text((24, 50), self.trial_label, fill="#FFFFFF", font=_font(20, bold=True), anchor="lm")

        # Card frames
        for rect in ((24, 82, 744, 520), (24, 534, 744, 738), (764, 82, 1416, 738)):
            draw.rounded_rectangle(rect, radius=10, fill="#FFFFFF", outline="#D6E0E8", width=1)
        draw.text((38, 95), "World View (Fixed Camera · Full Pelvis Trajectory · Ground y=0)", fill="#1E293B", font=_font(13, bold=True), anchor="lm")
        draw.text((778, 95), "Follow View (Primary · Same MotionFrame · Pelvis Tracked)", fill="#1E293B", font=_font(13, bold=True), anchor="lm")

        # Bottom diagnostic bar
        draw.rounded_rectangle((24, 750, 1416, 798), radius=8, fill="#FFFFFF", outline="#D6E0E8", width=1)

        # Pelvis height chart (static curve drawn once)
        x0, y0, x1, y1 = CHART_BOX
        t = self.provider.timestamps
        height = self.provider.pelvis_trajectory[:, 1]
        low = math.floor(float(height.min()) * 10.0) / 10.0
        high = max(low + 0.1, math.ceil(float(height.max()) * 10.0) / 10.0)
        draw.text((38, 554), "Pelvis Height Y (m) vs Header Time (s)", fill="#1E293B", font=_font(13, bold=True), anchor="lm")
        for y, tick in zip(np.linspace(y0, y1, 3), np.linspace(high, low, 3), strict=True):
            draw.line([(x0, y), (x1, y)], fill="#E2E8F0", width=1)
            draw.text((x0 - 8, y), f"{tick:.2f}", fill="#64748B", font=_font(11, mono=True), anchor="rm")
        for x, tick in zip(np.linspace(x0, x1, 5), np.linspace(t[0], t[-1], 5), strict=True):
            draw.text((x, y1 + 14), f"{tick:.2f}", fill="#64748B", font=_font(11, mono=True), anchor="mm")
        chart_pts = np.column_stack((
            np.interp(t, [t[0], t[-1]], [x0, x1]),
            np.interp(height, [low, high], [y1, y0]),
        ))
        draw.line(chart_pts.ravel().tolist(), fill=PELVIS_TRAIL_ACTIVE_HEX, width=2)
        return bg, chart_pts

    def _draw_scale_bar(
        self,
        draw: ImageDraw.ImageDraw,
        right_px: int,
        bottom_px: int,
        scale_px_per_m: float,
        length_m: float,
    ) -> None:
        bar_px = scale_px_per_m * length_m
        left_px = right_px - bar_px
        draw.line([(left_px, bottom_px - 6), (left_px, bottom_px), (right_px, bottom_px), (right_px, bottom_px - 6)], fill="#334155", width=2)
        draw.text(((left_px + right_px) * 0.5, bottom_px - 14), f"{length_m:g} m", fill="#475569", font=_font(11, mono=True), anchor="mm")

    def _draw_hud_labels(self, draw: ImageDraw.ImageDraw, V: np.ndarray, vp: tuple[int, int, int, int], size_px: int) -> None:
        for key, px, py, rgb in self.gl.hud_axis_label_positions(V, vp, size_px, CANVAS_H):
            draw.text((px, py), key, fill=rgb, font=_font(11, bold=True), anchor="mm")

    def render_gl_only(self, frame: MotionFrame, options: RenderOptions | None = None) -> tuple[CameraState, CameraState]:
        """Pure GPU dual-viewport draw from ONE MotionFrame (used for benchmarking and compositing)."""
        opts = options or self.options
        cam_w = self.rig.world_camera(opts.projection)
        cam_f = self.rig.follow_camera(frame, opts.projection, show_torso=opts.show_torso)

        self.gl.bind_render_target()
        self.gl.clear_target()
        active_cnt = (frame.frame_index + 1) if frame.frame_index is not None else 0
        self.gl.render_into_viewport(
            frame,
            cam_w.world_rect,
            cam_w.view_matrix,
            cam_w.proj_matrix,
            cam_w.eye,
            opts,
            grid_center_xz=self.rig.world_grid_center_xz,
            grid_half_extent=self.rig.world_grid_half_extent,
            grid_step=0.5,
            pelvis_trail_gpu=self.trail_gpu,
            trail_active_count=active_cnt,
        )
        self.gl.render_into_viewport(
            frame,
            cam_f.world_rect,
            cam_f.view_matrix,
            cam_f.proj_matrix,
            cam_f.eye,
            opts,
            grid_center_xz=frame.pelvis_position[[0, 2]],
            grid_half_extent=1.0,
            grid_step=0.25,
        )
        return cam_w, cam_f

    def render_frame(
        self,
        frame: MotionFrame,
        *,
        options: RenderOptions | None = None,
        playback_speed: float = 1.0,
    ) -> Image.Image:
        """Render synchronized 1440x810 composite using a single shared MotionFrame."""
        opts = options or self.options
        cam_w, cam_f = self.render_gl_only(frame, opts)
        gl_img = self.gl.read_framebuffer_image()

        canvas = self._backdrop.copy()
        # Paste the two rendered OpenGL viewports cleanly into their cards
        w_crop = gl_img.crop((24, 108, 744, 520))
        f_crop = gl_img.crop((764, 108, 1416, 738))
        canvas.paste(w_crop, (24, 108))
        canvas.paste(f_crop, (764, 108))

        draw = ImageDraw.Draw(canvas)
        idx = frame.frame_index if frame.frame_index is not None else 0
        n_frames = self.provider.num_frames
        t_s = frame.timestamp if frame.timestamp is not None else 0.0

        # Header readouts & progress bar
        mode_tag = f"{opts.projection.upper()}  |  {self.rig.follow_preset}  |  {'Heading' if self.rig.follow_pelvis_heading else 'Trans-only'}  |  {playback_speed:g}x"
        draw.text((760, 24), f"Source {self.provider.sample_rate_hz:.1f} Hz   |   {mode_tag}", fill="#CBD5E1", font=_font(12, mono=True), anchor="lm")
        draw.text(
            (1416, 48),
            f"Header {t_s:7.3f} s   |   Frame {idx:04d} / {n_frames - 1:04d}",
            fill="#FFFFFF",
            font=_font(17, bold=True, mono=True),
            anchor="rm",
        )
        prog_w = int(round(CANVAS_W * (idx / max(1, n_frames - 1))))
        draw.rectangle((0, 71, prog_w, 74), fill="#41CBC2")

        # HUD axis labels & scale bars
        if opts.show_axes:
            self._draw_hud_labels(draw, cam_w.view_matrix, cam_w.world_rect, opts.hud_gizmo_size_px)
            self._draw_hud_labels(draw, cam_f.view_matrix, cam_f.world_rect, opts.hud_gizmo_size_px)
        self._draw_scale_bar(draw, 730, 506, cam_w.scale_px_per_m, 0.5)
        self._draw_scale_bar(draw, 1402, 724, cam_f.scale_px_per_m, 0.2)

        # Pelvis chart cursor & XYZ readout
        x0, y0, x1, y1 = CHART_BOX
        px, py = self._chart_pts[idx]
        draw.line([(px, y0), (px, y1)], fill="#334155", width=1)
        draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=PELVIS_TRAIL_ACTIVE_HEX, outline="#FFFFFF", width=1)
        p_xyz = frame.pelvis_position
        draw.text(
            (728, 554),
            f"Pelvis XYZ: {p_xyz[0]:+.3f}, {p_xyz[1]:+.3f}, {p_xyz[2]:+.3f} m",
            fill="#334155",
            font=_font(12, mono=True),
            anchor="rm",
        )

        # Bottom diagnostic strip
        rmse_txt = f"{frame.frame_rmse_mm:.2f} mm" if frame.frame_rmse_mm is not None else "N/A"
        if frame.frame_max_error_mm is not None:
            max_txt = f"{frame.frame_max_error_mm:.2f} mm ({frame.frame_max_marker})"
            max_color = RESIDUAL_HIGHLIGHT_HEX if frame.frame_max_error_mm > opts.residual_threshold_mm else "#1E293B"
        else:
            max_txt, max_color = "N/A", "#1E293B"
        cond = frame.condition_label or "—"
        draw.text(
            (38, 774),
            f"Condition: {cond}   |   Valid Markers: {frame.valid_marker_count}/{frame.total_marker_count}   |   RMSE: {rmse_txt}   |   Max: ",
            fill="#1E293B",
            font=_font(13, mono=True),
            anchor="lm",
        )
        # Measure prefix width so max error highlights cleanly
        prefix = f"Condition: {cond}   |   Valid Markers: {frame.valid_marker_count}/{frame.total_marker_count}   |   RMSE: {rmse_txt}   |   Max: "
        bbox = draw.textbbox((38, 774), prefix, font=_font(13, mono=True), anchor="lm")
        draw.text((bbox[2], 774), max_txt, fill=max_color, font=_font(13, bold=True, mono=True), anchor="lm")
        draw.text(
            (1402, 774),
            f"Measured ● 5mm   Virtual ◎ 7mm   L {MARKER_COLORS_HEX['L']}   R {MARKER_COLORS_HEX['R']}",
            fill="#475569",
            font=_font(12),
            anchor="rm",
        )
        return canvas

    def benchmark(self, frame_indices: list[int] | np.ndarray) -> dict:
        """Benchmark CPU MotionFrame fetch, pure GPU dual-viewport draw, and full readback+HUD composite."""
        fetch_ms, gpu_ms, full_ms = [], [], []
        # Warm-up
        warm = self.provider.get_frame(int(frame_indices[0]))
        self.render_gl_only(warm)
        GL.glFinish()

        for raw_i in frame_indices:
            i = int(raw_i)
            t0 = time.perf_counter()
            mf = self.provider.get_frame(i)
            t1 = time.perf_counter()
            self.render_gl_only(mf)
            GL.glFinish()
            t2 = time.perf_counter()
            fetch_ms.append((t1 - t0) * 1000.0)
            gpu_ms.append((t2 - t1) * 1000.0)

        # Sample full offscreen composite + readback cost (subset up to 60 frames)
        sample_full = list(frame_indices[: min(60, len(frame_indices))])
        for raw_i in sample_full:
            t0 = time.perf_counter()
            mf = self.provider.get_frame(int(raw_i))
            self.render_frame(mf)
            t1 = time.perf_counter()
            full_ms.append((t1 - t0) * 1000.0)

        def stats(vals: list[float]) -> dict:
            a = np.asarray(vals, dtype=np.float64)
            mean_ms = float(a.mean())
            return {
                "n_frames": int(len(a)),
                "mean_ms": mean_ms,
                "median_ms": float(np.median(a)),
                "p95_ms": float(np.percentile(a, 95)),
                "max_ms": float(np.max(a)),
                "avg_fps": float(1000.0 / mean_ms) if mean_ms > 0 else 0.0,
            }

        gpu_s = stats(gpu_ms)
        fetch_s = stats(fetch_ms)
        full_s = stats(full_ms)
        interactive_mean = fetch_s["mean_ms"] + gpu_s["mean_ms"]
        return {
            "cpu_motion_frame_fetch": fetch_s,
            "gpu_dual_viewport_draw": gpu_s,
            "interactive_total_no_readback": {
                "mean_ms": interactive_mean,
                "avg_fps": float(1000.0 / interactive_mean) if interactive_mean > 0 else 0.0,
            },
            "offline_readback_plus_hud_composite": full_s,
        }

    def export_video(self, output_mp4: Path, export_fps: float = 40.0) -> dict:
        """Export full sequence using existing imageio_ffmpeg + ffmpeg -xerror validation."""
        output_mp4 = Path(output_mp4)
        output_mp4.parent.mkdir(parents=True, exist_ok=True)
        indices = export_frame_indices(self.provider.timestamps, export_fps, self.provider.errors_mm)
        csv_path = output_mp4.with_name(f"{output_mp4.stem}_frames.csv")
        np.savetxt(
            csv_path,
            np.column_stack((
                np.arange(len(indices)),
                np.arange(len(indices)) / export_fps,
                indices,
                self.provider.timestamps[indices],
            )),
            header="video_frame,playback_s,source_frame,header_s",
            comments="",
            delimiter=",",
            fmt=["%d", "%.9f", "%d", "%.9f"],
        )
        t0 = time.perf_counter()
        with TemporaryDirectory(dir=output_mp4.parent) as tmp_dir:
            tmp_mp4 = Path(tmp_dir) / output_mp4.name
            writer = imageio_ffmpeg.write_frames(
                str(tmp_mp4),
                (CANVAS_W, CANVAS_H),
                fps=export_fps,
                codec="libx264",
                macro_block_size=2,
                output_params=["-crf", "16", "-preset", "veryfast", "-movflags", "+faststart"],
                quality=None,
            )
            writer.send(None)
            try:
                for idx in indices:
                    mf = self.provider.get_frame(int(idx))
                    img = self.render_frame(mf)
                    writer.send(img.tobytes())
            finally:
                writer.close()
            subprocess.run(
                [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-xerror", "-i", str(tmp_mp4), "-f", "null", "-"],
                check=True,
            )
            tmp_mp4.replace(output_mp4)
        elapsed = time.perf_counter() - t0
        return {
            "output_mp4": str(output_mp4),
            "frame_map_csv": str(csv_path),
            "video_frames": int(len(indices)),
            "export_fps": float(export_fps),
            "source_sample_rate_hz": self.provider.sample_rate_hz,
            "size_bytes": int(output_mp4.stat().st_size),
            "encode_wall_s": float(elapsed),
            "effective_export_fps": float(len(indices) / elapsed) if elapsed > 0 else 0.0,
        }


def run_interactive_viewer(
    geometries: LoadedModelGeometries,
    provider: KinematicsProvider,
    *,
    speed: float = 1.0,
    loop: bool = True,
) -> None:
    """Interactive live GLFW dual-viewport player (Space/Left/Right/[/]/L/1-5/P/H/T/S/M/E/G/R)."""
    opts = RenderOptions(show_bones=True, show_markers=True, show_residuals=True)
    rig = DualCameraRig(provider.pelvis_trajectory, world_rect=(0, 0, 640, 720), follow_rect=(640, 0, 640, 720))
    ctrl = PlaybackController(provider.timestamps, speed=speed, loop=loop, playing=True)
    drag = {"active": False, "last_x": 0.0, "last_y": 0.0}

    with StaticBoneRenderer(geometries, width=1280, height=720, samples=4, visible=True, title="OpenSim Dual Viewer") as gl:
        trail_gpu = gl.create_trajectory_buffer(provider.pelvis_trajectory)
        win = gl._window

        def on_key(_w, key, _sc, action, _mods):
            if action not in (glfw.PRESS, glfw.REPEAT):
                return
            if key == glfw.KEY_SPACE and action == glfw.PRESS:
                ctrl.toggle_play()
            elif key == glfw.KEY_LEFT:
                ctrl.step(-1)
            elif key == glfw.KEY_RIGHT:
                ctrl.step(+1)
            elif key == glfw.KEY_LEFT_BRACKET and action == glfw.PRESS:
                ctrl.set_speed(max(0.125, ctrl.playback_speed * 0.5))
            elif key == glfw.KEY_RIGHT_BRACKET and action == glfw.PRESS:
                ctrl.set_speed(min(4.0, ctrl.playback_speed * 2.0))
            elif key == glfw.KEY_L and action == glfw.PRESS:
                ctrl.set_loop(not ctrl.loop)
            elif key == glfw.KEY_1 and action == glfw.PRESS:
                rig.set_follow_preset("front")
            elif key == glfw.KEY_2 and action == glfw.PRESS:
                rig.set_follow_preset("back")
            elif key == glfw.KEY_3 and action == glfw.PRESS:
                rig.set_follow_preset("left")
            elif key == glfw.KEY_4 and action == glfw.PRESS:
                rig.set_follow_preset("right")
            elif key == glfw.KEY_5 and action == glfw.PRESS:
                rig.set_follow_preset("three_quarter")
            elif key == glfw.KEY_P and action == glfw.PRESS:
                rig.set_projection("perspective" if rig.projection == "ortho" else "ortho")
            elif key == glfw.KEY_H and action == glfw.PRESS:
                rig.follow_pelvis_heading = not rig.follow_pelvis_heading
            elif key == glfw.KEY_T and action == glfw.PRESS:
                opts.show_torso = not opts.show_torso
            elif key == glfw.KEY_S and action == glfw.PRESS:
                opts.show_skeleton = not opts.show_skeleton
            elif key == glfw.KEY_M and action == glfw.PRESS:
                opts.show_markers = not opts.show_markers
            elif key == glfw.KEY_E and action == glfw.PRESS:
                opts.show_residuals = not opts.show_residuals
            elif key == glfw.KEY_G and action == glfw.PRESS:
                opts.show_world_origin_axes = not opts.show_world_origin_axes
            elif key == glfw.KEY_R and action == glfw.PRESS:
                rig.reset()
            elif key == glfw.KEY_ESCAPE and action == glfw.PRESS:
                glfw.set_window_should_close(win, True)

        def on_mouse_btn(_w, btn, action, _mods):
            if btn == glfw.MOUSE_BUTTON_LEFT:
                drag["active"] = action == glfw.PRESS
                drag["last_x"], drag["last_y"] = glfw.get_cursor_pos(win)

        def on_cursor(_w, x, y):
            if not drag["active"]:
                return
            dx = x - drag["last_x"]
            dy = y - drag["last_y"]
            drag["last_x"], drag["last_y"] = x, y
            rig.orbit(-dx * 0.35, dy * 0.30)

        def on_scroll(_w, _xo, yo):
            rig.zoom(0.9 if yo > 0 else 1.1)

        glfw.set_key_callback(win, on_key)
        glfw.set_mouse_button_callback(win, on_mouse_btn)
        glfw.set_cursor_pos_callback(win, on_cursor)
        glfw.set_scroll_callback(win, on_scroll)

        last_t = time.perf_counter()
        while not glfw.window_should_close(win):
            now = time.perf_counter()
            wall_dt = now - last_t
            last_t = now
            idx = ctrl.advance(wall_dt)
            mf = provider.get_frame(idx)
            fw, fh = glfw.get_framebuffer_size(win)
            gl.width, gl.height = fw, fh
            half = fw // 2
            rig.world_rect = (0, 0, half, fh)
            rig.follow_rect = (half, 0, fw - half, fh)

            cam_w = rig.world_camera(rig.projection)
            cam_f = rig.follow_camera(mf, rig.projection, show_torso=opts.show_torso)
            gl.bind_render_target()
            gl.clear_target()
            gl.render_into_viewport(
                mf, cam_w.world_rect, cam_w.view_matrix, cam_w.proj_matrix, cam_w.eye, opts,
                grid_center_xz=rig.world_grid_center_xz, grid_half_extent=rig.world_grid_half_extent,
                grid_step=0.5, pelvis_trail_gpu=trail_gpu, trail_active_count=idx + 1,
            )
            gl.render_into_viewport(
                mf, cam_f.world_rect, cam_f.view_matrix, cam_f.proj_matrix, cam_f.eye, opts,
                grid_center_xz=mf.pelvis_position[[0, 2]], grid_half_extent=1.0, grid_step=0.25,
            )
            glfw.set_window_title(
                win,
                f"Frame {idx}/{provider.num_frames - 1} | t={mf.timestamp:.3f}s | "
                f"{ctrl.playback_speed:g}x | RMSE={mf.frame_rmse_mm or 0:.2f}mm | "
                f"Max={mf.frame_max_error_mm or 0:.2f}mm ({mf.frame_max_marker or '-'})",
            )
            glfw.swap_buffers(win)
            glfw.poll_events()
        trail_gpu.delete()
