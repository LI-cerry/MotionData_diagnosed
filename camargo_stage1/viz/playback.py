"""Unified timestamp-driven playback controller (no motion interpolation or truncation)."""

import numpy as np


def export_frame_indices(
    timestamps: np.ndarray,
    export_fps: float,
    errors_mm: np.ndarray | None = None,
) -> np.ndarray:
    """Map uniform export ticks onto nearest real source frames, preserving peak-error frame.

    Strictly distinguishes source sample rate from video export rate without altering source data.
    """
    t = np.asarray(timestamps, dtype=np.float64)
    if export_fps <= 0 or len(t) < 2 or not np.all(np.isfinite(t)) or not np.all(np.diff(t) > 0):
        raise ValueError("Expected strictly increasing finite timestamps and positive export_fps")
    duration = t[-1] - t[0] + float(np.median(np.diff(t)))
    ticks = t[0] + np.arange(max(1, round(duration * export_fps))) / export_fps
    indices = np.searchsorted((t[:-1] + t[1:]) * 0.5, ticks)
    indices = np.clip(indices, 0, len(t) - 1)
    if errors_mm is not None and np.isfinite(errors_mm).any():
        peak_frame = int(np.nanargmax(errors_mm) // errors_mm.shape[1])
        indices[int(np.argmin(np.abs(ticks - t[peak_frame])))] = peak_frame
    return indices.astype(np.int64)


class PlaybackController:
    """Controls real-time playback over real source timestamps without interpolating poses."""

    SPEED_PRESETS = (0.25, 0.5, 1.0, 1.5, 2.0)

    def __init__(
        self,
        timestamps: np.ndarray,
        *,
        speed: float = 1.0,
        loop: bool = True,
        playing: bool = False,
    ):
        t = np.asarray(timestamps, dtype=np.float64)
        if t.ndim != 1 or len(t) < 2 or not np.all(np.isfinite(t)) or not np.all(np.diff(t) > 0):
            raise ValueError("PlaybackController requires >= 2 strictly increasing finite timestamps")
        if speed <= 0 or not np.isfinite(speed):
            raise ValueError(f"Expected positive finite speed, got {speed}")

        self.timestamps = t
        self._midpoints = (t[:-1] + t[1:]) * 0.5
        self.time_start_s = float(t[0])
        self.time_end_s = float(t[-1])
        self.duration_s = float(t[-1] - t[0])
        self.source_sample_rate_hz = float(1.0 / np.mean(np.diff(t)))

        self.playback_speed = float(speed)
        self.loop = bool(loop)
        self.playing = bool(playing)
        self.playhead_time_s = self.time_start_s
        self.current_frame_index = 0

    @property
    def num_frames(self) -> int:
        return len(self.timestamps)

    @property
    def current_timestamp_s(self) -> float:
        return float(self.timestamps[self.current_frame_index])

    def _time_to_index(self, time_s: float) -> int:
        return int(np.clip(np.searchsorted(self._midpoints, time_s), 0, len(self.timestamps) - 1))

    def play(self) -> None:
        self.playing = True

    def pause(self) -> None:
        self.playing = False

    def toggle_play(self) -> bool:
        self.playing = not self.playing
        return self.playing

    def set_loop(self, enabled: bool) -> None:
        self.loop = bool(enabled)

    def set_speed(self, speed: float) -> float:
        if speed <= 0 or not np.isfinite(speed):
            raise ValueError(f"Expected positive finite speed, got {speed}")
        self.playback_speed = float(speed)
        return self.playback_speed

    def seek_frame(self, index: int) -> int:
        if self.loop:
            idx = int(index) % self.num_frames
        else:
            idx = int(np.clip(index, 0, self.num_frames - 1))
        self.current_frame_index = idx
        self.playhead_time_s = float(self.timestamps[idx])
        return idx

    def step(self, delta: int) -> int:
        self.pause()
        return self.seek_frame(self.current_frame_index + int(delta))

    def seek_time(self, time_s: float) -> int:
        if self.loop and self.duration_s > 0:
            span = self.duration_s
            rel = (float(time_s) - self.time_start_s) % span
            t = self.time_start_s + rel
        else:
            t = float(np.clip(time_s, self.time_start_s, self.time_end_s))
        self.playhead_time_s = t
        self.current_frame_index = self._time_to_index(t)
        return self.current_frame_index

    def seek_fraction(self, fraction: float) -> int:
        u = float(np.clip(fraction, 0.0, 1.0))
        return self.seek_time(self.time_start_s + u * self.duration_s)

    def advance(self, wall_dt_s: float) -> int:
        """Advance playhead by wall_dt_s * playback_speed and select nearest real frame."""
        if not self.playing or wall_dt_s <= 0:
            return self.current_frame_index
        next_t = self.playhead_time_s + float(wall_dt_s) * self.playback_speed
        if next_t > self.time_end_s:
            if self.loop and self.duration_s > 0:
                dt_end = float(np.median(np.diff(self.timestamps)))
                cycle = self.duration_s + dt_end
                rel = (next_t - self.time_start_s) % cycle
                next_t = min(self.time_start_s + rel, self.time_end_s)
            else:
                next_t = self.time_end_s
                self.playing = False
        self.playhead_time_s = next_t
        self.current_frame_index = self._time_to_index(next_t)
        return self.current_frame_index
