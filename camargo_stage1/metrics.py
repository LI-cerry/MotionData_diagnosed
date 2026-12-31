"""Native-frame marker consistency and unsmoothed kinematic differences."""

import csv
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def marker_errors(measured, predicted, valid):
    """Euclidean distance [mm] for corresponding world points [m], NaN at gaps."""
    measured, predicted = np.asarray(measured, float), np.asarray(predicted, float)
    valid = np.asarray(valid, bool)
    if measured.shape != predicted.shape or measured.shape != valid.shape + (3,) or valid.ndim != 2:
        raise ValueError("Expected paired markers [T, M, 3] and validity mask [T, M]")
    use = valid & np.isfinite(measured).all(-1) & np.isfinite(predicted).all(-1)
    result = np.full(valid.shape, np.nan)
    result[use] = np.linalg.norm(measured[use] - predicted[use], axis=-1) * 1000
    return result


def error_stats(errors, timestamps, names, frame_offset=0):
    """Pool individual observations without temporal or marker weighting."""
    values = errors[np.isfinite(errors)]
    stats = {
        "n_total": errors.size,
        "n_valid": values.size,
        "valid_ratio": values.size / errors.size if errors.size else None,
    }
    if not values.size:
        return {
            **stats,
            **dict.fromkeys(
                [
                    "mean_mm",
                    "rms_mm",
                    "median_mm",
                    "p95_mm",
                    "p99_mm",
                    "max_mm",
                    "max_frame",
                    "max_time_s",
                    "max_marker",
                ]
            ),
        }
    # First match in time order, then original marker order, in the event of ties.
    t, j = np.unravel_index(np.nanargmax(errors), errors.shape)
    median, p95, p99 = np.percentile(values, [50, 95, 99])
    return {
        **stats,
        "mean_mm": float(values.mean()),
        "rms_mm": float(np.sqrt(np.mean(values**2))),
        "median_mm": float(median),
        "p95_mm": float(p95),
        "p99_mm": float(p99),
        "max_mm": float(errors[t, j]),
        "max_frame": int(t) + frame_offset,
        "max_time_s": float(timestamps[t]),
        "max_marker": str(names[j]),
    }


def _csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _error_tables(data, folder, errors):
    ts = data["timestamps"]
    names = np.asarray(data["marker_names"], str)
    bodies = np.asarray(data["marker_bodies"], str)
    if bodies.shape != names.shape or len(names) != errors.shape[1] or len(set(names)) != len(names):
        raise ValueError("Each marker needs a unique name and its own body assignment")
    if not np.isin(bodies, data["body_names"]).all():
        raise ValueError("Unrecognized marker body")
    overall = error_stats(errors, ts, names)
    _csv(folder / "overall_metrics.csv", [overall])
    markers = {str(n): error_stats(errors[:, [j]], ts, names[[j]]) for j, n in enumerate(names)}
    _csv(
        folder / "marker_metrics.csv",
        [dict(marker=n, body=b, **markers[n]) for n, b in zip(names, bodies, strict=True)],
    )

    def group(mask):
        return error_stats(errors[:, mask], ts, names[mask])

    segments = {str(b): group(bodies == b) for b in data["body_names"]}
    _csv(folder / "segment_metrics.csv", [dict(body=b, **stats) for b, stats in segments.items()])
    parts = ("femur", "tibia", "talus", "calcn", "toes")
    sides = {
        side: group(np.isin(bodies, [f"{part}_{side[0]}" for part in parts])) for side in ("left", "right")
    }
    _csv(folder / "side_metrics.csv", [dict(side=s, **stats) for s, stats in sides.items()])
    _csv(
        folder / "frame_metrics.csv",
        [
            dict(frame=i, time_s=t, **error_stats(errors[i : i + 1], ts[i : i + 1], names, i))
            for i, t in enumerate(ts)
        ],
    )
    return {"overall": overall, "markers": markers, "segments": segments, "sides": sides}


def rotation_steps(rotations):
    """Principal relative rotation vectors [deg] in the common world frame."""
    matrices = np.asarray(rotations, float)
    if matrices.ndim != 4 or matrices.shape[-2:] != (3, 3) or not np.isfinite(matrices).all():
        raise ValueError("Expected finite [T,B,3,3] body rotation matrices")
    if (
        not np.allclose(matrices @ matrices.swapaxes(-2, -1), np.eye(3), atol=1e-6, rtol=0)
        or (np.linalg.det(matrices) <= 0).any()
    ):
        raise ValueError("Improper rotation matrix")
    relative = matrices[1:] @ matrices[:-1].swapaxes(-2, -1)
    vectors = Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec(degrees=True)
    return vectors.reshape(relative.shape[:2] + (3,))


def _rates(step, dt):
    """Interval velocities and accelerations from velocities at interval midpoints."""
    dt = dt.reshape((-1,) + (1,) * (step.ndim - 1))
    velocity = step / dt
    acceleration = np.diff(velocity, axis=0) / ((dt[1:] + dt[:-1]) / 2)
    return velocity, acceleration


def _pad(values, n):
    return np.pad(values, ((n, 0), (0, 0)), constant_values=np.nan)


def continuity(data):
    """Align interval measurements to the last contributing frame. No gap bridging."""
    ts = np.asarray(data["timestamps"], float)
    dt = np.diff(ts)
    if ts.ndim != 1 or len(ts) < 2 or not np.isfinite(ts).all() or (dt <= 0).any():
        raise ValueError("At least two strictly increasing finite timestamps are required")
    arrays = {}

    def vectors(prefix, steps, unit):
        velocity, acceleration = _rates(steps, dt)
        angular = "angular_" if unit == "deg" else ""
        arrays[f"{prefix}_{'rotation_' if angular else ''}step_{unit}"] = _pad(
            np.linalg.norm(steps, axis=-1), 1
        )
        arrays[f"{prefix}_{angular}speed_{unit}_s"] = _pad(np.linalg.norm(velocity, axis=-1), 1)
        # Norm after differencing vectors detects a change of direction at fixed speed.
        arrays[f"{prefix}_{angular}acceleration_{unit}_s2"] = _pad(
            np.linalg.norm(acceleration, axis=-1), 2
        )

    for prefix, key in (
        ("body", "body_positions"),
        ("measured", "measured_markers"),
        ("predicted", "predicted_markers"),
    ):
        points = np.asarray(data[key], float)
        names = data["body_names" if prefix == "body" else "marker_names"]
        if points.shape != (len(ts), len(names), 3):
            raise ValueError(f"Expected {key} [T, N, 3] in name order")
        if prefix == "measured":
            valid = data["valid_mask"] & np.isfinite(points).all(-1)
            points = np.where(valid[..., None], points, np.nan)
        vectors(prefix, np.diff(points, axis=0) * 1000, "mm")
    if np.shape(data["body_rotations"]) != (len(ts), len(data["body_names"]), 3, 3):
        raise ValueError("Body orientations must follow the positions in time and name order")
    vectors("body", rotation_steps(data["body_rotations"]), "deg")
    kinds = np.asarray(data["coordinate_types"])
    if kinds.ndim != 1 or not np.isin(kinds, ["rotational", "translational"]).all():
        raise ValueError("Coordinate type must be rotational or translational")
    angles = kinds == "rotational"
    q = np.asarray(data["coordinate_values"], float)
    if q.shape != (len(ts), len(angles)) or len(data["coordinate_names"]) != len(angles):
        raise ValueError("Expected [T,C] coordinate values in model order")
    changes = np.diff(q[:, angles], axis=0)
    # Shortest signed increments across angular wrap boundaries.
    degrees = np.full((len(dt), len(angles)), np.nan)
    degrees[:, angles] = np.rad2deg(np.arctan2(np.sin(changes), np.cos(changes)))
    speed, accel = _rates(degrees, dt)
    arrays["joint_step_deg"] = _pad(degrees, 1)
    arrays["joint_speed_deg_s"] = _pad(speed, 1)
    arrays["joint_acceleration_deg_s2"] = _pad(accel, 2)
    return arrays


def _continuity_rows(data, arrays):
    ts = data["timestamps"]
    rows = []
    for metric, matrix in arrays.items():
        prefix = metric.split("_", 1)[0]
        label = {"joint": "coordinate", "body": "body"}.get(prefix, "marker")
        for j, name in enumerate(data[label + "_names"]):
            if prefix == "joint" and data["coordinate_types"][j] != "rotational":
                continue
            column = np.abs(matrix[:, j])
            samples = column[np.isfinite(column)]
            row = {"metric": metric, "name": str(name), "n_valid": samples.size}
            if samples.size:
                i = int(np.nanargmax(column))
                median, p95, p99 = np.percentile(samples, [50, 95, 99])
                row.update(
                    mean=float(samples.mean()),
                    p50=float(median),
                    p95=float(p95),
                    p99=float(p99),
                    max=float(column[i]),
                    max_frame=i,
                    max_time_s=float(ts[i]),
                )
            else:
                row.update(dict.fromkeys(["mean", "p50", "p95", "p99", "max", "max_frame", "max_time_s"]))
            rows.append(row)
    return rows


def evaluate(data: dict[str, np.ndarray], folder: Path) -> dict:
    """Export full-rate marker errors and unsmoothed interval metrics."""
    arrays = continuity(data)
    errors = marker_errors(data["measured_markers"], data["predicted_markers"], data["valid_mask"])
    rows = _continuity_rows(data, arrays)
    folder.mkdir(exist_ok=True, parents=True)
    summary = _error_tables(data, folder, errors)
    _csv(folder / "continuity_metrics.csv", rows)
    np.savez_compressed(
        folder / "continuity.npz",
        timestamps=data["timestamps"],
        body_names=data["body_names"],
        coordinate_names=data["coordinate_names"],
        marker_names=data["marker_names"],
        marker_error_mm=errors,
        **arrays,
    )
    return {**summary, "continuity": rows}
