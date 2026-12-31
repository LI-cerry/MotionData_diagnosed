"""Screen observations without excluding or moving any points or poses."""

import csv
from itertools import combinations, pairwise

import numpy as np

from .metrics import error_stats
from .source import save_json


def _write(path, rows, fields=None):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def runs(mask):
    """Half-open intervals of consecutive True values."""
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def screen(errors, ts, names, labels, threshold):
    above = errors > threshold
    counts = above.sum(axis=1)
    events = []
    by_name = {}
    for j, name in enumerate(names):
        hits = above[:, j]
        intervals = runs(hits)
        by_name[str(name)] = {
            "samples": int(hits.sum()),
            "events": len(intervals),
            "coincident_frames": int((hits & (counts > 1)).sum()),
            "longest_frames": int(np.max(intervals[:, 1] - intervals[:, 0], initial=0)),
        }
        for start, stop in intervals:
            peak = start + np.argmax(errors[start:stop, j])
            others = above[start:stop].any(axis=0)
            others[j] = False
            events.append(
                {
                    "threshold_mm": threshold,
                    "marker": name,
                    "start_frame": start,
                    "end_frame": stop - 1,
                    "start_s": ts[start],
                    "end_s": ts[stop - 1],
                    "samples": stop - start,
                    "sample_duration_ms": 1000 * (stop - start) * np.median(np.diff(ts)),
                    "first_to_last_ms": 1000 * (ts[stop - 1] - ts[start]),
                    "peak_frame": peak,
                    "peak_s": ts[peak],
                    "peak_mm": errors[peak, j],
                    "label_at_peak": labels[peak],
                    "concurrent_markers": "|".join(names[others]),
                }
            )
    return {
        "observations": int(above.sum()),
        "frames": int((counts > 0).sum()),
        "events": len(events),
        "simultaneous_frames": int((counts > 1).sum()),
        "max_simultaneous": int(counts.max()),
        "by_marker": by_name,
    }, events


def analyze(data, folder):
    with np.load(folder / "continuity.npz") as file:
        series = dict(file)
    e = series["marker_error_mm"]
    t = data["timestamps"]
    names = data["marker_names"]
    labels = data.get("condition_labels", np.full(len(t), ""))
    b = list(data["body_names"]).index("pelvis")
    pelvis = np.flatnonzero(data["marker_bodies"] == "pelvis")
    peak, j = map(int, np.unravel_index(np.nanargmax(e), e.shape))
    impact = int(np.nanargmax(series["body_acceleration_mm_s2"][:, b]))
    window = np.arange(max(0, peak - 1), min(len(t), peak + 2))
    result = {
        "thresholds": {},
        "peak_frame": peak,
        "peak_marker": str(names[j]),
        "peak_label": str(labels[peak]),
        "peak_other_max_mm": float(np.nanmax(np.delete(e[peak], j))),
        "impact_frame": impact,
        "impact_label": str(labels[impact]),
        "pelvis_pairs": {},
        "peak_neighbors": window.tolist(),
    }
    events = []
    for threshold in (40, 100):
        statistics, rows = screen(e, t, names, labels, threshold)
        result["thresholds"][str(threshold)] = statistics
        events.extend(rows)
    events.sort(key=lambda row: (row["threshold_mm"], row["start_frame"]))
    _write(
        folder / "anomaly_events.csv",
        events,
        [
            "threshold_mm",
            "marker",
            "start_frame",
            "end_frame",
            "start_s",
            "end_s",
            "samples",
            "sample_duration_ms",
            "first_to_last_ms",
            "peak_frame",
            "peak_s",
            "peak_mm",
            "label_at_peak",
            "concurrent_markers",
        ],
    )

    # Pairwise distances are invariant to rigid motion. This diagnostic does not align the marker clouds.
    pairs = {}
    for k, l in combinations(pelvis, 2):
        name = f"{names[k]}__{names[l]}"
        for key in ("measured", "predicted"):
            xyz = data[key + "_markers"]
            distances = np.linalg.norm(xyz[:, k] - xyz[:, l], axis=1) * 1000
            pairs[f"{name}_{key}_mm"] = distances
        d = pairs[name + "_measured_mm"]
        predicted = pairs[name + "_predicted_mm"]
        result["pelvis_pairs"][name] = {
            "median_mm": float(np.nanmedian(d)),
            "peak_neighbors_mm": d[window].tolist(),
            "peak_step_mm": float(d[peak] - d[peak - 1]) if peak else None,
            "max_abs_step_mm": float(np.nanmax(abs(np.diff(d)))),
            "predicted_mm": float(np.mean(predicted)),
            "model_span_mm": float(np.ptp(predicted)),
        }
    _write(
        folder / "pelvis_pair_distances.csv",
        [
            dict(frame=i, time_s=time, **{name: x[i] for name, x in pairs.items()})
            for i, time in enumerate(t)
        ],
    )

    # Preserve the temporal context of every flagged frame and the FK response.
    columns = {
        key: series["body_" + key][:, b]
        for key in ("step_mm", "rotation_step_deg", "acceleration_mm_s2", "angular_acceleration_deg_s2")
    }
    for idx, coord in enumerate(data["coordinate_names"]):
        if coord.startswith(("hip_", "knee_", "ankle_")):
            for metric in ("speed_deg_s", "acceleration_deg_s2"):
                columns[f"{coord}_{metric}"] = series["joint_" + metric][:, idx]
    frame_rows = []
    for i, time in enumerate(t):
        frame_rows.append(
            dict(
                frame=i,
                time_s=time,
                condition=labels[i],
                markers_gt40="|".join(names[e[i] > 40]),
                markers_gt100="|".join(names[e[i] > 100]),
                **{n: x[i] for n, x in columns.items()},
            )
        )
    _write(folder / "frame_diagnostics.csv", frame_rows)
    # Same-frame association only. Derivative timestamps are the ends of intervals.
    psis = e[:, list(names).index("R_PSIS")] > 40
    result["motion"] = {}
    for n, x in columns.items():
        result["motion"][n] = {
            "abs_p99": float(np.nanpercentile(abs(x), 99)),
            "abs_max": float(np.nanmax(abs(x))),
            "max_frame": int(np.nanargmax(abs(x))),
            "at_peak": float(x[peak]),
            "at_impact": float(x[impact]),
            "r_psis_gt40_and_abs_gt_p99_frames": int(
                np.sum(psis & (abs(x) > np.nanpercentile(abs(x), 99)))
            ),
        }
    # Preserve per-condition runs. Repeated labels need not be the same part of the trial.
    cuts = np.r_[0, 1 + np.flatnonzero(labels[1:] != labels[:-1]), len(t)]
    sections = []
    for start, stop in pairwise(cuts):
        section = e[start:stop]
        sections.append(
            dict(
                condition=labels[start],
                start_frame=start,
                end_frame=stop - 1,
                start_s=t[start],
                end_s=t[stop - 1],
                gt40=int((section > 40).sum()),
                gt100=int((section > 100).sum()),
                **error_stats(section, t[start:stop], names, int(start)),
            )
        )
    _write(folder / "condition_metrics.csv", sections)
    result["impact_pelvis_markers"] = [
        {"frame": i, "time_s": float(t[i]), **{str(names[k]): float(e[i, k]) for k in pelvis}}
        for i in range(max(0, impact - 3), min(len(t), impact + 3))
    ]
    result["peak_trajectory"] = [
        {
            "frame": int(i),
            "time_s": float(t[i]),
            "error_mm": float(e[i, j]),
            **{
                key + "_mm": (data[key + "_markers"][i, j] * 1000).tolist()
                for key in ("measured", "predicted")
            },
            **{
                key + "_step_mm": float(series[key + "_step_mm"][i, j])
                for key in ("measured", "predicted")
            },
        }
        for i in window
    ]
    result["asymmetry"] = {}
    for part in ("femur", "tibia", "calcn"):
        rms = [
            np.sqrt(np.nanmean(e[:, data["marker_bodies"] == part + "_" + s] ** 2, axis=1)) for s in "lr"
        ]
        result["asymmetry"][part] = {
            "fraction_frames_left_higher": float(np.mean(rms[0] > rms[1])),
            "median_paired_rms_difference_mm": float(np.nanmedian(rms[0] - rms[1])),
        }
    save_json(folder / "anomaly_diagnostics.json", result)
    return result
