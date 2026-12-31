"""Discover one Camargo trial, inspect provenance and join exact marker names on Header."""

import hashlib
import itertools
import json
import sys
import xml.etree.ElementTree as ET
from importlib.metadata import version

import numpy as np
from scipy.io import loadmat

from .fk import forward
from .mat import match_times, read_table

TOLERANCE_S = 1e-7


def save_json(path, content):
    path.write_text(
        json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _one(paths, what):
    candidates = [p for p in paths if p.is_file()]
    if len(candidates) != 1:
        raise ValueError(f"Expected one {what}, found {candidates}")
    return candidates[0]


def discover(root, subject, mode, trial, model, session=None):
    """Resolve actual casing of setup XML. Do not search the offset IK folder."""
    person = root / subject
    dates = [person / session] if session else [p for p in person.iterdir() if p.is_dir()]
    ik = _one([date / mode / "ik" / trial for date in dates], "original ik trial")
    base = ik.parents[1]
    xml = person / "osimxml"
    setup = _one([p for p in xml.iterdir() if p.name.lower() == "iksetup.xml"], "IKSetup.xml")
    files = {"ik": ik, "markers": base / "markers" / trial, "model": xml / model, "setup": setup}
    for key in ("conditions", "gcLeft", "gcRight"):
        file = base / key / trial
        if file.is_file():
            files[key] = file
    for channel in ("ik", "markers"):
        for static in sorted((base.parent / "static" / channel).glob("static*.mat")):
            files[f"static/{channel}/{static.name}"] = static
    for p in files.values():
        p.resolve(strict=True).relative_to(root.resolve())
    return files


def _table_info(path, table):
    t = table["Header"]
    dt = np.diff(t)
    if not (np.isfinite(t).all() and len(dt) and (dt > 0).all()):
        raise ValueError(f"Invalid Header timestamps in {path}")
    med = float(np.median(dt))
    raw = loadmat(path, appendmat=False)
    info = {
        "format": "MATLAB v5 MCOS table",
        "table_variable": raw["None"]["s0"].item().decode(),
        "fields": list(table),
        "frames": len(t),
        "first_s": float(t[0]),
        "last_s": float(t[-1]),
        "sample_rate_hz": float(1 / dt.mean()),
        "dt_median_s": med,
        "dt_min_s": float(dt.min()),
        "dt_max_s": float(dt.max()),
        "intervals_over_1.5_median": int((dt > 1.5 * med).sum()),
        "nonfinite_values": sum(
            int((~np.isfinite(v)).sum()) for v in table.values() if v.dtype.kind in "fiu"
        ),
    }
    for key in ("trialStarts", "trialEnds", "stairHeight"):
        if key in raw and raw[key].size == 1:
            info[key] = raw[key].item()
    if "Label" in table:
        labels = table["Label"]
        edges = np.r_[0, 1 + np.flatnonzero(labels[1:] != labels[:-1]), len(t)]
        info["condition_kind"] = "label"
        info["segments"] = [
            {
                "label": str(labels[a]),
                "start_frame": int(a),
                "end_frame": int(b - 1),
                "start_s": float(t[a]),
                "end_s": float(t[b - 1]),
            }
            for a, b in itertools.pairwise(edges)
        ]
    elif "Speed" in table:
        speeds = np.asarray(table["Speed"], dtype=np.float64)
        info["condition_kind"] = "speed"
        info["speed_range_m_s"] = [float(np.nanmin(speeds)), float(np.nanmax(speeds))]
        info["speed_median_m_s"] = float(np.nanmedian(speeds))
        info["speed_nonfinite"] = int((~np.isfinite(speeds)).sum())
        info["speed_unit_evidence"] = (
            "m/s (Camargo GetConditionFromStrides.m speedIntervals=0.475:0.05:1.875; "
            "note yLabelSelector.m contains typo 'm/s^2')"
        )
    for key in ("HeelStrike", "ToeOff"):
        if key in table:
            v = table[key]
            info[key] = {
                "range": [float(np.nanmin(v)), float(np.nanmax(v))],
                "downward_wraps": int((np.diff(v) < -50).sum()),
            }
    return info


def _official(root):
    toolbox = "scripts/MoCapTools/+Osim/"
    notes = {
        "README.txt": "Header synchronizes sensor tables. Nominal IK and markers 200 Hz, conditions 1000 Hz.",
        "scripts/RUN_OSIM.m": "Osim.IK(trial.markers, ...). ik_offset subtracts the static IK mean. This script edits XML and saves outputs and was not executed.",
        toolbox
        + "IK.m": "Converts marker table to TRC and reads the solver MOT with readMOT. Marker comparison multiplies STO metres by 1000.",
        toolbox
        + "interpret.m": "For TRC file output the table branch calls writeTRC with default arguments.",
        toolbox
        + "writeTRC.m": "Header time. XYZ marker columns, TRC millimetres. Default FilterFreq=6 Hz.",
        "scripts/MoCapTools/+Vicon/Filter.m": "Forward-backward Butterworth in the published pipeline. Historical processing of the supplied MAT files cannot be confirmed.",
        toolbox
        + "readMOT.m": "Names first column Header, normalizes labels. No conversion of numeric samples.",
        toolbox + "writeMOT.m": "Kinematic MOT uses seconds, metres and degrees (inDegrees=yes).",
        toolbox
        + "FK.m": "Converts rotational coordinates using deg2rad, assembles and reads ground markers in metres.",
    }
    return {name: {"sha256": fingerprint(root / name), "finding": note} for name, note in notes.items()}


def _tasks(path):
    xml = ET.parse(path)
    tasks = {
        n.get("name"): {
            "apply": n.findtext("apply").strip().lower() == "true",
            "weight": float(n.findtext("weight")),
        }
        for n in xml.findall(".//IKMarkerTask")
    }
    return {
        "original_model_reference": xml.findtext(".//model_file"),
        "marker_tasks": tasks,
        "enabled": [k for k, v in tasks.items() if v["apply"]],
        "disabled": [k for k, v in tasks.items() if not v["apply"]],
        "constraint_weight": xml.findtext(".//constraint_weight"),
        "accuracy": float(xml.findtext(".//accuracy")),
    }


def attach_measurements(data, table):
    """Associate by exact name and Header. NaNs indicate missing observations only."""
    names = data["marker_names"].tolist()
    fields = {key.rsplit("_", 1)[0] for key in table if key != "Header"}
    if len(set(names)) != len(names):
        raise ValueError("Duplicate model marker")
    missing = sorted({f"{name}_{axis}" for name in names for axis in "xyz"} - table.keys())
    if missing:
        raise ValueError(f"Missing marker columns: {missing}")
    original = np.stack(
        [np.column_stack([table[f"{name}_{axis}"] for axis in "xyz"]) for name in names], 1
    )
    t, mt = data["timestamps"], table["Header"]
    indices = match_times(t, mt, TOLERANCE_S)
    matched = indices >= 0
    if not np.any(matched):
        raise ValueError("No matching marker timestamps")
    points = np.full((len(t), len(names), 3), np.nan)
    points[matched] = original[indices[matched]] * 1e-3
    valid = np.isfinite(points).all(-1) & np.isfinite(data["predicted_markers"]).all(-1)
    data.update(
        measured_markers=points,
        valid_mask=valid,
        marker_source_indices=indices,
        marker_timestamps=mt,
        measured_markers_raw_mm=original,
    )
    return {
        "policy": "One-to-one Header, no interpolation or registration. All finite paired XYZ values retained, including outliers.",
        "tolerance_s": TOLERANCE_S,
        "matched_frames": int(matched.sum()),
        "unmatched_ik_frames": int((~matched).sum()),
        "unmatched_marker_frames": int(len(mt) - matched.sum()),
        "max_time_difference_s": float(np.max(abs(t[matched] - mt[indices[matched]]))),
        "measured_only": sorted(fields - set(names)),
        "model_only": sorted(set(names) - fields),
        "all_zero_triplets": int((original == 0).all(-1).sum()),
        "valid_triplets": int(valid.sum()),
        "total_triplets": valid.size,
    }


def reconstruct(root, files, folder, python=None, paths=()):
    inputs = {
        name: {"path": str(p.relative_to(root)), "sha256": fingerprint(p)} for name, p in files.items()
    }
    tables = {k: read_table(p) for k, p in files.items() if p.suffix.lower() == ".mat"}
    audit = {
        "inputs": inputs,
        "tables": {k: _table_info(files[k], v) for k, v in tables.items()},
        "dataset_root": str(root),
        "official_files_read_only": _official(root),
        "runtime": {
            "interpreter": sys.executable,
            "python": sys.version.split()[0],
            **{p: version(p) for p in ("numpy", "scipy", "matplotlib", "Pillow", "imageio-ffmpeg")},
        },
        "units": {
            "Header": "s",
            "ik_rotations": "deg",
            "ik_translations": "m",
            "markers": "mm",
            "evidence": "Official scripts, model XML units and direct same-frame FK comparison. Table labels alone are insufficient.",
        },
        "frame": "Native OpenSim Ground XYZ, no transform. Y up follows model gravity.",
    }
    data, model_audit = forward(files["model"], tables["ik"], folder, python, paths)
    model_audit["ik_setup"] = _tasks(files["setup"])
    model_audit["model_sha256"] = inputs["model"]["sha256"]
    audit["matching"] = attach_measurements(data, tables["markers"])
    for name in ("conditions", "gcLeft", "gcRight"):
        if name in tables:
            table = tables[name]
            indices = match_times(data["timestamps"], table["Header"], TOLERANCE_S)
            ok = indices >= 0
            audit["tables"][name]["matched_to_ik"] = int(ok.sum())
            audit["tables"][name]["max_time_difference_s"] = (
                float(np.max(abs(data["timestamps"][ok] - table["Header"][indices[ok]])))
                if np.any(ok)
                else None
            )
            if name == "conditions":
                if "Label" in table:
                    labels = table["Label"]
                    selected = np.full(len(indices), "", dtype=labels.dtype)
                    selected[ok] = labels[indices[ok]]
                    data["condition_labels"] = selected
                elif "Speed" in table:
                    selected_speed = np.full(len(indices), np.nan, dtype=np.float64)
                    selected_speed[ok] = np.asarray(table["Speed"], dtype=np.float64)[indices[ok]]
                    data["condition_speed"] = selected_speed
                    audit["units"]["condition_speed"] = (
                        "m/s (treadmill belt speed; original table variable 'speed', column 'Speed')"
                    )
                else:
                    raise ValueError(
                        f"Unsupported conditions table columns in {files[name]}: {list(table)}"
                    )
    audit["sanity_m"] = {
        key: np.stack([np.nanmin(x, axis=(0, 1)), np.nanmax(x, axis=(0, 1))]).tolist()
        for key, x in (
            ("measured_xyz_bounds", data["measured_markers"]),
            ("virtual_xyz_bounds", data["predicted_markers"]),
        )
    }
    if any(fingerprint(path) != inputs[key]["sha256"] for key, path in files.items()):
        raise RuntimeError("Source changed during reconstruction")
    save_json(folder / "source_audit.json", audit)
    save_json(folder / "model_audit.json", model_audit)
    np.savez_compressed(folder / "source_kinematics.npz", **data)
    units = {
        "timestamps": "s",
        "marker_timestamps": "s",
        "coordinate_values": "rad or m by coordinate_types",
        "coordinate_values_raw": "deg or m by coordinate_types",
        "body_quaternions": "unit wxyz, continuous sign",
        "body_rotations": "R_ground_from_body, column vectors",
        "marker_source_indices": "zero based, -1 if unmatched",
        "measured_markers_raw_mm": "mm on original marker Header in model marker order",
        "valid_mask": "bool, finite paired XYZ on matched timestamps",
        "condition_speed": "m/s, treadmill belt speed aligned on Header (NaN if unmatched)",
    }
    for k in (
        "body_positions",
        "joint_center_positions",
        "joint_parent_positions",
        "measured_markers",
        "predicted_markers",
    ):
        units[k] = "m, OpenSim Ground XYZ"
    save_json(
        folder / "array_schema.json",
        {
            k: {"shape": list(v.shape), "dtype": str(v.dtype), "convention": units.get(k, "label")}
            for k, v in data.items()
        },
    )
    return data, audit, model_audit
