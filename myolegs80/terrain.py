"""Run original MuscleMimic GMR-Fit, then export terrain-corrected KIT clips."""

import argparse
import csv
import hashlib
import json
import logging
import os
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from terrain_reconstruction import export_scene, reconstruct

from .__main__ import select_motions
from .runtime import ROOT, prepare_imports

EXAMPLES = {
    "KIT/3/walk_6m_straight_line04_poses": "flat",
    "KIT/3/slope_up01_poses": "slope",
    "KIT/3/slope_down01_poses": "slope",
    "KIT/3/upstairs04_poses": "stairs",
    "KIT/3/downstairs04_poses": "stairs",
}
LOG = logging.getLogger("myolegs80.terrain")


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _row(name, report):
    before, after = report["original"], report["corrected"]
    profile = report["profile"]
    return {
        "motion": name.as_posix(),
        "frames": after["frames"],
        "frequency_hz": report["frequency_hz"],
        "terrain_source": report["terrain"]["source"],
        "kind": profile["kind"],
        "rise_m": profile["z1"] - profile["z0"],
        "steps": profile["steps"],
        "initial_max_penetration_mm": before["max_terrain_penetration_m"] * 1000,
        "initial_contact_ratio": before["stance_contact_ratio"],
        "initial_mean_stance_speed_mm_s": before["mean_stance_speed_m_s"] * 1000,
        "terrain_penetration_frames": after["terrain_penetration_frames"],
        "self_collision_frames": after["self_collision_frames"],
        "joint_limit_frames": after["joint_limit_frames"],
        "stance_contact_ratio": after["stance_contact_ratio"],
        "max_stance_gap_mm": after["max_stance_gap_m"] * 1000,
        "mean_stance_speed_mm_s": after["mean_stance_speed_m_s"] * 1000,
        "p95_stance_speed_mm_s": after["p95_stance_speed_m_s"] * 1000,
        "min_stance_normal_z": after["min_stance_normal_z"],
        "max_root_change_mm": report["changes"]["max_root_m"] * 1000,
        "passed": all(report["checks"].values()),
    }


def convert(pipeline, source_root, models, name, kind, measured, video):
    """Keep raw GMR-Fit files intact. Evaluate both variants in the same scene."""
    from .contact import foot_centers, refine, velocities
    from .terrain_metrics import measure

    baseline = pipeline.convert(source_root, name)
    dest = pipeline.folder.parent / "terrain" / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.resolve() in (baseline.resolve(), (source_root / name).resolve()):
        raise ValueError("Terrain output would replace a source motion")
    if measured and measured.resolve() in {
        dest.with_suffix(s).resolve() for s in (".json", ".terrain.json")
    }:
        raise ValueError("Keep the measured input separate from generated terrain and reports")
    with np.load(baseline, allow_pickle=False) as data:
        qpos, qvel = data["qpos"], data["qvel"]
        meta = {k: data[k] for k in data.files if not k.startswith("ik_") and k not in ("qpos", "qvel")}
    fps = meta["frequency"].item()
    profile, stance, provenance = reconstruct(
        source_root / name, models, kind, foot_centers(pipeline.model, qpos), measured_path=measured
    )
    if not (stance[1:] & stance[:-1]).any():
        raise ValueError("Need at least two consecutive frames supporting the same foot")
    with TemporaryDirectory(dir=dest.parent) as tmp:
        clip = Path(tmp) / dest.name
        xml = clip.with_suffix(".xml")
        model = export_scene(pipeline.folder / "myolegs80.xml", profile, xml)
        original, _ = measure(model, qpos, qvel, stance, fps)
        corrected = refine(model, profile, qpos, stance)
        velocity = velocities(model, corrected, fps)
        result, diagnostics = measure(model, corrected, velocity, stance, fps)
        root = np.linalg.norm(corrected[:, :3] - qpos[:, :3], axis=1)
        active = np.setdiff1d(np.arange(1, model.njnt), model.eq_obj1id)
        angles = (corrected - qpos)[:, model.jnt_qposadr[active]]
        np.savez_compressed(
            clip,
            **meta,
            qpos=corrected,
            qvel=velocity,
            stance=stance,
            side_order=["r", "l"],
            scene_sha256=_digest(xml),
            **diagnostics,
        )
        profile_path = clip.with_suffix(".terrain.json")
        profile_path.write_text(json.dumps(asdict(profile), indent=2, allow_nan=False) + "\n")
        report = {
            "motion": name.as_posix(),
            "frequency_hz": fps,
            "gmr_npz_sha256": _digest(baseline),
            "gmr_report_sha256": _digest(baseline.with_suffix(".json")),
            "versions": {p: version(p) for p in ("mujoco", "scipy", "numpy", "osqp")},
            "terrain": provenance,
            "profile": asdict(profile),
            "original": original,
            "corrected": result,
            "changes": {
                "max_root_m": float(root.max()),
                "mean_root_m": float(root.mean()),
                "max_independent_joint_rad": float(np.abs(angles).max()),
                "rms_independent_joint_rad": float(np.sqrt(np.mean(angles**2))),
            },
            "checks": {
                "root_orientation_unchanged": np.array_equal(qpos[:, 3:7], corrected[:, 3:7]),
                "no_joint_limit_violations": result["joint_limit_frames"] == 0,
                "no_terrain_penetration": result["terrain_penetration_frames"] == 0,
                "no_self_collision": result["self_collision_frames"] == 0,
                "support_within_5mm": result["stance_contact_ratio"] == 1,
                "upward_support_normal": result["min_stance_normal_z"] > 0.5,
                "stance_motion_p95_under_0.05_m_s": result["p95_stance_speed_m_s"] < 0.05,
            },
        }
        if video:
            from .replay import render

            LOG.info("Rendering %s", name)
            render(clip, clip.with_suffix(".mp4"))
        files = sorted(clip.parent.iterdir())
        report["sha256"] = {p.name: _digest(p) for p in files}
        existing_video = dest.with_suffix(".mp4")
        if not video and existing_video.exists():
            if not dest.is_file() or _digest(dest) != _digest(clip):
                raise FileExistsError(
                    f"Trajectory changed. Re-render the video for {dest} or use a new --output."
                )
            report["sha256"][existing_video.name] = _digest(existing_video)
        summary = clip.with_suffix(".json")
        summary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        for path in [*files, summary]:
            path.replace(dest.parent / path.name)
    LOG.info("Saved %s, max stance gap %.2f mm", dest, result["max_stance_gap_m"] * 1000)
    return all(report["checks"].values())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion", help="Single AMASS ID or file. Defaults to five KIT examples.")
    parser.add_argument("--kind", choices=("flat", "slope", "stairs"))
    parser.add_argument("--measured", type=Path, help="Explicit measured JSON for a single motion")
    parser.add_argument("--amass-root", type=Path, default=ROOT / "data/AMASS")
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    if bool(args.motion) != bool(args.kind) or (args.measured and not args.motion):
        parser.error("Use --motion and --kind together, optionally with --measured")
    source_root, models, output = args.amass_root.resolve(), args.models.resolve(), args.output.resolve()
    if args.motion:
        motions = select_motions(source_root, [args.motion])
        if len(motions) != 1:
            parser.error("Expected one AMASS file")
        batch = {motions[0]: args.kind}
    else:
        batch = {Path(f"{name}.npz"): kind for name, kind in EXAMPLES.items()}
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if sys.platform.startswith("linux"):
        os.environ.setdefault("MUJOCO_GL", "osmesa")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    os.environ["SMPL_MODEL_PATH"] = str(models)
    os.environ["CONVERTED_AMASS_PATH"] = str(output)
    prepare_imports()
    from .pipeline import Pipeline

    pipeline = Pipeline(models, output, target_fps=30, offset_to_ground=False)
    passed = []
    for name, kind in batch.items():
        passed.append(convert(pipeline, source_root, models, name, kind, args.measured, not args.no_video))
    folder = pipeline.folder.parent / "terrain"
    examples = [Path(f"{name}.npz") for name in EXAMPLES]
    # Refresh the comparison after a single example is replaced, too.
    if batch.keys() & set(examples) and all(
        (folder / name.with_suffix(".json")).is_file() for name in examples
    ):
        rows = [
            _row(name, json.loads((folder / name.with_suffix(".json")).read_text())) for name in examples
        ]
        table = folder / "five_clips.csv"
        with table.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        LOG.info("Summary %s", table)
    return int(not all(passed))


if __name__ == "__main__":
    sys.exit(main())
