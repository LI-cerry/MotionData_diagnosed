"""Manage MyoLegs80 assets, shape cache and per-motion outputs."""

import hashlib
import json
import logging
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import general_motion_retargeting as gmr
import numpy as np
import smplx
from loco_mujoco.smpl import retargeting

from .diagnostics import evaluate
from .mapping import BODY_MAP, export_mapping
from .model import export_model
from .runtime import MUSCLEMIMIC

NAME = "MyoLegs80"
LOG = logging.getLogger("myolegs80")


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _revision(root: Path) -> str | None:
    if not (root / ".git").exists():
        return None
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def inspect_amass(path: Path, target_fps: int) -> dict:
    """Check SMPL-H fields before passing the unmodified file to GMR."""
    with np.load(path, allow_pickle=False) as data:
        # The upstream loader reads the complete archive with pickle enabled.
        fields = {key: data[key] for key in data.files}
    missing = {"poses", "trans", "gender", "mocap_framerate"} - fields.keys()
    if missing:
        raise ValueError(f"Missing AMASS fields: {sorted(missing)}")
    poses, trans = fields["poses"], fields["trans"]
    fps = float(fields["mocap_framerate"].item())
    if poses.ndim != 2 or poses.shape[1] != 156 or trans.shape != (len(poses), 3):
        raise ValueError("Expected SMPL-H poses [T,156] and trans [T,3]")
    if not np.isfinite(poses).all() or not np.isfinite(trans).all():
        raise ValueError("Non-finite AMASS poses or translations")
    if not np.isfinite(fps) or not 0 < target_fps <= fps:
        raise ValueError(f"Target FPS must be positive and at most the source rate ({fps} Hz)")
    if len(poses) // int(fps / target_fps) < 3:
        raise ValueError("Need at least 3 aligned frames for MuJoCo central differencing")
    return {"sha256": _sha256(path), "frames": len(poses), "fps": fps}


class Pipeline:
    """Reuse a single model and fitted shape for a sequential batch."""

    def __init__(self, models: Path, output: Path, target_fps: int, offset_to_ground: bool) -> None:
        self.folder = output / NAME / "gmr"
        self.config = {
            "src_human": "smplh",
            "target_fps": target_fps,
            "solver": "daqp",
            "damping": 0.5,
            "offset_to_ground": offset_to_ground,
            "use_velocity_limit": False,
            "use_fitted_shape": True,
            "shape_fitting_iterations": 500,
        }
        if Path(retargeting.__file__).resolve() != MUSCLEMIMIC / "loco_mujoco/smpl/retargeting.py":
            raise ImportError("Expected the workspace MuscleMimic checkout")
        if (
            Path(retargeting.get_converted_amass_dataset_path()) != output
            or Path(retargeting.get_smpl_model_path()) != models
        ):
            raise ValueError("MuscleMimic cache or SMPL path does not match the requested paths")
        self.folder.mkdir(parents=True, exist_ok=True)
        xml = self.folder / "myolegs80.xml"
        mapping = self.folder / "smplh_to_myolegs80.json"
        manifest = self.folder / "model.json"
        # Build in isolation so a change cannot invalidate existing trajectories in place.
        with TemporaryDirectory() as tmp:
            new_xml, new_mapping = Path(tmp) / xml.name, Path(tmp) / mapping.name
            self.model = export_model(new_xml)
            export_mapping(self.model, new_mapping)
            identity = {
                "model_name": NAME,
                "nq": self.model.nq,
                "nv": self.model.nv,
                "nu": self.model.nu,
                "xml_sha256": _sha256(new_xml),
                "mapping_sha256": _sha256(new_mapping),
                "smplh_sha256": _sha256(models / "SMPLH_NEUTRAL.pkl"),
                "shape_fitting_iterations": self.config["shape_fitting_iterations"],
                "python": sys.executable,
                "versions": {
                    p: version(p)
                    for p in (
                        "myo-sim",
                        "musclemimic-models",
                        "mujoco",
                        "mink",
                        "daqp",
                        "torch",
                        "numpy",
                        "scipy",
                    )
                },
                "modules": {
                    name: {"path": module.__file__, "commit": _revision(Path(module.__file__).parents[1])}
                    for name, module in (("gmr_plus", gmr), ("smplx", smplx))
                },
                "musclemimic_commit": _revision(MUSCLEMIMIC),
                "retargeting_sha256": _sha256(Path(retargeting.__file__)),
            }
            if manifest.exists():
                if (
                    json.loads(manifest.read_text()) != identity
                    or _sha256(xml) != identity["xml_sha256"]
                    or _sha256(mapping) != identity["mapping_sha256"]
                ):
                    raise ValueError("Model, mapping or runtime changed. Use a separate --output directory.")
            else:
                if xml.exists() or mapping.exists() or any(self.folder.glob("myolegs80_shape*")):
                    raise ValueError("Unidentified model cache. Use a separate --output directory.")
                xml.write_bytes(new_xml.read_bytes())
                mapping.write_bytes(new_mapping.read_bytes())
                _write_json(manifest, identity)
        self.target = retargeting.GMRTarget(xml, mapping, "pelvis", "root")
        self.manifest_hash = _sha256(manifest)
        self.shape = self.folder / "myolegs80_shape.pkl"
        self.fit_info = self.folder / "myolegs80_shape_metadata.json"
        self.fit_manifest = self.folder / "fit.json"
        if self.fit_manifest.exists():
            if self._fit_hashes() != json.loads(self.fit_manifest.read_text()):
                raise ValueError("Fitted shape changed. Use a separate --output directory.")
        elif self.shape.exists() or self.fit_info.exists():
            raise ValueError("Unverified fitted shape. Use a separate --output directory.")

    def _fit_hashes(self) -> dict:
        return {"shape_sha256": _sha256(self.shape), "shape_metadata_sha256": _sha256(self.fit_info)}

    def convert(self, root: Path, name: Path, *, overwrite: bool = False) -> Path:
        """Retarget an AMASS file relative to root and save the native frame rate."""
        if name.is_absolute() or ".." in name.parts or name.suffix != ".npz":
            raise ValueError(f"Expected a relative AMASS NPZ path: {name}")
        source = root / name
        dest = self.folder / name
        if dest.resolve() == source.resolve():
            raise ValueError("The output cannot overwrite the AMASS input")
        report = dest.with_suffix(".json")
        inputs = {
            "motion": name.as_posix(),
            "source": inspect_amass(source, self.config["target_fps"]),
            "model_manifest_sha256": self.manifest_hash,
            "gmr_config": self.config,
        }
        if not overwrite and (dest.exists() or report.exists()):
            if report.exists() and dest.exists():
                previous = json.loads(report.read_text())
                if (
                    previous["inputs"] == inputs
                    and previous["npz_sha256"] == _sha256(dest)
                    and self.fit_manifest.exists()
                    and all(previous.get(key) == value for key, value in self._fit_hashes().items())
                ):
                    LOG.info("Using verified trajectory %s", dest)
                    return dest
            raise FileExistsError(
                f"Existing output differs or is incomplete: {dest}. Use --overwrite to regenerate."
            )

        motion, analysis = retargeting.fit_gmr_motion(NAME, self.target, str(source), LOG, self.config)
        if Path(analysis["fitted_shape_path"]) != self.shape:
            raise ValueError("Unexpected GMR fitted shape")
        if not self.fit_manifest.exists():
            _write_json(self.fit_manifest, self._fit_hashes())
        qpos, qvel = motion.qpos, motion.qvel
        diagnostics = evaluate(self.model, qpos, qvel)
        bodies = analysis["body_names"]
        # Native IK distances precede the floor pass and include the two derivative endpoints.
        errors = analysis["pos_error"][1:-1]
        if (
            bodies != list(BODY_MAP)
            or errors.shape != (len(qpos), len(bodies))
            or not np.isfinite(errors).all()
        ):
            raise ValueError("GMR-Fit returned inconsistent task names or position errors")
        fit = json.loads(self.fit_info.read_text())
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as tmp:
            staged = Path(tmp) / dest.name
            np.savez_compressed(
                staged,
                qpos=qpos,
                qvel=qvel,
                frequency=motion.frequency,
                time=np.arange(len(qpos)) / motion.frequency,
                split_points=[0, len(qpos)],
                model_name=NAME,
                njnt=self.model.njnt,
                jnt_type=self.model.jnt_type,
                joint_names=[self.model.joint(i).name for i in range(self.model.njnt)],
                ik_body_names=bodies,
                ik_pos_error_m=errors,
            )
            summary = {
                "inputs": inputs,
                "npz_sha256": _sha256(staged),
                "frequency_hz": motion.frequency,
                "shape_file": self.shape.name,
                **self._fit_hashes(),
                "shape_converged": fit["metrics"]["converged"],
                "shape_final_loss_m2": fit["metrics"]["final_loss"],
                "mean_ik_error_m": dict(zip(bodies, errors.mean(axis=0).tolist(), strict=True)),
                "diagnostics": diagnostics,
            }
            _write_json(staged.with_suffix(".json"), summary)
            staged.replace(dest)
            staged.with_suffix(".json").replace(report)
        LOG.info("Saved %s (%d frames at %.4f Hz)", dest, len(qpos), motion.frequency)
        LOG.info(
            "Maximum knee coupling residuals: %.3f mm, %.4f rad",
            diagnostics["max_coupling_residual_m"] * 1000,
            diagnostics["max_coupling_residual_rad"],
        )
        if diagnostics["self_collision_frames"]:
            LOG.warning(
                "Self-collision in %d frames (max depth %.2f mm). See %s",
                diagnostics["self_collision_frames"],
                diagnostics["max_self_penetration_m"] * 1000,
                report,
            )
        return dest
