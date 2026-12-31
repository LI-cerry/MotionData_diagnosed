"""Run OpenSim with an ABI-compatible Python and verify world transforms."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation


def runtime(python=None, module_paths=()):
    """Use the selected interpreter or a compatible local cached OpenSim wheel."""
    if python or module_paths or importlib.util.find_spec("opensim"):
        return str(python or sys.executable), list(map(str, module_paths))
    cache = Path(os.environ.get("UV_CACHE_DIR", Path.home() / ".cache/uv")) / "archive-v0"
    candidates = []
    for wheel in cache.glob("*/opensim-*/WHEEL"):
        for line in wheel.read_text().splitlines():
            if not line.startswith("Tag: cp3"):
                continue
            abi = line.split("-")[0].split()[1]
            executable = shutil.which(f"python3.{abi[3:]}")
            for numpy in cache.glob("*/numpy-2.*/WHEEL"):
                if executable and f"Tag: {abi}-" in numpy.read_text():
                    candidates.append((executable, (str(wheel.parents[1]), str(numpy.parents[1]))))
    if len(set(candidates)) != 1:
        raise RuntimeError(
            "Specify --fk-python and optional --fk-path entries for an existing OpenSim runtime."
        )
    return candidates[0]


def continuous_quaternions(matrices):
    """World-from-body unit quaternions, scalar first, adjacent dot products nonnegative."""
    q = Rotation.from_matrix(matrices.reshape(-1, 3, 3)).as_quat(scalar_first=True)
    q = q.reshape(*matrices.shape[:-2], 4)
    flips = np.sum(q[1:] * q[:-1], axis=-1) < 0
    q[1:] *= np.cumprod(np.where(flips, -1, 1), axis=0)[..., None]
    return q


def forward(model, ik, folder, python=None, module_paths=()):
    executable, paths = runtime(python, module_paths)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
    if paths:
        env["PYTHONPATH"] = os.pathsep.join(str(Path(path).resolve()) for path in paths)
    worker = Path(__file__).with_name("native_fk.py").resolve()
    with TemporaryDirectory(dir=folder) as tmp:
        tmp = Path(tmp)
        shutil.copyfile(model, tmp / "model.osim")
        names = [k for k in ik if k != "Header"]
        np.savez(
            tmp / "source.npz",
            timestamps=ik["Header"],
            ik_names=names,
            ik_values=np.column_stack([ik[n] for n in names]),
        )
        log = folder / "opensim.log"
        with log.open("w") as stream:
            result = subprocess.run(
                [executable, "-B", str(worker), "model.osim", "source.npz"],
                cwd=tmp,
                check=False,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        if result.returncode:
            raise RuntimeError(f"OpenSim worker failed, see {log}\n{log.read_text()[-700:]}")
        with np.load(tmp / "fk.npz", allow_pickle=False) as file:
            data = dict(file)
        audit = json.loads((tmp / "model.json").read_text())
    r = data["body_rotations"]
    if not all(np.isfinite(v).all() for v in data.values() if np.issubdtype(v.dtype, np.number)):
        raise ValueError("Non-finite FK output")
    orthogonal = np.max(np.abs(r.swapaxes(-1, -2) @ r - np.eye(3)))
    det_error = np.max(np.abs(np.linalg.det(r) - 1))
    if max(orthogonal, det_error) > 1e-8:
        raise ValueError("Invalid rotation matrix")
    quats = continuous_quaternions(r)
    data["body_quaternions"] = quats
    audit["rotation_validation"] = {
        "max_orthogonality_error": float(orthogonal),
        "max_determinant_error": float(det_error),
        "min_adjacent_quaternion_dot": float(np.sum(quats[1:] * quats[:-1], axis=-1).min()),
    }
    return data, audit
