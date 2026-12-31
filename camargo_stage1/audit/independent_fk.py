"""Independent OpenSim 4.6 FK cross-validation against precomputed source_kinematics.npz."""

import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from camargo_stage1.fk import runtime as fk_runtime
from camargo_stage1.mat import read_table


def cross_validate_trial(
    model_path: Path,
    ik_mat_path: Path,
    npz_path: Path,
    frame_indices: list[int],
) -> dict:
    """Re-evaluate OpenSim FK independently from raw AB06.osim + raw IK MAT on sampled frames."""
    ik_table = read_table(ik_mat_path)
    ik_names = [k for k in ik_table if k != "Header"]
    idx = np.array(sorted(set(int(i) for i in frame_indices)), dtype=int)
    raw_vals = np.column_stack([ik_table[n][idx] for n in ik_names])
    ts = ik_table["Header"][idx]

    executable, paths = fk_runtime()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
    if paths:
        env["PYTHONPATH"] = os.pathsep.join(str(Path(p).resolve()) for p in paths)
    worker = Path(__file__).with_name("_independent_fk_worker.py").resolve()

    with TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        model_copy = tmp_dir / "model.osim"
        shutil.copyfile(model_path, model_copy)
        inp = tmp_dir / "sample_in.npz"
        out = tmp_dir / "sample_out.npz"
        np.savez(inp, frame_indices=idx, timestamps=ts, ik_names=np.array(ik_names), ik_values_raw=raw_vals)
        proc = subprocess.run(
            [executable, "-B", str(worker), str(model_copy), str(inp), str(out)],
            cwd=tmp_dir,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode:
            raise RuntimeError(f"Independent FK worker failed:\n{proc.stderr}\n{proc.stdout}")
        with np.load(out, allow_pickle=False) as ind:
            ind_data = {k: ind[k] for k in ind.files}

    with np.load(npz_path, allow_pickle=False) as npz:
        # Verify name orders match
        assert npz["body_names"].tolist() == ind_data["body_names"].tolist()
        assert npz["joint_center_names"].tolist() == ind_data["joint_names"].tolist()
        assert npz["marker_names"].tolist() == ind_data["marker_names"].tolist()
        ts_diff = float(np.max(np.abs(npz["timestamps"][idx] - ts)))
        bpos_diff = float(np.max(np.abs(npz["body_positions"][idx] - ind_data["body_positions"])))
        brot_diff = float(np.max(np.abs(npz["body_rotations"][idx] - ind_data["body_rotations"])))
        jpos_diff = float(np.max(np.abs(npz["joint_center_positions"][idx] - ind_data["joint_center_positions"])))
        mpos_diff = float(np.max(np.abs(npz["predicted_markers"][idx] - ind_data["predicted_markers"])))

    passed = max(ts_diff, bpos_diff, brot_diff, jpos_diff, mpos_diff) <= 1e-11
    return {
        "opensim_version": str(ind_data["opensim_version"].item()),
        "sampled_frames": idx.tolist(),
        "timestamp_max_abs_diff_s": ts_diff,
        "max_assembly_diff_si": float(ind_data["max_assembly_diff"].item()),
        "body_positions_max_abs_diff_m": bpos_diff,
        "body_rotations_max_abs_diff": brot_diff,
        "joint_centers_max_abs_diff_m": jpos_diff,
        "virtual_markers_max_abs_diff_m": mpos_diff,
        "passed": bool(passed),
    }
