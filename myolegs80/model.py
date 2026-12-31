"""Export the passive-torso MyoLegs80 model for GMR-Fit."""

from pathlib import Path

import mujoco
import myo_sim
import numpy as np
from myo_sim.build.compose import sanitize_spec_xml


def _check_round_trip(source: mujoco.MjModel, model: mujoco.MjModel) -> None:
    """Check the model layout and fields needed to interpret a trajectory."""
    if (
        (model.nq, model.nv, model.nu, model.ntendon, model.neq) != (35, 34, 80, 80, 14)
        or model.joint(0).name != "root"
        or model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE
        or model.body("torso").jntnum[0] != 0
        or not np.all(model.actuator_dyntype == mujoco.mjtDyn.mjDYN_MUSCLE)
        or not np.all(model.eq_type == mujoco.mjtEq.mjEQ_JOINT)
    ):
        raise ValueError("Expected myo_sim myolegs with a free root and passive torso")

    if source.names != model.names:
        raise ValueError("MJCF export changed the model's object names or order")
    for field in (
        "qpos0",
        "jnt_type",
        "jnt_range",
        "jnt_limited",
        "jnt_qposadr",
        "jnt_dofadr",
        "eq_obj1id",
        "eq_obj2id",
        "eq_data",
        "actuator_trnid",
        "geom_type",
        "geom_bodyid",
        "geom_contype",
        "geom_conaffinity",
    ):
        if not np.array_equal(getattr(source, field), getattr(model, field)):
            raise ValueError(f"MJCF export changed {field}")


def export_model(path: Path) -> mujoco.MjModel:
    """Write a local MJCF with the installed myo_sim assets and a z=0 m floor."""
    spec = myo_sim.load_spec("myolegs")
    # The default scene stands on a raised cylinder above a recessed plane.
    # Only remove direct world geoms, leaving the anatomical subtree intact.
    for geom in list(spec.worldbody.geoms):
        if geom.name == "floor":
            geom.pos[:] = 0
        else:
            spec.delete(geom)
    if not spec.worldbody.geoms:
        spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[7, 7, 0.1])

    source = spec.compile()
    # myo_sim restores collision masks lost through attached XML defaults.
    # Keep its resolved meshdir and texturedir so no assets need copying.
    xml = sanitize_spec_xml(spec.to_xml(), model=source)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(xml, encoding="utf-8")
    model = mujoco.MjModel.from_xml_path(str(path))
    _check_round_trip(source, model)
    return model
