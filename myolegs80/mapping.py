"""Build the two GMR-Fit task tables from the MuscleMimic full-body mapping."""

import json
from pathlib import Path

import mujoco

from .runtime import MUSCLEMIMIC

REFERENCE = MUSCLEMIMIC / "loco_mujoco/smpl/gmr_configs/smplh_to_myofullbody.json"
BODY_MAP = {
    "pelvis": "pelvis",
    **{
        f"{body}_{side}": f"{name}_{joint}"
        for side, name in (("l", "left"), ("r", "right"))
        for body, joint in (("femur", "hip"), ("tibia", "knee"), ("calcn", "ankle"), ("toes", "foot"))
    },
}


def export_mapping(model: mujoco.MjModel, path: Path) -> None:
    """Preserve the original lower-limb weights and pelvis-first fitting order."""
    config = json.loads(REFERENCE.read_text(encoding="utf-8"))
    if config["robot_root_name"] != "pelvis" or config["human_root_name"] != "pelvis":
        raise ValueError("GMR-Fit expects pelvis as the root")
    for body in BODY_MAP:
        model.body(body)  # Fail before GMR can index a missing body with -1.
    for stage in (1, 2):
        key = f"ik_match_table{stage}"
        table = {body: config[key][body] for body in BODY_MAP}
        if not config[f"use_{key}"] or any(row[0] != BODY_MAP[body] for body, row in table.items()):
            raise ValueError(f"Incompatible MuscleMimic mapping in {key}")
        config[key] = table
    config["human_scale_table"] = {name: config["human_scale_table"][name] for name in BODY_MAP.values()}
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
