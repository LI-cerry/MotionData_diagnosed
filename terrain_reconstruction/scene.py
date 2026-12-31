"""Longitudinal terrain profiles and their collidable MuJoCo scenes."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import mujoco

HALF_WIDTH = 0.8
LANDING_LENGTH = 2.0


@dataclass(frozen=True)
class Terrain:
    """World-aligned profile [m]. The first and last risers lie at start and end."""

    kind: str
    axis: tuple[float, float]
    start: float
    end: float
    z0: float
    z1: float
    steps: int = 0
    lateral: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in ("flat", "slope", "stairs"):
            raise ValueError(f"Unknown terrain {self.kind!r}")
        if len(self.axis) != 2 or not np.isclose(np.linalg.norm(self.axis), 1, atol=1e-7, rtol=0):
            raise ValueError("Terrain axis must be a horizontal unit vector")
        if not np.isfinite([self.start, self.end, self.z0, self.z1, self.lateral]).all():
            raise ValueError("Non-finite terrain parameters")
        if min(self.z0, self.z1) != 0 or (self.z0 == self.z1) != (self.kind == "flat"):
            raise ValueError("The lower landing must be at z=0 with a rise only for slopes and stairs")
        if self.kind == "stairs":
            if not isinstance(self.steps, (int, np.integer)) or self.steps < 1:
                raise ValueError("Expected a positive integer number of risers")
        elif self.steps:
            raise ValueError("Only stairs may have risers")
        if self.kind != "flat":
            if self.steps == 1 and self.end != self.start:
                raise ValueError("A single riser requires start == end")
            if self.steps != 1 and self.end <= self.start:
                raise ValueError("Expected end > start along the travel direction")

    def height(self, s: np.ndarray) -> np.ndarray:
        """Surface height [m] along s = xy @ axis, extended over both landings."""
        s = np.asarray(s, dtype=float)
        if self.kind == "flat":
            return np.zeros_like(s)
        if self.kind == "slope":
            return np.interp(s, [self.start, self.end], [self.z0, self.z1])
        # At a vertical wall a downward ray first encounters the higher tread.
        side = "right" if self.z1 > self.z0 else "left"
        index = np.searchsorted(np.linspace(self.start, self.end, self.steps), s, side=side)
        return self.z0 + (self.z1 - self.z0) * (index / self.steps)


def _numbers(*values: float) -> str:
    return " ".join(format(value, ".16g") for value in values)


def export_scene(base_xml: Path, terrain: Terrain, path: Path) -> mujoco.MjModel:
    """Add solid world geoms to an MJCF with a named floor at z=0."""
    import mujoco

    if path.resolve() == base_xml.resolve():
        raise ValueError("Use a separate output path for the terrain scene")
    tree = ET.parse(base_xml)
    world = tree.find("worldbody")
    assets = tree.find("asset")
    if world is None or world.find("geom[@name='floor']") is None:
        raise ValueError("Expected a worldbody with a floor geom named floor at z=0")
    if assets is None:
        assets = ET.SubElement(tree.getroot(), "asset")
    x, y = terrain.axis
    axes = _numbers(x, y, 0, -y, x, 0)

    def add(name: str, s: float, z: float, color: str, **attrs: str) -> None:
        pos = _numbers(s * x - terrain.lateral * y, s * y + terrain.lateral * x, z)
        ET.SubElement(
            world,
            "geom",
            name="terrain_" + name,
            pos=pos,
            xyaxes=axes,
            group="1",
            contype="1",
            conaffinity="1",
            rgba=color,
            **attrs,
        )

    def box(name: str, center: float, length: float, height: float, color: str) -> None:
        size = _numbers(length / 2, HALF_WIDTH, height / 2)
        add(name, center, height / 2, color, type="box", size=size)

    high = max(terrain.z0, terrain.z1)
    if terrain.kind != "flat":
        center = terrain.end + LANDING_LENGTH / 2 if terrain.z1 else terrain.start - LANDING_LENGTH / 2
        box("platform", center, LANDING_LENGTH, high, "0.30 0.45 0.56 1")
    if terrain.kind == "stairs":
        edges = np.linspace(terrain.start, terrain.end, terrain.steps)
        colors = ("0.33 0.50 0.60 1", "0.40 0.58 0.68 1")
        for i, (left, right) in enumerate(pairwise(edges)):
            center = (left + right) / 2
            box(f"step_{i + 1}", center, right - left, float(terrain.height(center)), colors[i % 2])
    elif terrain.kind == "slope":
        # A triangular prism leaves no exposed low-end lip or high-end gap.
        length = terrain.end - terrain.start
        top = length if terrain.z1 else 0
        vertices = [
            _numbers(u, v, z)
            for v in (-HALF_WIDTH, HALF_WIDTH)
            for u, z in ((0, 0), (length, 0), (top, high))
        ]
        ET.SubElement(assets, "mesh", name="ramp_solid", vertex=" ".join(vertices))
        add("slope", terrain.start, 0, "0.36 0.57 0.65 1", type="mesh", mesh="ramp_solid")

    path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(path, encoding="utf-8")
    return mujoco.MjModel.from_xml_path(str(path))
