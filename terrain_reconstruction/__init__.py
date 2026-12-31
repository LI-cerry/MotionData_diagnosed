"""Terrain geometry and support inference for AMASS motions."""

from pathlib import Path

import numpy as np

from .measured import read_measured
from .scene import Terrain, export_scene

__all__ = ["Terrain", "export_scene", "reconstruct"]


def reconstruct(
    source: Path,
    models: Path,
    kind: str,
    foot_centers: np.ndarray | None = None,
    *,
    measured_path: Path | None = None,
) -> tuple[Terrain, np.ndarray, dict]:
    """Return a metric profile, [T, 2] right/left support mask and provenance.

    Without foot centers, T is the original AMASS frame count. Optional world
    foot centers [T, 2, 3] in metres select the target motion time grid.
    """
    measured, evidence = read_measured(source, measured_path)
    if measured is not None and measured.kind != kind:
        raise ValueError(f"Measured terrain is {measured.kind!r}, requested {kind!r}")

    from .fit import fit_terrain

    terrain, stance, diagnostics = fit_terrain(source, models, kind, foot_centers, measured)
    if measured is not None and terrain != measured:
        raise ValueError("Fitting changed the supplied terrain profile")
    return (
        terrain,
        stance,
        {
            "source": "measured" if measured is not None else "estimated",
            "evidence": evidence,
            "fit": diagnostics,
        },
    )
