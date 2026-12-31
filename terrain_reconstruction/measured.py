"""Read measured terrain profiles and record what was checked before estimation."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from .scene import Terrain

_TERRAIN_HINT = re.compile(
    r"terrain|height[_-]?(map|field)|ground|floor|slope|ramp|incline|stair|riser|tread|"
    r"step[_-]?(height|rise|depth|width)|elevation",
    re.IGNORECASE,
)


def sidecars(source: Path) -> tuple[Path, ...]:
    """Return both motion-specific measured profile names, most specific first."""
    stems = dict.fromkeys((source.stem, source.stem.removesuffix("_poses")))
    return tuple(source.with_name(f"{stem}.terrain.json") for stem in stems)


def _parse(text: str | bytes, origin: str) -> Terrain:
    try:
        payload = json.loads(text)
        if not isinstance(payload, dict):
            raise TypeError("expected a terrain object")
        if not isinstance(payload.get("axis"), list) or any(
            type(v) not in (float, int) for v in payload["axis"]
        ):
            raise ValueError("axis must be a two-element numeric array")
        payload["axis"] = tuple(payload["axis"])
        for name in ("start", "end", "z0", "z1", "lateral"):
            if name in payload and type(payload[name]) not in (float, int):
                raise ValueError(f"{name} must be a number")
        if type(payload.get("steps", 0)) is not int:
            raise ValueError("steps must be an integer")
        return Terrain(**payload)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"Invalid measured terrain at {origin}: {exc}") from exc


def _unrecognized_files(source: Path, supported: tuple[Path, ...]) -> list[str]:
    """Detect other terrain filenames without matching the motion name itself."""
    stems = (source.stem, source.stem.removesuffix("_poses"))
    unknown = []
    for path in source.parent.iterdir():
        if path == source or path in supported or not path.is_file():
            continue
        for stem in stems:
            suffix = path.name.removeprefix(stem)
            if suffix != path.name and suffix.startswith((".", "_", "-")) and _TERRAIN_HINT.search(suffix):
                unknown.append(str(path))
                break
    return sorted(unknown)


def read_measured(source: Path, measured_path: Path | None = None) -> tuple[Terrain | None, dict]:
    """Resolve explicit JSON, motion sidecars or an embedded UTF-8 JSON scalar."""
    with source.open("rb") as f:
        evidence = {"motion": str(source), "motion_sha256": hashlib.file_digest(f, "sha256").hexdigest()}
    paths = sidecars(source) if measured_path is None else (measured_path,)
    evidence["checked_files"] = [str(p) for p in paths]
    profiles = {}
    for path in paths:
        if measured_path is None and not path.exists():
            continue
        raw = path.read_bytes()
        profiles[str(path)] = _parse(raw, str(path))
        evidence.setdefault("measured_sha256", {})[str(path)] = hashlib.sha256(raw).hexdigest()

    if measured_path is None:
        with np.load(source, allow_pickle=False) as motion:
            evidence["npz_fields"] = sorted(motion.files)
            if "terrain_json" in motion.files:
                try:
                    text = motion["terrain_json"].item()
                except ValueError as exc:
                    raise ValueError(f"Expected a JSON string at {source}#terrain_json") from exc
                profiles["terrain_json"] = _parse(text, f"{source}#terrain_json")
        if not profiles:
            hints = [key for key in evidence["npz_fields"] if _TERRAIN_HINT.search(key)]
            hints.extend(_unrecognized_files(source, paths))
            if hints:
                raise ValueError(
                    f"Unrecognized terrain data {hints}. Supply a valid --measured JSON profile."
                )
            return None, evidence

    profile = next(iter(profiles.values()))
    if any(other != profile for other in profiles.values()):
        raise ValueError(f"Conflicting measured profiles {list(profiles)}. Select one with --measured.")
    evidence["measured_sources"] = list(profiles)
    return profile, evidence
