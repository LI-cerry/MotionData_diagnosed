"""Reconstruct a terrain profile and support mask for one AMASS motion."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import export_scene, reconstruct
from .measured import sidecars


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--kind", choices=("flat", "slope", "stairs"), required=True)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument(
        "--measured", type=Path, help="Measured terrain JSON, overriding automatic discovery"
    )
    parser.add_argument("--output", type=Path, required=True, help="Output terrain .json file")
    parser.add_argument("--base-xml", type=Path, help="Also export a matching MuJoCo XML scene")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing outputs")
    args = parser.parse_args()
    output = args.output
    if output.suffix != ".json":
        parser.error("--output must have the .json extension")
    paths = [output, output.with_suffix(".stance.npz"), output.with_suffix(".diagnostics.json")]
    if args.base_xml:
        paths.append(output.with_suffix(".xml"))
    inputs = [args.source, args.measured, args.base_xml, *sidecars(args.source)]
    protected = {p.resolve() for p in inputs if p is not None}
    for path in paths:
        if path.resolve() in protected:
            parser.error(f"Use a separate output path, {path} is reserved for input")
        if path.exists() and not args.overwrite:
            parser.error(f"{path} exists. Use --overwrite to replace outputs")

    try:
        terrain, stance, report = reconstruct(
            args.source, args.models, args.kind, measured_path=args.measured
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as tmp:
            staged = [Path(tmp) / path.name for path in paths]
            for path, content in ((staged[0], asdict(terrain)), (staged[2], report)):
                path.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            np.savez_compressed(
                staged[1], stance=stance, side_order=["r", "l"], frequency=report["fit"]["source_fps"]
            )
            if args.base_xml:
                export_scene(args.base_xml, terrain, staged[3])
            for src, dst in zip(staged, paths, strict=True):
                src.replace(dst)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"{report['source']} {terrain.kind} profile, {len(stance)} frames")
    print(*paths, sep="\n")


if __name__ == "__main__":
    main()
