"""Convert one or more local AMASS motions through MuscleMimic GMR-Fit."""

import argparse
import logging
import os
import sys
from pathlib import Path

from .runtime import ROOT, prepare_imports

EXAMPLE = "KIT/3/walk_6m_straight_line04_poses"
LOG = logging.getLogger("myolegs80")


def select_motions(root: Path, inputs: list[str]) -> list[Path]:
    """Expand AMASS names, files and directories to unique relative NPZ paths."""
    root = root.resolve(strict=True)
    selected = {}
    for value in inputs:
        path = Path(value).expanduser()
        if not path.is_absolute() and not path.exists():
            path = root / path
        if not path.exists() and path.suffix != ".npz":
            path = Path(str(path) + ".npz")
        path = path.resolve(strict=True)
        path.relative_to(root)
        files = sorted(path.rglob("*_poses.npz")) if path.is_dir() else [path]
        if not files:
            raise ValueError(f"No *_poses.npz files in {path}")
        for file in files:
            if file.suffix != ".npz":
                raise ValueError(f"Expected an AMASS .npz file: {file}")
            selected[file.resolve().relative_to(root)] = None
    return list(selected)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motions", nargs="*", default=[EXAMPLE], help="AMASS IDs, files or directories")
    parser.add_argument("--amass-root", type=Path, default=ROOT / "data/AMASS")
    parser.add_argument(
        "--models", type=Path, default=ROOT / "models", help="Directory with SMPLH_NEUTRAL.pkl"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument(
        "--target-fps", type=int, default=30, help="GMR target rate in Hz (actual rate may differ)"
    )
    parser.add_argument(
        "--offset-to-ground", action="store_true", help="Enable GMR per-frame height alignment"
    )
    parser.add_argument("--overwrite", action="store_true", help="Recompute existing motion files")
    parser.add_argument("--dry-run", action="store_true", help="List inputs without loading models")
    args = parser.parse_args()
    if args.target_fps <= 0:
        parser.error("--target-fps must be positive")
    try:
        motions = select_motions(args.amass_root, args.motions)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"{len(motions)} AMASS motion(s)", flush=True)
    if args.dry_run:
        try:
            for name in motions:
                print(name)
        except BrokenPipeError:
            return 0
        return 0

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    os.environ["SMPL_MODEL_PATH"] = str(args.models.resolve(strict=True))
    os.environ["CONVERTED_AMASS_PATH"] = str(args.output.resolve())
    prepare_imports()
    from .pipeline import Pipeline

    pipeline = Pipeline(args.models.resolve(), args.output.resolve(), args.target_fps, args.offset_to_ground)
    failures = 0
    for i, motion in enumerate(motions, start=1):
        LOG.info("[%d/%d] %s", i, len(motions), motion)
        try:
            pipeline.convert(args.amass_root.resolve(), motion, overwrite=args.overwrite)
        except Exception:
            LOG.exception("Failed to convert %s", motion)
            failures += 1
    LOG.info("Completed %d/%d motions, %d failed", len(motions) - failures, len(motions), failures)
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
