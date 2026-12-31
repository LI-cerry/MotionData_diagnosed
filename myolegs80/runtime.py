"""Locate the local MuscleMimic checkout and optional offline Python sources."""

import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MUSCLEMIMIC = ROOT / "MuscleMimic"
GMR_COMMIT = "7c3e77bca3d086326a0f2ca6df52afdf2cb469be"
SMPLX_COMMIT = "a5b8e4ac14f79f3f33fd2cf2a16e6f507146b813"


def prepare_imports() -> None:
    """Prefer installed modules. Only supplement missing packages for this process."""
    if str(MUSCLEMIMIC) not in sys.path:
        sys.path.insert(0, str(MUSCLEMIMIC))
    cache = Path(os.environ.get("UV_CACHE_DIR", Path.home() / ".cache" / "uv"))
    for name, pattern in (
        ("general_motion_retargeting", f"git-v2/checkouts/*/{GMR_COMMIT[:7]}"),
        ("smplx", f"git-v2/checkouts/*/{SMPLX_COMMIT[:7]}"),
        ("musclemimic_models", "archive-v0/*/musclemimic_models-1.0.5.dist-info/.."),
    ):
        if importlib.util.find_spec(name) is not None:
            continue
        roots = [p.resolve() for p in cache.glob(pattern) if (p / name / "__init__.py").is_file()]
        if len(roots) != 1:
            raise ImportError(
                f"Cannot resolve {name} in the current interpreter or {cache / pattern}. "
                "Point PYTHONPATH to its local package root."
            )
        sys.path.append(str(roots[0]))
