"""Read the single MATLAB v5 MCOS table used by Camargo and join on Header."""

from io import BytesIO
from pathlib import Path
from struct import unpack_from

import numpy as np
from scipy.io import loadmat


def _table_properties(workspace: np.ndarray) -> np.ndarray:
    """Decode the first nested miMATRIX, using only SciPy's public MAT reader.

    The function workspace has an eight-byte mini-header. The two unnamed
    arrays in it get the same SciPy key, so load only the first array. Restore
    the MAT v5 descriptive header in memory and preserve version/byte order.
    """
    data = workspace.tobytes()
    if len(data) < 16 or data[2:4] not in (b"IM", b"MI"):
        raise ValueError("Unrecognized MCOS workspace header")
    order = "<" if data[2:4] == b"IM" else ">"
    tag, size = unpack_from(order + "II", data, 8)
    if tag != 14 or size > len(data) - 16:
        raise ValueError("Expected a complete miMATRIX in the MCOS workspace")
    prefix = b"MATLAB 5.0 MAT-file".ljust(116) + bytes(8) + data[:4]
    nested = loadmat(BytesIO(prefix + data[8 : 16 + size]))
    wrapper = nested["__function_workspace__"]["MCOS"].item()
    if wrapper["s2"].item() != b"FileWrapper__":
        raise ValueError("Unsupported MCOS file wrapper")
    slots = wrapper["arr"].item().ravel()
    # Dynamic and static recordings differ in trailing metadata fields.
    if len(slots) not in (11, 12) or slots[3].item() != 2:
        raise ValueError("Expected a single two-dimensional Camargo table")
    return slots


def read_table(path: Path) -> dict[str, np.ndarray]:
    """Return the original variable names and unmodified values in table order.

    Scope: Camargo's scalar MATLAB v5 tables with numeric or cellstr variables.
    Other top-level variables such as trialStarts are not time series.
    """
    raw = loadmat(path, appendmat=False)
    try:
        table = raw["None"]
        if table["s1"].item() != b"MCOS" or table["s2"].item() != b"table":
            raise ValueError("Expected a MATLAB MCOS table")
        slots = _table_properties(raw["__function_workspace__"])
        # Table properties in the Camargo file layout: data, nrows, nvars, varnames.
        columns = slots[2].ravel()
        nrows, nvars = slots[4].item(), slots[6].item()
        names = [name.item() for name in slots[7].ravel()]
        if len(columns) != nvars or len(names) != nvars or len(set(names)) != nvars:
            raise ValueError("Duplicate names or inconsistent table column counts")
        result = {}
        for name, values in zip(names, columns, strict=True):
            if values.ndim != 2 or values.shape[0] != nrows:
                raise ValueError(f"Invalid dimensions for {name!r}")
            if values.dtype == object:
                values = np.asarray([item.item() for item in values.ravel()]).reshape(values.shape)
            result[name] = values[:, 0] if values.shape[1] == 1 else values
        if "Header" not in result or result["Header"].ndim != 1:
            raise ValueError("Missing scalar Header column")
        return result
    except (KeyError, IndexError, ValueError, TypeError, AttributeError) as exc:
        raise ValueError(f"Unsupported or invalid Camargo table in {path}: {exc}") from exc


def match_times(ik_header: np.ndarray, marker_header: np.ndarray, tolerance_s: float = 1e-7) -> np.ndarray:
    """Match each IK Header to one Marker row, or -1. Never interpolate or reuse a row."""
    t, m = (np.asarray(h, dtype=float) for h in (ik_header, marker_header))
    if not np.isfinite(tolerance_s) or tolerance_s < 0:
        raise ValueError("Time tolerance must be finite and nonnegative")
    for h in (t, m):
        if h.ndim != 1 or not np.isfinite(h).all() or np.any(np.diff(h) <= 0):
            raise ValueError("Headers must be finite, one-dimensional and strictly increasing")
    first = np.searchsorted(m, t - tolerance_s, side="left")
    stop = np.searchsorted(m, t + tolerance_s, side="right")
    matched = first < stop
    if np.any(stop - first > 1) or np.any(np.diff(first[matched]) == 0):
        raise ValueError("Ambiguous time match: expected a one-to-one mapping")
    return np.where(matched, first, -1)
