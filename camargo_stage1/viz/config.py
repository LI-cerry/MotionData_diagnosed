"""Centralized visual and resource configuration for OpenSim bone rendering."""

from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GEOMETRY_DIR = WORKSPACE_ROOT / "data" / "OpenSim_Geometry"


def hex_to_rgb(hex_color: str) -> tuple[float, float, float]:
    """Convert '#RRGGBB' into normalized float RGB in [0, 1]."""
    text = hex_color.strip().lstrip("#")
    if len(text) != 6:
        raise ValueError(f"Expected 6-digit hex color, got {hex_color!r}")
    return (
        int(text[0:2], 16) / 255.0,
        int(text[2:4], 16) / 255.0,
        int(text[4:6], 16) / 255.0,
    )


# Stage 2 color palette (low-saturation biomechanics style)
BACKGROUND_HEX = "#F7F9FB"
BACKGROUND_RGB = hex_to_rgb(BACKGROUND_HEX)

BONE_HEX = "#D5D9DE"
BONE_RGB = hex_to_rgb(BONE_HEX)

SKELETON_LINE_HEX = "#5E6D7C"
SKELETON_LINE_RGB = hex_to_rgb(SKELETON_LINE_HEX)
SKELETON_JOINT_HEX = "#3E4C59"
SKELETON_JOINT_RGB = hex_to_rgb(SKELETON_JOINT_HEX)

MARKER_COLORS_HEX = {
    "L": "#4F7FA8",  # low-saturation blue
    "R": "#B8794B",  # low-saturation orange
    "C": "#788693",  # neutral gray-blue
}
MARKER_COLORS_RGB = {k: hex_to_rgb(v) for k, v in MARKER_COLORS_HEX.items()}

RESIDUAL_LINE_HEX = "#6E7B88"
RESIDUAL_LINE_RGB = hex_to_rgb(RESIDUAL_LINE_HEX)
RESIDUAL_HIGHLIGHT_HEX = "#B5384B"
RESIDUAL_HIGHLIGHT_RGB = hex_to_rgb(RESIDUAL_HIGHLIGHT_HEX)
RESIDUAL_THRESHOLD_MM = 40.0

# Visualization radii (meters; do not represent physical marker sizes)
MEASURED_MARKER_RADIUS_M = 0.005  # 5 mm solid sphere
VIRTUAL_MARKER_RADIUS_M = 0.007  # 7 mm hollow rings / wireframe sphere

# Layer defaults
DEFAULT_SHOW_TORSO = False
DEFAULT_BONE_OPACITY = 1.0
DEFAULT_SHOW_SKELETON = False
DEFAULT_SHOW_MARKERS = False
DEFAULT_SHOW_RESIDUALS = False

# Stage 3 defaults
DEFAULT_SHOW_WORLD_ORIGIN_AXES = False
DEFAULT_FOLLOW_PELVIS_HEADING = False
PELVIS_TRAIL_FULL_HEX = "#B8C4CE"
PELVIS_TRAIL_FULL_RGB = hex_to_rgb(PELVIS_TRAIL_FULL_HEX)
PELVIS_TRAIL_ACTIVE_HEX = "#007A70"
PELVIS_TRAIL_ACTIVE_RGB = hex_to_rgb(PELVIS_TRAIL_ACTIVE_HEX)
HUD_GIZMO_SIZE_PX = 84

# Bodies classified as upper-body torso layer (optional, hidden by default)
TORSO_BODIES = frozenset({"torso"})

# Coordinate axis colors (X red, Y green, Z blue)
AXIS_COLORS_RGB = (
    hex_to_rgb("#C45B5B"),
    hex_to_rgb("#4E9A6F"),
    hex_to_rgb("#4F7FB8"),
)
