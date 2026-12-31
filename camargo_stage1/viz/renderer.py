"""OpenGL 3.3 Core + GLFW renderer for OpenSim anatomical meshes (Stage 2 static & Stage 3 dual-view).

Coordinate convention:
  OpenSim Ground (right-handed, Y-up, meters) == OpenGL World (right-handed, Y-up, meters).
  No axis swapping, no mirroring, no artificial positional or rotational offsets.
  Row-major NumPy float32 4x4 matrices are uploaded with transpose=GL_TRUE.
"""

from dataclasses import dataclass
import ctypes
import math

import glfw
import numpy as np
from OpenGL import GL
from PIL import Image

from .config import (
    AXIS_COLORS_RGB,
    BACKGROUND_RGB,
    BONE_RGB,
    DEFAULT_BONE_OPACITY,
    DEFAULT_SHOW_MARKERS,
    DEFAULT_SHOW_RESIDUALS,
    DEFAULT_SHOW_SKELETON,
    DEFAULT_SHOW_TORSO,
    DEFAULT_SHOW_WORLD_ORIGIN_AXES,
    HUD_GIZMO_SIZE_PX,
    MARKER_COLORS_RGB,
    MEASURED_MARKER_RADIUS_M,
    PELVIS_TRAIL_ACTIVE_RGB,
    PELVIS_TRAIL_FULL_RGB,
    RESIDUAL_HIGHLIGHT_RGB,
    RESIDUAL_LINE_RGB,
    RESIDUAL_THRESHOLD_MM,
    SKELETON_JOINT_RGB,
    SKELETON_LINE_RGB,
    VIRTUAL_MARKER_RADIUS_M,
)
from .geometry import BoneMeshAsset, LoadedModelGeometries
from .kinematics import MotionFrame


_BONE_VERT_SHADER = """
#version 330 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aNormal;

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProj;
uniform mat3 uNormalMat;

out vec3 vWorldPos;
out vec3 vWorldNormal;

void main() {
    vec4 wp = uModel * vec4(aPos, 1.0);
    vWorldPos = wp.xyz;
    vWorldNormal = normalize(uNormalMat * aNormal);
    gl_Position = uProj * uView * wp;
}
"""

_BONE_FRAG_SHADER = """
#version 330 core
in vec3 vWorldPos;
in vec3 vWorldNormal;

uniform vec3 uColor;
uniform float uAlpha;
uniform vec3 uCamPos;
uniform vec3 uKeyDir;
uniform vec3 uFillDir;
uniform vec3 uRimDir;

out vec4 FragColor;

void main() {
    vec3 N = normalize(vWorldNormal);
    if (!gl_FrontFacing) {
        N = -N;
    }
    vec3 V = normalize(uCamPos - vWorldPos);
    vec3 Lk = normalize(uKeyDir);
    vec3 Lf = normalize(uFillDir);
    vec3 Lr = normalize(uRimDir);

    float hemi = 0.5 + 0.5 * N.y;
    vec3 ambient = mix(vec3(0.32, 0.34, 0.37), vec3(0.42, 0.44, 0.47), hemi);

    float diffKey = max(dot(N, Lk), 0.0);
    float diffFill = max(dot(N, Lf), 0.0);
    float diffRim = max(dot(N, Lr), 0.0);

    vec3 Hk = normalize(Lk + V);
    float spec = pow(max(dot(N, Hk), 0.0), 28.0) * 0.09;

    vec3 lit = uColor * (ambient + 0.56 * diffKey + 0.24 * diffFill + 0.14 * diffRim) + vec3(spec);
    FragColor = vec4(clamp(lit, 0.0, 1.0), uAlpha);
}
"""

_FLAT_VERT_SHADER = """
#version 330 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aColor;

uniform mat4 uView;
uniform mat4 uProj;

out vec3 vColor;

void main() {
    vColor = aColor;
    gl_Position = uProj * uView * vec4(aPos, 1.0);
}
"""

_FLAT_FRAG_SHADER = """
#version 330 core
in vec3 vColor;
uniform float uAlpha;
out vec4 FragColor;

void main() {
    FragColor = vec4(vColor, uAlpha);
}
"""

_TRAIL_VERT_SHADER = """
#version 330 core
layout (location = 0) in vec3 aPos;
uniform mat4 uView;
uniform mat4 uProj;
void main() {
    gl_Position = uProj * uView * vec4(aPos, 1.0);
}
"""

_TRAIL_FRAG_SHADER = """
#version 330 core
uniform vec3 uColor;
uniform float uAlpha;
out vec4 FragColor;
void main() {
    FragColor = vec4(uColor, uAlpha);
}
"""


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Right-handed row-major view matrix (world -> camera)."""
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    f = target - eye
    f = f / np.linalg.norm(f)
    s = np.cross(f, up)
    s = s / np.linalg.norm(s)
    u = np.cross(s, f)
    M = np.eye(4, dtype=np.float64)
    M[0, :3] = s
    M[1, :3] = u
    M[2, :3] = -f
    M[0, 3] = -np.dot(s, eye)
    M[1, 3] = -np.dot(u, eye)
    M[2, 3] = np.dot(f, eye)
    return M


def ortho_matrix(half_w: float, half_h: float, near: float, far: float) -> np.ndarray:
    """Right-handed row-major orthographic projection matrix."""
    M = np.zeros((4, 4), dtype=np.float64)
    M[0, 0] = 1.0 / half_w
    M[1, 1] = 1.0 / half_h
    M[2, 2] = -2.0 / (far - near)
    M[2, 3] = -(far + near) / (far - near)
    M[3, 3] = 1.0
    return M


def perspective_matrix(fovy_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    """Right-handed row-major perspective projection matrix."""
    f = 1.0 / math.tan(math.radians(fovy_deg) * 0.5)
    M = np.zeros((4, 4), dtype=np.float64)
    M[0, 0] = f / aspect
    M[1, 1] = f
    M[2, 2] = (far + near) / (near - far)
    M[2, 3] = (2.0 * far * near) / (near - far)
    M[3, 2] = -1.0
    return M


def _compile_program(vert_src: str, frag_src: str) -> int:
    def compile_shader(src: str, kind: int) -> int:
        sid = GL.glCreateShader(kind)
        GL.glShaderSource(sid, src)
        GL.glCompileShader(sid)
        if not GL.glGetShaderiv(sid, GL.GL_COMPILE_STATUS):
            log = GL.glGetShaderInfoLog(sid).decode("utf-8", errors="replace")
            raise RuntimeError(f"Shader compile error:\n{log}")
        return sid

    vs = compile_shader(vert_src, GL.GL_VERTEX_SHADER)
    fs = compile_shader(frag_src, GL.GL_FRAGMENT_SHADER)
    prog = GL.glCreateProgram()
    GL.glAttachShader(prog, vs)
    GL.glAttachShader(prog, fs)
    GL.glLinkProgram(prog)
    GL.glDeleteShader(vs)
    GL.glDeleteShader(fs)
    if not GL.glGetProgramiv(prog, GL.GL_LINK_STATUS):
        log = GL.glGetProgramInfoLog(prog).decode("utf-8", errors="replace")
        raise RuntimeError(f"Program link error:\n{log}")
    return prog


def _create_uv_sphere(radius: float = 1.0, lat: int = 16, lon: int = 24) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    verts, norms, faces = [], [], []
    for i in range(lat + 1):
        theta = math.pi * i / lat
        sin_t, cos_t = math.sin(theta), math.cos(theta)
        for j in range(lon + 1):
            phi = 2.0 * math.pi * j / lon
            nx, ny, nz = sin_t * math.cos(phi), cos_t, sin_t * math.sin(phi)
            norms.append((nx, ny, nz))
            verts.append((radius * nx, radius * ny, radius * nz))
    stride = lon + 1
    for i in range(lat):
        for j in range(lon):
            a = i * stride + j
            b = a + stride
            faces.append((a, b, a + 1))
            faces.append((a + 1, b, b + 1))
    return (
        np.asarray(verts, dtype=np.float32),
        np.asarray(norms, dtype=np.float32),
        np.asarray(faces, dtype=np.int32),
    )


def _create_cylinder_z(radius: float = 1.0, segments: int = 14) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit-height cylinder aligned along +Z from z=0 to z=1."""
    verts, norms, faces = [], [], []
    for z in (0.0, 1.0):
        for j in range(segments):
            a = 2.0 * math.pi * j / segments
            cx, cy = math.cos(a), math.sin(a)
            verts.append((radius * cx, radius * cy, z))
            norms.append((cx, cy, 0.0))
    for j in range(segments):
        jn = (j + 1) % segments
        a, b = j, jn
        c, d = segments + j, segments + jn
        faces.append((a, b, d))
        faces.append((a, d, c))
    return (
        np.asarray(verts, dtype=np.float32),
        np.asarray(norms, dtype=np.float32),
        np.asarray(faces, dtype=np.int32),
    )


def _create_cone_z(radius: float = 1.0, height: float = 1.0, segments: int = 14) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cone pointing along +Z from base z=0 to tip z=height."""
    verts, norms, faces = [], [], []
    slope = radius / height
    for j in range(segments):
        a = 2.0 * math.pi * j / segments
        cx, cy = math.cos(a), math.sin(a)
        n = np.array([cx, cy, slope])
        n /= np.linalg.norm(n)
        verts.append((radius * cx, radius * cy, 0.0))
        norms.append(tuple(n))
    tip_idx = segments
    verts.append((0.0, 0.0, height))
    norms.append((0.0, 0.0, 1.0))
    for j in range(segments):
        jn = (j + 1) % segments
        faces.append((j, jn, tip_idx))
    return (
        np.asarray(verts, dtype=np.float32),
        np.asarray(norms, dtype=np.float32),
        np.asarray(faces, dtype=np.int32),
    )


def _create_hollow_marker_rings(
    radius: float = 1.0,
    ring_radius: float = 0.14,
    major: int = 28,
    minor: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Three orthogonal thin tori forming a crisp hollow virtual marker cage."""
    all_v, all_n, all_f = [], [], []
    rot_mats = [
        np.eye(3, dtype=np.float64),
        np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64),
        np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=np.float64),
    ]
    r_tube = radius * ring_radius
    offset = 0
    for R in rot_mats:
        for i in range(major):
            u = 2.0 * math.pi * i / major
            cu, su = math.cos(u), math.sin(u)
            for j in range(minor):
                v = 2.0 * math.pi * j / minor
                cv, sv = math.cos(v), math.sin(v)
                x = (radius + r_tube * cv) * cu
                y = (radius + r_tube * cv) * su
                z = r_tube * sv
                all_v.append(R @ np.array([x, y, z]))
                all_n.append(R @ np.array([cv * cu, cv * su, sv]))
        for i in range(major):
            inext = (i + 1) % major
            for j in range(minor):
                jnext = (j + 1) % minor
                a = offset + i * minor + j
                b = offset + inext * minor + j
                c = offset + inext * minor + jnext
                d = offset + i * minor + jnext
                all_f.append((a, b, c))
                all_f.append((a, c, d))
        offset += major * minor
    return (
        np.asarray(all_v, dtype=np.float32),
        np.asarray(all_n, dtype=np.float32),
        np.asarray(all_f, dtype=np.int32),
    )


def _segment_transform(p0: np.ndarray, p1: np.ndarray, radius: float) -> np.ndarray | None:
    """Return 4x4 transform mapping unit +Z cylinder [0,1] onto segment p0 -> p1."""
    vec = p1 - p0
    length = float(np.linalg.norm(vec))
    if length < 1e-6:
        return None
    z_axis = vec / length
    ref = np.array([0.0, 1.0, 0.0]) if abs(z_axis[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x_axis = np.cross(ref, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    M = np.eye(4, dtype=np.float64)
    M[:3, 0] = x_axis * radius
    M[:3, 1] = y_axis * radius
    M[:3, 2] = z_axis * length
    M[:3, 3] = p0
    return M


def _point_transform(pos: np.ndarray, scale: float) -> np.ndarray:
    M = np.eye(4, dtype=np.float64)
    M[0, 0] = scale
    M[1, 1] = scale
    M[2, 2] = scale
    M[:3, 3] = pos
    return M


def camera_lights(V: np.ndarray) -> np.ndarray:
    """Three-point soft directional lights relative to camera view matrix V."""
    cam_right = V[0, :3]
    cam_up = V[1, :3]
    cam_dir = -V[2, :3]
    key_dir = 0.45 * cam_right + 0.65 * cam_up + 0.65 * cam_dir
    fill_dir = -0.75 * cam_right + 0.15 * cam_up + 0.40 * cam_dir
    rim_dir = -0.20 * cam_right + 0.45 * cam_up - 0.85 * cam_dir
    return np.stack([key_dir, fill_dir, rim_dir], axis=0)


@dataclass
class RenderOptions:
    """Rendering layer options (Stage 2 & Stage 3)."""

    show_bones: bool = True
    show_torso: bool = DEFAULT_SHOW_TORSO
    bone_opacity: float = DEFAULT_BONE_OPACITY
    show_skeleton: bool = DEFAULT_SHOW_SKELETON
    show_markers: bool = DEFAULT_SHOW_MARKERS
    show_residuals: bool = DEFAULT_SHOW_RESIDUALS
    show_axes: bool = True  # controls corner HUD orientation triad
    show_world_origin_axes: bool = DEFAULT_SHOW_WORLD_ORIGIN_AXES
    show_floor_grid: bool = True
    projection: str = "ortho"  # 'ortho' or 'perspective'
    residual_threshold_mm: float = RESIDUAL_THRESHOLD_MM
    hud_gizmo_size_px: int = HUD_GIZMO_SIZE_PX


class _GpuMesh:
    def __init__(self, vertices: np.ndarray, normals: np.ndarray, faces: np.ndarray):
        self.index_count = int(faces.size)
        self.vao = GL.glGenVertexArrays(1)
        self.vbo_pos = GL.glGenBuffers(1)
        self.vbo_nrm = GL.glGenBuffers(1)
        self.ebo = GL.glGenBuffers(1)

        verts = np.ascontiguousarray(vertices, dtype=np.float32)
        nrms = np.ascontiguousarray(normals, dtype=np.float32)
        idx = np.ascontiguousarray(faces.ravel(), dtype=np.uint32)

        GL.glBindVertexArray(self.vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo_pos)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, verts.nbytes, verts, GL.GL_STATIC_DRAW)
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, 0, ctypes.c_void_p(0))

        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo_nrm)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, nrms.nbytes, nrms, GL.GL_STATIC_DRAW)
        GL.glEnableVertexAttribArray(1)
        GL.glVertexAttribPointer(1, 3, GL.GL_FLOAT, GL.GL_FALSE, 0, ctypes.c_void_p(0))

        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self.ebo)
        GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, idx.nbytes, idx, GL.GL_STATIC_DRAW)
        GL.glBindVertexArray(0)

    def draw(self) -> None:
        GL.glBindVertexArray(self.vao)
        GL.glDrawElements(GL.GL_TRIANGLES, self.index_count, GL.GL_UNSIGNED_INT, ctypes.c_void_p(0))
        GL.glBindVertexArray(0)

    def delete(self) -> None:
        GL.glDeleteVertexArrays(1, [self.vao])
        GL.glDeleteBuffers(3, [self.vbo_pos, self.vbo_nrm, self.ebo])


class GpuTrajectory:
    """Static GPU polyline buffer uploaded once for a trial's pelvis world trajectory."""

    def __init__(self, points: np.ndarray):
        pts = np.ascontiguousarray(points, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"Expected [T, 3] trajectory, got {pts.shape}")
        self.count = int(len(pts))
        self.vao = GL.glGenVertexArrays(1)
        self.vbo = GL.glGenBuffers(1)
        GL.glBindVertexArray(self.vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, pts.nbytes, pts, GL.GL_STATIC_DRAW)
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, 0, ctypes.c_void_p(0))
        GL.glBindVertexArray(0)

    def draw_range(self, start: int, count: int) -> None:
        if count < 2:
            return
        GL.glBindVertexArray(self.vao)
        GL.glDrawArrays(GL.GL_LINE_STRIP, int(start), int(count))
        GL.glBindVertexArray(0)

    def delete(self) -> None:
        GL.glDeleteVertexArrays(1, [self.vao])
        GL.glDeleteBuffers(1, [self.vbo])


class StaticBoneRenderer:
    """Reusable OpenGL 3.3 Core renderer. Bone VBOs/VAOs are uploaded ONCE at initialization."""

    def __init__(
        self,
        geometries: LoadedModelGeometries,
        width: int = 720,
        height: int = 900,
        samples: int = 4,
        visible: bool = False,
        title: str = "OpenSim Anatomical Viewer",
    ):
        self.geometries = geometries
        self.width = int(width)
        self.height = int(height)
        self.samples = int(samples)
        self.visible_window = bool(visible)
        self._closed = False

        if not glfw.init():
            raise RuntimeError("Failed to initialize GLFW")
        glfw.window_hint(glfw.VISIBLE, glfw.TRUE if self.visible_window else glfw.FALSE)
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        if self.visible_window:
            glfw.window_hint(glfw.SAMPLES, self.samples)
        self._window = glfw.create_window(self.width, self.height, title, None, None)
        if not self._window:
            glfw.terminate()
            raise RuntimeError("Failed to create OpenGL 3.3 Core GLFW window")
        glfw.make_context_current(self._window)

        self._ms_fbo = None
        self._res_fbo = None
        if not self.visible_window:
            self._create_fbo()

        self._bone_prog = _compile_program(_BONE_VERT_SHADER, _BONE_FRAG_SHADER)
        self._flat_prog = _compile_program(_FLAT_VERT_SHADER, _FLAT_FRAG_SHADER)
        self._trail_prog = _compile_program(_TRAIL_VERT_SHADER, _TRAIL_FRAG_SHADER)

        self._u_bone = {
            name: GL.glGetUniformLocation(self._bone_prog, name)
            for name in (
                "uModel", "uView", "uProj", "uNormalMat", "uColor", "uAlpha",
                "uCamPos", "uKeyDir", "uFillDir", "uRimDir",
            )
        }
        self._u_flat = {
            name: GL.glGetUniformLocation(self._flat_prog, name)
            for name in ("uView", "uProj", "uAlpha")
        }
        self._u_trail = {
            name: GL.glGetUniformLocation(self._trail_prog, name)
            for name in ("uView", "uProj", "uColor", "uAlpha")
        }

        # Upload every anatomical bone mesh ONCE
        self._bone_gpus: list[tuple[BoneMeshAsset, _GpuMesh]] = [
            (asset, _GpuMesh(asset.vertices_body, asset.normals_body, asset.faces))
            for asset in geometries.assets
        ]

        # Reusable primitive meshes
        self._sphere_gpu = _GpuMesh(*_create_uv_sphere(1.0, lat=16, lon=24))
        self._cyl_gpu = _GpuMesh(*_create_cylinder_z(1.0, segments=14))
        self._cone_gpu = _GpuMesh(*_create_cone_z(1.0, 1.0, segments=14))
        self._hollow_marker_gpu = _GpuMesh(*_create_hollow_marker_rings(1.0, ring_radius=0.14, major=28, minor=10))

        # Reusable dynamic line VAO/VBO
        self._line_vao = GL.glGenVertexArrays(1)
        self._line_vbo = GL.glGenBuffers(1)
        GL.glBindVertexArray(self._line_vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._line_vbo)
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, 24, ctypes.c_void_p(0))
        GL.glEnableVertexAttribArray(1)
        GL.glVertexAttribPointer(1, 3, GL.GL_FLOAT, GL.GL_FALSE, 24, ctypes.c_void_p(12))
        GL.glBindVertexArray(0)

    def _create_fbo(self) -> None:
        self._ms_fbo = GL.glGenFramebuffers(1)
        self._ms_color = GL.glGenRenderbuffers(1)
        self._ms_depth = GL.glGenRenderbuffers(1)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._ms_fbo)
        GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, self._ms_color)
        GL.glRenderbufferStorageMultisample(GL.GL_RENDERBUFFER, self.samples, GL.GL_RGBA8, self.width, self.height)
        GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_RENDERBUFFER, self._ms_color)
        GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, self._ms_depth)
        GL.glRenderbufferStorageMultisample(GL.GL_RENDERBUFFER, self.samples, GL.GL_DEPTH_COMPONENT24, self.width, self.height)
        GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_RENDERBUFFER, self._ms_depth)
        if GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) != GL.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError("Multisampled FBO incomplete")

        self._res_fbo = GL.glGenFramebuffers(1)
        self._res_color = GL.glGenRenderbuffers(1)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._res_fbo)
        GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, self._res_color)
        GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, GL.GL_RGBA8, self.width, self.height)
        GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_RENDERBUFFER, self._res_color)
        if GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) != GL.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError("Resolve FBO incomplete")
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)

    def __enter__(self) -> "StaticBoneRenderer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        glfw.make_context_current(self._window)
        for _, gpu in self._bone_gpus:
            gpu.delete()
        self._sphere_gpu.delete()
        self._cyl_gpu.delete()
        self._cone_gpu.delete()
        self._hollow_marker_gpu.delete()
        GL.glDeleteVertexArrays(1, [self._line_vao])
        GL.glDeleteBuffers(1, [self._line_vbo])
        GL.glDeleteProgram(self._bone_prog)
        GL.glDeleteProgram(self._flat_prog)
        GL.glDeleteProgram(self._trail_prog)
        if self._ms_fbo is not None:
            GL.glDeleteRenderbuffers(3, [self._ms_color, self._ms_depth, self._res_color])
            GL.glDeleteFramebuffers(2, [self._ms_fbo, self._res_fbo])
        glfw.destroy_window(self._window)
        glfw.terminate()

    def create_trajectory_buffer(self, points: np.ndarray) -> GpuTrajectory:
        glfw.make_context_current(self._window)
        return GpuTrajectory(points)

    def bind_render_target(self) -> None:
        glfw.make_context_current(self._window)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0 if self.visible_window else self._ms_fbo)

    def clear_target(self) -> None:
        GL.glDisable(GL.GL_SCISSOR_TEST)
        GL.glViewport(0, 0, self.width, self.height)
        GL.glClearColor(BACKGROUND_RGB[0], BACKGROUND_RGB[1], BACKGROUND_RGB[2], 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)

    def read_framebuffer_image(self) -> Image.Image:
        """Resolve MSAA FBO (if offscreen) and return RGB PIL Image in top-down orientation."""
        if not self.visible_window:
            GL.glDisable(GL.GL_SCISSOR_TEST)
            GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, self._ms_fbo)
            GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, self._res_fbo)
            GL.glBlitFramebuffer(
                0, 0, self.width, self.height,
                0, 0, self.width, self.height,
                GL.GL_COLOR_BUFFER_BIT, GL.GL_NEAREST,
            )
            GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, self._res_fbo)
        GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
        pixels = GL.glReadPixels(0, 0, self.width, self.height, GL.GL_RGB, GL.GL_UNSIGNED_BYTE)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
        arr = np.frombuffer(pixels, dtype=np.uint8).reshape(self.height, self.width, 3)
        return Image.fromarray(np.flipud(arr).copy(), mode="RGB")

    def visible_bounds(self, frame: MotionFrame, options: RenderOptions) -> tuple[np.ndarray, np.ndarray]:
        """World-space AABB enclosing all active visible bones and (if enabled) valid markers."""
        pts_list: list[np.ndarray] = []
        for asset in self.geometries.assets:
            if asset.is_torso and not options.show_torso:
                continue
            T = frame.body_transforms.get(asset.base_body)
            if T is None:
                continue
            lo, hi = asset.body_bounds_min_m, asset.body_bounds_max_m
            corners = np.array(
                [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
                dtype=np.float64,
            )
            pts_list.append((T[:3, :3] @ corners.T).T + T[:3, 3])
        if options.show_markers:
            if frame.measured_markers is not None:
                fin = np.isfinite(frame.measured_markers).all(axis=1)
                if frame.marker_valid_mask is not None:
                    fin = fin & frame.marker_valid_mask
                if np.any(fin):
                    pts_list.append(frame.measured_markers[fin])
            if frame.virtual_markers is not None:
                fin = np.isfinite(frame.virtual_markers).all(axis=1)
                if np.any(fin):
                    pts_list.append(frame.virtual_markers[fin])
        all_pts = np.vstack(pts_list)
        return all_pts.min(axis=0), all_pts.max(axis=0)

    def _compute_camera(
        self,
        frame: MotionFrame,
        view_name: str,
        options: RenderOptions,
        focus_bounds: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute anatomical camera vectors aligned to pelvis forward (+X projected onto XZ)."""
        lo, hi = focus_bounds if focus_bounds is not None else self.visible_bounds(frame, options)
        center = 0.5 * (lo + hi)
        extent = np.maximum(hi - lo, 0.05)

        fwd = frame.pelvis_rotation[:, 0].copy()
        fwd[1] = 0.0
        if np.linalg.norm(fwd) < 1e-6:
            fwd = np.array([1.0, 0.0, 0.0])
        else:
            fwd /= np.linalg.norm(fwd)
        world_up = np.array([0.0, 1.0, 0.0])
        right = np.cross(fwd, world_up)
        right /= np.linalg.norm(right)

        if view_name == "front":
            direction, elev_deg = fwd, 4.0
        elif view_name == "back":
            direction, elev_deg = -fwd, 4.0
        elif view_name in ("side", "right"):
            direction, elev_deg = right, 4.0
        elif view_name == "left":
            direction, elev_deg = -right, 4.0
        elif view_name == "three_quarter":
            az = math.radians(38.0)
            direction = math.cos(az) * fwd + math.sin(az) * right
            elev_deg = 14.0
        else:
            raise ValueError(f"Unknown view preset: {view_name!r}")

        elev = math.radians(elev_deg)
        cam_dir = math.cos(elev) * direction + math.sin(elev) * world_up
        cam_dir /= np.linalg.norm(cam_dir)

        radius = 0.5 * float(np.linalg.norm(extent))
        view_rot = look_at(center + cam_dir * 3.0, center, world_up)[:3, :3]
        corners = np.array(
            [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
            dtype=np.float64,
        )
        cam_pts = (view_rot @ (corners - center).T).T
        span_x = float(np.ptp(cam_pts[:, 0]))
        span_y = float(np.ptp(cam_pts[:, 1]))
        aspect = self.width / self.height
        half_h = max(span_y * 0.58, (span_x * 0.58) / aspect, 0.12)
        half_w = half_h * aspect

        if options.projection == "ortho":
            dist = max(radius * 4.0, 2.5)
            eye = center + cam_dir * dist
            V = look_at(eye, center, world_up)
            P = ortho_matrix(half_w, half_h, 0.05, dist * 3.0)
        elif options.projection == "perspective":
            fovy = 30.0
            dist = half_h / math.tan(math.radians(fovy) * 0.5) + radius * 0.65
            eye = center + cam_dir * dist
            V = look_at(eye, center, world_up)
            P = perspective_matrix(fovy, aspect, 0.05, dist * 4.0)
        else:
            raise ValueError(f"Unknown projection: {options.projection!r}")

        return V, P, eye, camera_lights(V)

    def _draw_bone_mesh(self, gpu: _GpuMesh, model_mat: np.ndarray, color: tuple[float, float, float], alpha: float) -> None:
        m32 = np.ascontiguousarray(model_mat, dtype=np.float32)
        n32 = np.ascontiguousarray(np.linalg.inv(model_mat[:3, :3]).T, dtype=np.float32)
        GL.glUniformMatrix4fv(self._u_bone["uModel"], 1, GL.GL_TRUE, m32)
        GL.glUniformMatrix3fv(self._u_bone["uNormalMat"], 1, GL.GL_TRUE, n32)
        GL.glUniform3f(self._u_bone["uColor"], float(color[0]), float(color[1]), float(color[2]))
        GL.glUniform1f(self._u_bone["uAlpha"], float(alpha))
        gpu.draw()

    def _draw_lines(self, segments: np.ndarray, colors: np.ndarray, line_width: float, alpha: float = 1.0) -> None:
        if len(segments) == 0:
            return
        data = np.ascontiguousarray(np.concatenate([segments, colors], axis=1), dtype=np.float32)
        GL.glLineWidth(float(line_width))
        GL.glUniform1f(self._u_flat["uAlpha"], float(alpha))
        GL.glBindVertexArray(self._line_vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._line_vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_DYNAMIC_DRAW)
        GL.glDrawArrays(GL.GL_LINES, 0, len(data))
        GL.glBindVertexArray(0)

    def _draw_floor_grid(
        self,
        center_xz: np.ndarray,
        grid_half_extent: float,
        grid_step: float,
        V: np.ndarray,
        P: np.ndarray,
    ) -> None:
        """Draw subtle OpenSim Ground reference grid at y = 0.0 (never moves human height)."""
        GL.glUseProgram(self._flat_prog)
        GL.glUniformMatrix4fv(self._u_flat["uView"], 1, GL.GL_TRUE, np.ascontiguousarray(V, dtype=np.float32))
        GL.glUniformMatrix4fv(self._u_flat["uProj"], 1, GL.GL_TRUE, np.ascontiguousarray(P, dtype=np.float32))
        pts, cols = [], []
        grid_c = (0.85, 0.88, 0.91)
        major_c = (0.76, 0.81, 0.86)
        cx = round(float(center_xz[0]) / grid_step) * grid_step
        cz = round(float(center_xz[1]) / grid_step) * grid_step
        n = int(round(grid_half_extent / grid_step))
        extent = n * grid_step
        for i in range(-n, n + 1):
            off = i * grid_step
            is_major = (i % 2 == 0)
            c = major_c if is_major else grid_c
            pts.extend([[cx + off, 0.0, cz - extent], [cx + off, 0.0, cz + extent]])
            cols.extend([c, c])
            pts.extend([[cx - extent, 0.0, cz + off], [cx + extent, 0.0, cz + off]])
            cols.extend([c, c])
        self._draw_lines(np.asarray(pts), np.asarray(cols), line_width=1.0, alpha=0.9)

    def _draw_world_origin_axes(self, V: np.ndarray, P: np.ndarray, axis_len: float = 0.35) -> None:
        """Optional true OpenSim Ground origin axes at (0, 0, 0) for debugging."""
        GL.glUseProgram(self._flat_prog)
        GL.glUniformMatrix4fv(self._u_flat["uView"], 1, GL.GL_TRUE, np.ascontiguousarray(V, dtype=np.float32))
        GL.glUniformMatrix4fv(self._u_flat["uProj"], 1, GL.GL_TRUE, np.ascontiguousarray(P, dtype=np.float32))
        origin = np.zeros(3, dtype=np.float64)
        pts, cols = [], []
        for k in range(3):
            end = origin.copy()
            end[k] = axis_len
            pts.extend([origin, end])
            cols.extend([AXIS_COLORS_RGB[k], AXIS_COLORS_RGB[k]])
        self._draw_lines(np.asarray(pts), np.asarray(cols), line_width=2.6, alpha=1.0)

    def _draw_hud_triad(self, V: np.ndarray, viewport_rect: tuple[int, int, int, int], size_px: int) -> None:
        """Draw fixed bottom-left screen-space HUD orientation triad (pure camera rotation)."""
        vx, vy, vw, vh = viewport_rect
        g = min(int(size_px), vw // 3, vh // 3)
        if g < 24:
            return
        gx = vx + 10
        gy = vy + 10
        GL.glViewport(gx, gy, g, g)
        GL.glScissor(gx, gy, g, g)
        GL.glEnable(GL.GL_SCISSOR_TEST)
        GL.glClear(GL.GL_DEPTH_BUFFER_BIT)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthFunc(GL.GL_LESS)
        GL.glDisable(GL.GL_BLEND)

        # Pure camera rotation view matrix (no world translation)
        V_hud = np.eye(4, dtype=np.float64)
        V_hud[:3, :3] = V[:3, :3]
        V_hud[2, 3] = -3.0
        P_hud = ortho_matrix(1.38, 1.38, 0.5, 6.0)
        lights = camera_lights(V_hud)

        GL.glUseProgram(self._bone_prog)
        GL.glUniformMatrix4fv(self._u_bone["uView"], 1, GL.GL_TRUE, np.ascontiguousarray(V_hud, dtype=np.float32))
        GL.glUniformMatrix4fv(self._u_bone["uProj"], 1, GL.GL_TRUE, np.ascontiguousarray(P_hud, dtype=np.float32))
        GL.glUniform3f(self._u_bone["uCamPos"], 0.0, 0.0, 3.0)
        GL.glUniform3f(self._u_bone["uKeyDir"], *map(float, lights[0]))
        GL.glUniform3f(self._u_bone["uFillDir"], *map(float, lights[1]))
        GL.glUniform3f(self._u_bone["uRimDir"], *map(float, lights[2]))

        origin = np.zeros(3, dtype=np.float64)
        self._draw_bone_mesh(self._sphere_gpu, _point_transform(origin, 0.085), (0.35, 0.40, 0.46), 1.0)
        for k in range(3):
            axis = np.zeros(3, dtype=np.float64)
            axis[k] = 1.0
            shaft_end = axis * 0.72
            M_shaft = _segment_transform(origin, shaft_end, 0.048)
            if M_shaft is not None:
                self._draw_bone_mesh(self._cyl_gpu, M_shaft, AXIS_COLORS_RGB[k], 1.0)
            M_cone = _segment_transform(shaft_end, axis * 1.0, 0.115)
            if M_cone is not None:
                self._draw_bone_mesh(self._cone_gpu, M_cone, AXIS_COLORS_RGB[k], 1.0)

        GL.glDisable(GL.GL_SCISSOR_TEST)

    @staticmethod
    def hud_axis_label_positions(
        V: np.ndarray,
        viewport_rect: tuple[int, int, int, int],
        size_px: int,
        canvas_height: int,
    ) -> list[tuple[str, float, float, tuple[int, int, int]]]:
        """Return (label, x_px, y_px_topdown, rgb255) for HUD X/Y/Z axis tips."""
        vx, vy, vw, vh = viewport_rect
        g = min(int(size_px), vw // 3, vh // 3)
        gx = vx + 10
        gy = vy + 10
        R = V[:3, :3]
        labels = []
        for k, key in enumerate(("X", "Y", "Z")):
            axis = np.zeros(3, dtype=np.float64)
            axis[k] = 1.18
            cam = R @ axis
            ndc_x = cam[0] / 1.38
            ndc_y = cam[1] / 1.38
            px = gx + (ndc_x * 0.5 + 0.5) * g
            py_gl = gy + (ndc_y * 0.5 + 0.5) * g
            py_top = canvas_height - py_gl
            rgb255 = tuple(int(round(c * 255)) for c in AXIS_COLORS_RGB[k])
            labels.append((key, float(px), float(py_top), rgb255))
        return labels

    def _draw_skeleton_layer(self, frame: MotionFrame, show_torso: bool) -> None:
        jc = frame.joint_centers
        line_r = 0.0045
        joint_r = 0.0085
        chains = [
            ("hip_r", "knee_r", "ankle_r", "subtalar_r", "mtp_r"),
            ("hip_l", "knee_l", "ankle_l", "subtalar_l", "mtp_l"),
        ]
        drawn_joints: set[str] = set()
        for chain in chains:
            for a, b in zip(chain[:-1], chain[1:]):
                if a in jc and b in jc:
                    M = _segment_transform(jc[a], jc[b], line_r)
                    if M is not None:
                        self._draw_bone_mesh(self._cyl_gpu, M, SKELETON_LINE_RGB, 1.0)
            for name in chain:
                if name in jc and name not in drawn_joints:
                    self._draw_bone_mesh(self._sphere_gpu, _point_transform(jc[name], joint_r), SKELETON_JOINT_RGB, 1.0)
                    drawn_joints.add(name)

        pelvis_origin = frame.pelvis_position
        if "hip_r" in jc and "hip_l" in jc:
            M = _segment_transform(jc["hip_r"], jc["hip_l"], line_r * 0.9)
            if M is not None:
                self._draw_bone_mesh(self._cyl_gpu, M, SKELETON_LINE_RGB, 1.0)
        for hip in ("hip_r", "hip_l"):
            if hip in jc:
                M = _segment_transform(pelvis_origin, jc[hip], line_r * 0.75)
                if M is not None:
                    self._draw_bone_mesh(self._cyl_gpu, M, SKELETON_LINE_RGB, 1.0)
        self._draw_bone_mesh(self._sphere_gpu, _point_transform(pelvis_origin, joint_r * 0.9), SKELETON_JOINT_RGB, 1.0)

        if show_torso and "torso" in frame.body_transforms:
            torso_origin = frame.body_transforms["torso"][:3, 3]
            M = _segment_transform(pelvis_origin, torso_origin, line_r * 0.85)
            if M is not None:
                self._draw_bone_mesh(self._cyl_gpu, M, SKELETON_LINE_RGB, 1.0)
            self._draw_bone_mesh(self._sphere_gpu, _point_transform(torso_origin, joint_r * 0.9), SKELETON_JOINT_RGB, 1.0)

    def _draw_markers_and_residuals(
        self,
        frame: MotionFrame,
        V: np.ndarray,
        P: np.ndarray,
        options: RenderOptions,
    ) -> None:
        if options.show_markers:
            if frame.measured_markers is not None:
                for i, side in enumerate(frame.marker_sides):
                    if frame.marker_valid_mask is not None and not bool(frame.marker_valid_mask[i]):
                        continue
                    p = frame.measured_markers[i]
                    if not np.isfinite(p).all():
                        continue
                    err = (
                        float(frame.marker_residuals[i])
                        if frame.marker_residuals is not None and np.isfinite(frame.marker_residuals[i])
                        else 0.0
                    )
                    color = RESIDUAL_HIGHLIGHT_RGB if err > options.residual_threshold_mm else MARKER_COLORS_RGB[side]
                    self._draw_bone_mesh(self._sphere_gpu, _point_transform(p, MEASURED_MARKER_RADIUS_M), color, 1.0)

            if frame.virtual_markers is not None:
                for i, side in enumerate(frame.marker_sides):
                    q = frame.virtual_markers[i]
                    if not np.isfinite(q).all():
                        continue
                    self._draw_bone_mesh(
                        self._hollow_marker_gpu,
                        _point_transform(q, VIRTUAL_MARKER_RADIUS_M),
                        MARKER_COLORS_RGB[side],
                        1.0,
                    )

        if options.show_residuals and frame.measured_markers is not None and frame.virtual_markers is not None:
            pts, cols = [], []
            for i in range(len(frame.marker_names)):
                if frame.marker_valid_mask is not None and not bool(frame.marker_valid_mask[i]):
                    continue
                p = frame.measured_markers[i]
                q = frame.virtual_markers[i]
                if not (np.isfinite(p).all() and np.isfinite(q).all()):
                    continue
                err = (
                    float(frame.marker_residuals[i])
                    if frame.marker_residuals is not None and np.isfinite(frame.marker_residuals[i])
                    else 0.0
                )
                c = RESIDUAL_HIGHLIGHT_RGB if err > options.residual_threshold_mm else RESIDUAL_LINE_RGB
                pts.extend([p, q])
                cols.extend([c, c])
            if pts:
                GL.glUseProgram(self._flat_prog)
                GL.glUniformMatrix4fv(self._u_flat["uView"], 1, GL.GL_TRUE, np.ascontiguousarray(V, dtype=np.float32))
                GL.glUniformMatrix4fv(self._u_flat["uProj"], 1, GL.GL_TRUE, np.ascontiguousarray(P, dtype=np.float32))
                self._draw_lines(np.asarray(pts), np.asarray(cols), line_width=1.8, alpha=0.95)

    def render_into_viewport(
        self,
        frame: MotionFrame,
        viewport_rect: tuple[int, int, int, int],
        V: np.ndarray,
        P: np.ndarray,
        eye: np.ndarray,
        options: RenderOptions,
        *,
        grid_center_xz: np.ndarray | None = None,
        grid_half_extent: float = 1.0,
        grid_step: float = 0.25,
        pelvis_trail_gpu: GpuTrajectory | None = None,
        trail_active_count: int = 0,
    ) -> None:
        """Render a single MotionFrame into viewport_rect=(x, y_gl, w, h) without reloading meshes."""
        vx, vy, vw, vh = viewport_rect
        GL.glViewport(vx, vy, vw, vh)
        GL.glScissor(vx, vy, vw, vh)
        GL.glEnable(GL.GL_SCISSOR_TEST)
        GL.glClearColor(BACKGROUND_RGB[0], BACKGROUND_RGB[1], BACKGROUND_RGB[2], 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthFunc(GL.GL_LESS)
        GL.glDisable(GL.GL_CULL_FACE)
        GL.glDisable(GL.GL_BLEND)

        if options.show_floor_grid:
            cxz = grid_center_xz if grid_center_xz is not None else frame.pelvis_position[[0, 2]]
            self._draw_floor_grid(cxz, grid_half_extent, grid_step, V, P)

        if options.show_world_origin_axes:
            self._draw_world_origin_axes(V, P, axis_len=0.35)

        if pelvis_trail_gpu is not None:
            GL.glUseProgram(self._trail_prog)
            GL.glUniformMatrix4fv(self._u_trail["uView"], 1, GL.GL_TRUE, np.ascontiguousarray(V, dtype=np.float32))
            GL.glUniformMatrix4fv(self._u_trail["uProj"], 1, GL.GL_TRUE, np.ascontiguousarray(P, dtype=np.float32))
            GL.glLineWidth(1.6)
            GL.glUniform3f(self._u_trail["uColor"], *PELVIS_TRAIL_FULL_RGB)
            GL.glUniform1f(self._u_trail["uAlpha"], 1.0)
            pelvis_trail_gpu.draw_range(0, pelvis_trail_gpu.count)
            if trail_active_count >= 2:
                GL.glLineWidth(2.6)
                GL.glUniform3f(self._u_trail["uColor"], *PELVIS_TRAIL_ACTIVE_RGB)
                pelvis_trail_gpu.draw_range(0, min(trail_active_count, pelvis_trail_gpu.count))

        lights = camera_lights(V)
        GL.glUseProgram(self._bone_prog)
        GL.glUniformMatrix4fv(self._u_bone["uView"], 1, GL.GL_TRUE, np.ascontiguousarray(V, dtype=np.float32))
        GL.glUniformMatrix4fv(self._u_bone["uProj"], 1, GL.GL_TRUE, np.ascontiguousarray(P, dtype=np.float32))
        GL.glUniform3f(self._u_bone["uCamPos"], float(eye[0]), float(eye[1]), float(eye[2]))
        GL.glUniform3f(self._u_bone["uKeyDir"], *map(float, lights[0]))
        GL.glUniform3f(self._u_bone["uFillDir"], *map(float, lights[1]))
        GL.glUniform3f(self._u_bone["uRimDir"], *map(float, lights[2]))

        if options.show_skeleton:
            self._draw_skeleton_layer(frame, options.show_torso)

        if options.show_markers or options.show_residuals:
            self._draw_markers_and_residuals(frame, V, P, options)
            GL.glUseProgram(self._bone_prog)

        # Current pelvis dot on world trajectory when trail is enabled
        if pelvis_trail_gpu is not None:
            self._draw_bone_mesh(self._sphere_gpu, _point_transform(frame.pelvis_position, 0.028), PELVIS_TRAIL_ACTIVE_RGB, 1.0)

        if options.show_bones and options.bone_opacity > 0.0:
            active_bones = [
                (asset, gpu, frame.body_transforms[asset.base_body])
                for asset, gpu in self._bone_gpus
                if (not asset.is_torso or options.show_torso) and asset.base_body in frame.body_transforms
            ]
            if options.bone_opacity >= 0.999:
                for _, gpu, T in active_bones:
                    self._draw_bone_mesh(gpu, T, BONE_RGB, 1.0)
            else:
                GL.glColorMask(GL.GL_FALSE, GL.GL_FALSE, GL.GL_FALSE, GL.GL_FALSE)
                GL.glDepthMask(GL.GL_TRUE)
                for _, gpu, T in active_bones:
                    self._draw_bone_mesh(gpu, T, BONE_RGB, 1.0)
                GL.glColorMask(GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE)
                GL.glDepthFunc(GL.GL_LEQUAL)
                GL.glEnable(GL.GL_BLEND)
                GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
                for _, gpu, T in active_bones:
                    self._draw_bone_mesh(gpu, T, BONE_RGB, options.bone_opacity)
                GL.glDisable(GL.GL_BLEND)
                GL.glDepthFunc(GL.GL_LESS)

        GL.glDisable(GL.GL_SCISSOR_TEST)

        if options.show_axes:
            self._draw_hud_triad(V, viewport_rect, options.hud_gizmo_size_px)

    def render(
        self,
        frame: MotionFrame,
        view_name: str = "three_quarter",
        options: RenderOptions | None = None,
        focus_bounds: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> Image.Image:
        """Render a single static frame to a PIL RGB Image (Stage 2 compatible)."""
        opts = options or RenderOptions()
        self.bind_render_target()
        lo, hi = focus_bounds if focus_bounds is not None else self.visible_bounds(frame, opts)
        center_xz = np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[2] + hi[2])])
        V, P, eye, _ = self._compute_camera(frame, view_name, opts, focus_bounds=(lo, hi))
        self.render_into_viewport(
            frame,
            (0, 0, self.width, self.height),
            V,
            P,
            eye,
            opts,
            grid_center_xz=center_xz,
        )
        return self.read_framebuffer_image()
