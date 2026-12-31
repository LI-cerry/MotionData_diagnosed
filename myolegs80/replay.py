"""Render a silent, frame-for-frame MP4 from a MyoLegs80 GMR-Fit clip."""

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import numpy as np
from scipy.ndimage import gaussian_filter1d

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "osmesa")

import mujoco

WIDTH, HEIGHT = 960, 720


def resolve_scene(clip: Path, scene_sha256: str | None = None) -> Path:
    """Choose the clip-specific scene, with shared XML fallback for original clips."""
    scene = clip.with_suffix(".xml")
    if scene_sha256 is not None:
        if not scene.is_file():
            raise FileNotFoundError(f"Missing terrain scene for {clip}: {scene}")
        if hashlib.sha256(scene.read_bytes()).hexdigest() != scene_sha256:
            raise ValueError(f"Scene SHA-256 mismatch for {clip}: {scene}")
        return scene
    if scene.is_file():
        return scene
    for directory in clip.resolve().parents:
        xml = directory / "myolegs80.xml"
        if xml.is_file():
            return xml
    raise FileNotFoundError(f"No matching XML for {clip}")


def _scene(xml: Path) -> mujoco.MjModel:
    # Change only the in-memory presentation. A metre grid makes sliding visible.
    spec = mujoco.MjSpec.from_file(str(xml))
    backdrop = [0.18, 0.24, 0.30]
    spec.add_texture(
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
        rgb1=backdrop,
        rgb2=backdrop,
        width=64,
        height=384,
    )
    spec.add_texture(
        name="replay_grid",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.23, 0.29, 0.35],
        rgb2=[0.24, 0.30, 0.36],
        mark=mujoco.mjtMark.mjMARK_EDGE,
        markrgb=[0.30, 0.36, 0.42],
        width=256,
        height=256,
    )
    floor = spec.material(spec.geom("floor").material)
    floor.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "replay_grid"
    floor.reflectance, floor.specular = 0, 0.06
    model = spec.compile()
    vis = model.vis
    vis.global_.offwidth, vis.global_.offheight = WIDTH, HEIGHT
    vis.quality.shadowsize = 2048
    vis.rgba.fog[:3] = backdrop
    vis.map.fogstart, vis.map.fogend = 0.73, 1.4
    vis.headlight.ambient[:] = 0.55
    vis.headlight.specular[:] = 0.18
    model.light_specular[:] = 0.12
    return model


def render(clip: Path, output: Path) -> None:
    """Replay the original positions and velocities at the recorded frequency [Hz]."""
    if output.suffix.lower() != ".mp4":
        raise ValueError("Expected an .mp4 output path")
    with np.load(clip, allow_pickle=False) as archive:
        digest = None
        if "scene_sha256" in archive:
            recorded = archive["scene_sha256"]
            if recorded.ndim != 0 or recorded.dtype.kind != "U":
                raise ValueError("Expected scene_sha256 to be a string scalar")
            digest = recorded.item()
        xml = resolve_scene(clip, digest)
        model = _scene(xml)
        joints = [model.joint(i).name for i in range(model.njnt)]
        if archive["model_name"].item() != "MyoLegs80" or archive["joint_names"].tolist() != joints:
            raise ValueError(f"Trajectory and {xml} disagree on model or joint order")
        qpos, qvel = archive["qpos"], archive["qvel"]
        fps = float(archive["frequency"].item())
    if qpos.ndim != 2 or not len(qpos) or qpos.shape[1] != model.nq or qvel.shape != (len(qpos), model.nv):
        raise ValueError("Invalid MyoLegs80 trajectory dimensions")
    if not (np.isfinite(fps) and fps > 0 and np.isfinite(qpos).all() and np.isfinite(qvel).all()):
        raise ValueError("Expected finite states and a positive finite frequency")

    # Smooth the camera target only. Use one oblique view throughout a turn.
    targets = gaussian_filter1d(qpos[:, :3], 0.18 * fps, axis=0, mode="nearest")
    dx, dy = targets[-1, :2] - targets[0, :2]
    camera = mujoco.MjvCamera()
    azimuth = np.degrees(np.arctan2(dy, dx))
    if xml == clip.with_suffix(".xml"):
        # View the risers from the low side and leave room below the feet.
        camera.azimuth = azimuth + (76 if targets[-1, 2] > targets[0, 2] else 104)
        camera.distance, camera.elevation = 3.15, -14
        targets[:, 2] -= 0.16
    else:
        camera.azimuth = azimuth + 122
        camera.distance, camera.elevation = 2.65, -12
        targets[:, 2] -= 0.055
    data = mujoco.MjData(model)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        movie = Path(directory) / "replay.mp4"
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{WIDTH}x{HEIGHT}",
            "-framerate",
            str(fps),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(movie),
        ]
        with (
            mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer,
            subprocess.Popen(command, stdin=subprocess.PIPE) as encoder,
        ):
            for index, target in enumerate(targets):
                data.time = index / fps
                data.qpos[:] = qpos[index]
                data.qvel[:] = qvel[index]
                mujoco.mj_forward(model, data)
                camera.lookat[:] = target
                renderer.update_scene(data, camera=camera)
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 1
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_HAZE] = 0
                encoder.stdin.write(renderer.render().tobytes())
        if encoder.returncode:
            raise subprocess.CalledProcessError(encoder.returncode, command)
        movie.replace(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path, help="Retargeted MyoLegs80 .npz")
    parser.add_argument("--output", type=Path, help="Defaults to a sibling .mp4")
    args = parser.parse_args()
    output = args.output or args.clip.with_suffix(".mp4")
    render(args.clip, output)
    print(output)


if __name__ == "__main__":
    main()
