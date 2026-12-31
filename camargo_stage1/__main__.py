"""Check one source trial in OpenSim Ground without solving IK."""

import argparse
import os
from pathlib import Path

from .anomalies import analyze
from .metrics import evaluate
from .source import discover, reconstruct, save_json

WORKSPACE = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=WORKSPACE / "data/Camargo_Dataset")
    parser.add_argument("--runs", type=Path, default=WORKSPACE / "runs/camargo_stage1")
    parser.add_argument("--subject", default="AB06")
    parser.add_argument("--session", help="Optional date subfolder if multiple recordings match")
    parser.add_argument("--mode", default="stair")
    parser.add_argument("--trial", default="stair_1_l_01_01.mat")
    parser.add_argument("--model", help="Model basename in the subject's osimxml directory")
    parser.add_argument(
        "--fk-python", type=Path, help="Optional interpreter with compatible OpenSim bindings"
    )
    parser.add_argument(
        "--fk-path", type=Path, action="append", default=[], help="Additional FK package directory"
    )
    parser.add_argument(
        "--fps", type=int, default=40, help="Video sample rate. Does not affect validation."
    )
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    model = args.model or f"{args.subject}.osim"
    for item in (args.subject, args.session or "default", args.mode, args.trial, model):
        if not item or item in (".", "..") or Path(item).name != item:
            parser.error("Use unqualified names for subject, session, mode, trial and model")
    if args.fps < 1 or not args.trial.endswith(".mat") or not model.endswith(".osim"):
        parser.error("Expected a positive FPS, a .mat trial and an .osim model")
    root = args.dataset.resolve(strict=True)
    files = discover(root, args.subject, args.mode, args.trial, model, args.session)
    folder = (args.runs / args.subject / args.mode / Path(args.trial).stem).resolve()
    if folder.is_relative_to(root) or folder.is_relative_to(WORKSPACE / "data"):
        parser.error("Output must be separate from the dataset")
    folder.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(args.runs.resolve() / ".matplotlib"))
    print(f"Reading {files['ik']} and evaluating native OpenSim FK", flush=True)
    data, audit, model_audit = reconstruct(root, files, folder, args.fk_python, args.fk_path)
    scores = evaluate(data, folder)
    findings = analyze(data, folder)
    print(scores["overall"], flush=True)
    from .figures import plot_all
    from .report import write_report

    plot_all(data, folder)
    if not args.no_video:
        from .video import render_all

        print("Rendering three synchronized projections", flush=True)
        render_all(data, folder / "videos", args.fps)
    save_json(
        folder / "run.json",
        {
            "subject": args.subject,
            "mode": args.mode,
            "trial": args.trial,
            "model": model,
            "session": files["ik"].parents[2].name,
            "dataset": str(root),
            "output": str(folder),
            "video_fps": None if args.no_video else args.fps,
        },
    )
    write_report(folder, data, audit, model_audit, scores, findings, None if args.no_video else args.fps)
    print(folder / "validation_report.md")


if __name__ == "__main__":
    main()
