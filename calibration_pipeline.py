#!/usr/bin/env python3
"""Organize and run the LiDAR-camera calibration pipeline step by step."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
PCD_SUFFIXES = {".pcd"}
DEFAULT_ENV_NAME = "lidar-cam-calib"
WORKSPACE_ROOT_NAME = "pipeline_runs"
STEP_DIRS = {
    "input": "00_input",
    "camera": "01_camera_calibration",
    "undistort": "02_images_undistorted",
    "pcd": "03_pcd_filtered",
    "review": "04_checkerboard_review",
    "lidar": "05_lidar_camera_calibration",
    "ros": "06_ros_colorizer_config",
    "logs": "logs",
}


@dataclass
class FrameRecord:
    frame_id: str
    image_path: str | None = None
    cloud_path: str | None = None
    meta_path: str | None = None
    meta: dict[str, str] = field(default_factory=dict)

    @property
    def is_complete(self) -> bool:
        return self.image_path is not None and self.cloud_path is not None

    @property
    def image_name(self) -> str | None:
        return Path(self.image_path).name if self.image_path else None

    @property
    def cloud_name(self) -> str | None:
        return Path(self.cloud_path).name if self.cloud_path else None

    @property
    def meta_name(self) -> str | None:
        return Path(self.meta_path).name if self.meta_path else None


def pipeline_root() -> Path:
    return Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a clear, resume-friendly LiDAR-camera calibration pipeline."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    create_env = subparsers.add_parser(
        "create-env",
        help="Create or update the conda environment used by the pipeline.",
    )
    create_env.add_argument(
        "--env-name",
        default=DEFAULT_ENV_NAME,
        help=f"Conda environment name. Default: {DEFAULT_ENV_NAME}",
    )
    create_env.add_argument(
        "--solver",
        choices=("mamba", "conda"),
        default="mamba",
        help="Package solver used to create the environment.",
    )

    for name, help_text in (
        ("prepare", "Scan the raw dataset, build a manifest, and stage inputs into a workspace."),
        ("camera", "Run camera intrinsic calibration on the staged raw images."),
        ("undistort", "Generate undistorted images from the camera calibration."),
        ("process-pcd", "Filter LiDAR point clouds by intensity before checkerboard review."),
        ("review", "Launch the interactive LiDAR checkerboard review window."),
        ("lidar", "Run the LiDAR-camera extrinsic calibration."),
        ("export-colorizer", "Export ROS colorizer YAML configs from the calibration results."),
        ("all", "Run the full pipeline end to end, including the interactive review step."),
        ("status", "Show the current pipeline workspace status."),
    ):
        step_parser = subparsers.add_parser(name, help=help_text)
        add_common_arguments(step_parser)

    return parser


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("my_new_collected_data"),
        help="Raw dataset directory containing image_*, cloud_*, and optional meta_* files.",
    )
    parser.add_argument(
        "--workspace-dir",
        type=Path,
        default=None,
        help=(
            "Pipeline workspace directory. Defaults to "
            f"./{WORKSPACE_ROOT_NAME}/<dataset-dir-name>."
        ),
    )
    parser.add_argument(
        "--link-mode",
        choices=("symlink", "copy"),
        default="symlink",
        help="How raw inputs are staged into the workspace during prepare.",
    )
    parser.add_argument(
        "--conda-env",
        default=DEFAULT_ENV_NAME,
        help=(
            "Conda environment used to run OpenCV/matplotlib/sklearn/scipy steps. "
            "Set to an empty string to use the current Python interpreter."
        ),
    )
    parser.add_argument(
        "--python-executable",
        default=None,
        help="Explicit Python executable for calibration steps. Overrides --conda-env when provided.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run a step even if its main output already exists.",
    )
    parser.add_argument(
        "--cols",
        type=int,
        default=8,
        help="Number of inner corners across the chessboard width in the image.",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=6,
        help="Number of inner corners across the chessboard height in the image.",
    )
    parser.add_argument(
        "--square-size-mm",
        type=float,
        default=160.0,
        help="Chessboard square size in millimeters.",
    )
    parser.add_argument(
        "--board-squares-x",
        type=int,
        default=9,
        help="Number of physical checkerboard squares across the width.",
    )
    parser.add_argument(
        "--board-squares-y",
        type=int,
        default=7,
        help="Number of physical checkerboard squares across the height.",
    )
    parser.add_argument(
        "--camera-model",
        choices=("pinhole", "fisheye"),
        default="pinhole",
        help="Camera intrinsic model used by calibrate_camera.py.",
    )
    parser.add_argument(
        "--undistort-alpha",
        type=float,
        default=0.0,
        help="Alpha passed to undistort_images.py.",
    )
    parser.add_argument(
        "--skip-pcd-filter",
        action="store_true",
        help="Skip intensity filtering and review/calibrate directly on the raw PCD files.",
    )
    parser.add_argument(
        "--min-intensity",
        type=float,
        default=40.0,
        help="Minimum LiDAR intensity kept by process_pcd_intensity.py.",
    )
    parser.add_argument(
        "--max-intensity",
        type=float,
        default=120.0,
        help="Maximum LiDAR intensity kept by process_pcd_intensity.py.",
    )
    parser.add_argument(
        "--min-z",
        type=float,
        default=None,
        help="Optional minimum LiDAR z value kept before checkerboard clustering.",
    )
    parser.add_argument(
        "--max-z",
        type=float,
        default=None,
        help="Optional maximum LiDAR z value kept before checkerboard clustering.",
    )
    parser.add_argument(
        "--refine",
        action="store_true",
        help="Enable the optional corner-based non-linear refinement in calibrate_lidar_camera.py.",
    )
    parser.add_argument(
        "--use-opencl",
        action="store_true",
        help="Enable OpenCL in the camera and LiDAR calibration scripts.",
    )
    parser.add_argument(
        "--camera-extra-arg",
        action="append",
        default=[],
        help="Extra raw argument appended to calibrate_camera.py. Can be repeated.",
    )
    parser.add_argument(
        "--undistort-extra-arg",
        action="append",
        default=[],
        help="Extra raw argument appended to undistort_images.py. Can be repeated.",
    )
    parser.add_argument(
        "--pcd-extra-arg",
        action="append",
        default=[],
        help="Extra raw argument appended to process_pcd_intensity.py. Can be repeated.",
    )
    parser.add_argument(
        "--review-extra-arg",
        action="append",
        default=[],
        help="Extra raw argument appended to detect_checkerboard_pcd.py. Can be repeated.",
    )
    parser.add_argument(
        "--lidar-extra-arg",
        action="append",
        default=[],
        help="Extra raw argument appended to calibrate_lidar_camera.py. Can be repeated.",
    )
    parser.add_argument(
        "--colorizer-config-dir",
        type=Path,
        default=Path("lidar_camera_colorizer/config"),
        help=(
            "Config directory of the ROS colorizer package. Used only when "
            "--install-colorizer-config is enabled."
        ),
    )
    parser.add_argument(
        "--install-colorizer-config",
        action="store_true",
        help=(
            "Also copy the exported camera_intrinsics.yaml and extrinsics.yaml into "
            "the ROS colorizer package config directory."
        ),
    )


def resolve_workspace_dir(dataset_dir: Path, requested: Path | None) -> Path:
    if requested is not None:
        return requested.expanduser().resolve()
    return (pipeline_root() / WORKSPACE_ROOT_NAME / dataset_dir.name).resolve()


def ensure_workspace_dirs(workspace_dir: Path) -> dict[str, Path]:
    paths = {name: workspace_dir / dirname for name, dirname in STEP_DIRS.items()}
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    for name in ("images_raw", "pcds_raw", "meta"):
        (paths["input"] / name).mkdir(parents=True, exist_ok=True)
    return paths


def parse_meta_file(path: Path) -> dict[str, str]:
    data: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or "=" not in line:
            continue
        key, value = line.split("=", 1)
        data[key.strip()] = value.strip()
    return data


def identify_frame_file(path: Path) -> tuple[str | None, str | None]:
    suffix = path.suffix.lower()
    name = path.name
    if name.startswith("image_") and suffix in IMAGE_SUFFIXES:
        return "image", path.stem[len("image_") :]
    if name.startswith("cloud_") and suffix in PCD_SUFFIXES:
        return "cloud", path.stem[len("cloud_") :]
    if name.startswith("meta_") and suffix == ".txt":
        return "meta", path.stem[len("meta_") :]
    return None, None


def scan_dataset(dataset_dir: Path) -> dict:
    dataset_dir = dataset_dir.expanduser().resolve()
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")

    records: dict[str, FrameRecord] = {}
    ignored_files: list[str] = []

    for path in sorted(dataset_dir.iterdir()):
        if not path.is_file():
            continue
        kind, frame_id = identify_frame_file(path)
        if kind is None or frame_id is None:
            ignored_files.append(path.name)
            continue

        record = records.setdefault(frame_id, FrameRecord(frame_id=frame_id))
        if kind == "image":
            record.image_path = str(path.resolve())
        elif kind == "cloud":
            record.cloud_path = str(path.resolve())
        elif kind == "meta":
            record.meta_path = str(path.resolve())
            record.meta = parse_meta_file(path)

    matched_records = [record for record in records.values() if record.is_complete]
    incomplete_records = [record for record in records.values() if not record.is_complete]

    receive_gaps: list[float] = []
    for record in matched_records:
        value = record.meta.get("receive_time_gap")
        if value is None:
            continue
        try:
            receive_gaps.append(float(value))
        except ValueError:
            continue

    summary = {
        "dataset_dir": str(dataset_dir),
        "total_frame_ids": len(records),
        "matched_pairs": len(matched_records),
        "incomplete_pairs": len(incomplete_records),
        "ignored_files": ignored_files,
        "receive_time_gap_stats_sec": {
            "count": len(receive_gaps),
            "min": min(receive_gaps) if receive_gaps else None,
            "max": max(receive_gaps) if receive_gaps else None,
            "mean": (sum(receive_gaps) / len(receive_gaps)) if receive_gaps else None,
        },
    }

    return {
        "summary": summary,
        "matched_records": [asdict(record) for record in sorted(matched_records, key=lambda item: item.frame_id)],
        "incomplete_records": [asdict(record) for record in sorted(incomplete_records, key=lambda item: item.frame_id)],
    }


def create_staged_file(src: Path, dst: Path, mode: str) -> None:
    if dst.exists() or dst.is_symlink():
        if dst.is_symlink() and dst.resolve() == src.resolve():
            return
        raise FileExistsError(f"Destination already exists and points elsewhere: {dst}")

    if mode == "symlink":
        dst.symlink_to(src.resolve())
    elif mode == "copy":
        shutil.copy2(src, dst)
    else:
        raise ValueError(f"Unsupported link mode: {mode}")


def write_json(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path: Path, rows: Iterable[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def yaml_scalar(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, str):
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return str(value)


def yaml_inline_list(values: list[object]) -> str:
    return "[" + ", ".join(yaml_scalar(item) for item in values) + "]"


def write_colorizer_camera_yaml(
    output_path: Path,
    image_width: int,
    image_height: int,
    camera_matrix: list[list[float]],
    distortion_coefficients: list[float],
    undistorted_camera_matrix: list[list[float]],
) -> None:
    lines = [
        f"image_width: {image_width}",
        f"image_height: {image_height}",
        "camera_matrix:",
        *[f"  - {yaml_inline_list(row)}" for row in camera_matrix],
        "distortion_coefficients:",
        f"  - {yaml_inline_list(distortion_coefficients)}",
        "undistorted_camera_matrix:",
        *[f"  - {yaml_inline_list(row)}" for row in undistorted_camera_matrix],
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def write_colorizer_extrinsics_yaml(
    output_path: Path,
    transform_camera_lidar: list[list[float]],
    transform_lidar_camera: list[list[float]],
) -> None:
    lines = [
        "T_camera_lidar:",
        *[f"  - {yaml_inline_list(row)}" for row in transform_camera_lidar],
        "T_lidar_camera:",
        *[f"  - {yaml_inline_list(row)}" for row in transform_lidar_camera],
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def write_text_file(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def copy_if_exists(src: Path, dst: Path) -> bool:
    if not src.is_file():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def prepare_workspace(args: argparse.Namespace) -> tuple[Path, dict[str, Path], dict]:
    dataset_dir = args.dataset_dir.expanduser().resolve()
    workspace_dir = resolve_workspace_dir(dataset_dir, args.workspace_dir)
    paths = ensure_workspace_dirs(workspace_dir)
    manifest = scan_dataset(dataset_dir)

    if manifest["summary"]["matched_pairs"] == 0:
        raise RuntimeError(f"No complete image/cloud pairs found in {dataset_dir}")

    image_stage_dir = paths["input"] / "images_raw"
    pcd_stage_dir = paths["input"] / "pcds_raw"
    meta_stage_dir = paths["input"] / "meta"

    for record in manifest["matched_records"]:
        image_src = Path(record["image_path"])
        cloud_src = Path(record["cloud_path"])
        create_staged_file(image_src, image_stage_dir / image_src.name, args.link_mode)
        create_staged_file(cloud_src, pcd_stage_dir / cloud_src.name, args.link_mode)
        if record.get("meta_path"):
            meta_src = Path(record["meta_path"])
            create_staged_file(meta_src, meta_stage_dir / meta_src.name, args.link_mode)

    manifest_path = paths["input"] / "dataset_manifest.json"
    write_json(manifest_path, manifest)

    csv_rows: list[dict[str, object]] = []
    for record in manifest["matched_records"]:
        meta = record.get("meta", {}) or {}
        csv_rows.append(
            {
                "frame_id": record["frame_id"],
                "image_name": Path(record["image_path"]).name if record.get("image_path") else "",
                "cloud_name": Path(record["cloud_path"]).name if record.get("cloud_path") else "",
                "meta_name": Path(record["meta_path"]).name if record.get("meta_path") else "",
                "receive_time_gap_sec": meta.get("receive_time_gap", ""),
                "cloud_frame_id": meta.get("cloud_frame_id", ""),
                "image_frame_id": meta.get("image_frame_id", ""),
            }
        )
    write_csv(
        paths["input"] / "paired_frames.csv",
        csv_rows,
        [
            "frame_id",
            "image_name",
            "cloud_name",
            "meta_name",
            "receive_time_gap_sec",
            "cloud_frame_id",
            "image_frame_id",
        ],
    )

    config = build_pipeline_config(args, dataset_dir, workspace_dir)
    write_json(workspace_dir / "pipeline_config.json", config)

    return workspace_dir, paths, manifest


def build_pipeline_config(
    args: argparse.Namespace, dataset_dir: Path, workspace_dir: Path
) -> dict[str, object]:
    return {
        "dataset_dir": str(dataset_dir),
        "workspace_dir": str(workspace_dir),
        "conda_env": args.conda_env,
        "python_executable": args.python_executable,
        "board": {
            "cols": args.cols,
            "rows": args.rows,
            "square_size_mm": args.square_size_mm,
            "board_squares_x": args.board_squares_x,
            "board_squares_y": args.board_squares_y,
        },
        "camera_model": args.camera_model,
        "undistort_alpha": args.undistort_alpha,
        "pcd_filter": {
            "enabled": not args.skip_pcd_filter,
            "min_intensity": args.min_intensity,
            "max_intensity": args.max_intensity,
        },
        "z_filter": {
            "min_z": args.min_z,
            "max_z": args.max_z,
        },
        "refine": args.refine,
        "use_opencl": args.use_opencl,
    }


def load_manifest(workspace_dir: Path) -> dict:
    manifest_path = workspace_dir / STEP_DIRS["input"] / "dataset_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Workspace is not prepared yet. Missing manifest: {manifest_path}"
        )
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def pick_python_runner(args: argparse.Namespace) -> list[str]:
    if args.python_executable:
        return [args.python_executable]
    if args.conda_env:
        return ["conda", "run", "-n", args.conda_env, "python", "-u"]
    return [sys.executable]


def log_path_for(workspace_dir: Path, step_name: str) -> Path:
    return workspace_dir / STEP_DIRS["logs"] / f"{step_name}.log"


def run_subprocess(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_fp:
        command_line = shlex.join(command)
        print(f"$ {command_line}")
        log_fp.write(f"$ {command_line}\n")
        log_fp.flush()

        process = subprocess.Popen(
            command,
            cwd=str(pipeline_root()),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            log_fp.write(line)
        return_code = process.wait()
        if return_code != 0:
            raise RuntimeError(f"Command failed with exit code {return_code}: {command_line}")


def main_output_exists(path: Path) -> bool:
    return path.is_file() or path.is_dir()


def run_prepare(args: argparse.Namespace) -> Path:
    workspace_dir, _, manifest = prepare_workspace(args)
    summary = manifest["summary"]
    print(f"Workspace: {workspace_dir}")
    print(f"Matched pairs: {summary['matched_pairs']}")
    print(f"Incomplete pairs: {summary['incomplete_pairs']}")
    return workspace_dir


def run_camera(args: argparse.Namespace) -> Path:
    workspace_dir, paths, _ = prepare_workspace(args)
    output_dir = paths["camera"]
    output_file = output_dir / "calibration_result.yaml"
    if output_file.is_file() and not args.force:
        print(f"Skipping camera step because output already exists: {output_file}")
        return output_dir

    command = [
        *pick_python_runner(args),
        str(pipeline_root() / "calibrate_camera.py"),
        "--input-dir",
        str(paths["input"] / "images_raw"),
        "--output-dir",
        str(output_dir),
        "--cols",
        str(args.cols),
        "--rows",
        str(args.rows),
        "--square-size-mm",
        str(args.square_size_mm),
        "--model",
        args.camera_model,
    ]
    if args.use_opencl:
        command.append("--use-opencl")
    command.extend(args.camera_extra_arg)
    run_subprocess(command, log_path_for(workspace_dir, "camera"))
    return output_dir


def run_undistort(args: argparse.Namespace) -> Path:
    workspace_dir, paths, _ = prepare_workspace(args)
    camera_output = run_camera(args)
    output_dir = paths["undistort"]
    if output_dir.is_dir() and any(output_dir.glob("*")) and not args.force:
        print(f"Skipping undistort step because outputs already exist: {output_dir}")
        return output_dir

    command = [
        *pick_python_runner(args),
        str(pipeline_root() / "undistort_images.py"),
        "--calibration-file",
        str(camera_output / "calibration_result.yaml"),
        "--input-dir",
        str(paths["input"] / "images_raw"),
        "--output-dir",
        str(output_dir),
        "--alpha",
        str(args.undistort_alpha),
        "--keep-size",
    ]
    command.extend(args.undistort_extra_arg)
    run_subprocess(command, log_path_for(workspace_dir, "undistort"))
    return output_dir


def pcd_input_dir(paths: dict[str, Path], skip_pcd_filter: bool) -> Path:
    return paths["input"] / "pcds_raw" if skip_pcd_filter else paths["pcd"]


def run_process_pcd(args: argparse.Namespace) -> Path:
    workspace_dir, paths, _ = prepare_workspace(args)
    if args.skip_pcd_filter:
        print("Skipping point-cloud intensity filtering by request.")
        return paths["input"] / "pcds_raw"

    output_dir = paths["pcd"]
    if output_dir.is_dir() and any(output_dir.glob("*.pcd")) and not args.force:
        print(f"Skipping PCD filter step because outputs already exist: {output_dir}")
        return output_dir

    command = [
        *pick_python_runner(args),
        str(pipeline_root() / "process_pcd_intensity.py"),
        "--input-dir",
        str(paths["input"] / "pcds_raw"),
        "--output-dir",
        str(output_dir),
        "--min-intensity",
        str(args.min_intensity),
        "--max-intensity",
        str(args.max_intensity),
    ]
    command.extend(args.pcd_extra_arg)
    run_subprocess(command, log_path_for(workspace_dir, "process_pcd"))
    return output_dir


def run_review(args: argparse.Namespace) -> Path:
    workspace_dir, paths, _ = prepare_workspace(args)
    pcd_dir = run_process_pcd(args)
    state_file = paths["review"] / "checkerboard_review_state.json"
    command = [
        *pick_python_runner(args),
        str(pipeline_root() / "detect_checkerboard_pcd.py"),
        "--input-dir",
        str(pcd_dir),
        "--state-file",
        str(state_file),
        "--square-size-mm",
        str(args.square_size_mm),
        "--squares-x",
        str(args.board_squares_x),
        "--squares-y",
        str(args.board_squares_y),
    ]
    if args.min_z is not None:
        command.extend(["--min-z", str(args.min_z)])
    if args.max_z is not None:
        command.extend(["--max-z", str(args.max_z)])
    command.extend(args.review_extra_arg)
    run_subprocess(command, log_path_for(workspace_dir, "review"))
    return state_file


def run_lidar(args: argparse.Namespace) -> Path:
    workspace_dir, paths, _ = prepare_workspace(args)
    camera_output = run_camera(args)
    undistorted_dir = run_undistort(args)
    pcd_dir = run_process_pcd(args)
    state_file = paths["review"] / "checkerboard_review_state.json"
    if not state_file.is_file():
        raise FileNotFoundError(
            f"Missing checkerboard review state file. Run the review step first: {state_file}"
        )

    output_dir = paths["lidar"]
    result_file = output_dir / "lidar_camera_calibration.json"
    if result_file.is_file() and not args.force:
        print(f"Skipping LiDAR-camera calibration because output already exists: {result_file}")
        return output_dir

    command = [
        *pick_python_runner(args),
        str(pipeline_root() / "calibrate_lidar_camera.py"),
        "--state-file",
        str(state_file),
        "--pcd-dir",
        str(pcd_dir),
        "--image-dir",
        str(undistorted_dir),
        "--camera-calibration-file",
        str(camera_output / "calibration_result.yaml"),
        "--output-dir",
        str(output_dir),
        "--square-size-mm",
        str(args.square_size_mm),
        "--board-squares-x",
        str(args.board_squares_x),
        "--board-squares-y",
        str(args.board_squares_y),
        "--cols",
        str(args.cols),
        "--rows",
        str(args.rows),
        "--undistort-alpha",
        str(args.undistort_alpha),
    ]
    if args.min_z is not None:
        command.extend(["--min-z", str(args.min_z)])
    if args.max_z is not None:
        command.extend(["--max-z", str(args.max_z)])
    if args.use_opencl:
        command.append("--use-opencl")
    if args.refine:
        command.append("--refine")
    command.extend(args.lidar_extra_arg)
    run_subprocess(command, log_path_for(workspace_dir, "lidar"))
    return output_dir


def run_export_colorizer(args: argparse.Namespace) -> Path:
    workspace_dir, paths, _ = prepare_workspace(args)
    camera_summary_path = paths["camera"] / "calibration_summary.json"
    lidar_summary_path = paths["lidar"] / "lidar_camera_calibration.json"

    if not camera_summary_path.is_file():
        raise FileNotFoundError(
            f"Missing camera calibration summary. Run the camera step first: {camera_summary_path}"
        )
    if not lidar_summary_path.is_file():
        raise FileNotFoundError(
            f"Missing LiDAR-camera calibration result. Run the lidar step first: {lidar_summary_path}"
        )

    camera_summary = json.loads(camera_summary_path.read_text(encoding="utf-8"))
    lidar_summary = json.loads(lidar_summary_path.read_text(encoding="utf-8"))

    image_size = camera_summary.get("image_size")
    if not isinstance(image_size, dict):
        raise ValueError(f"Invalid image_size in {camera_summary_path}")

    camera_matrix = camera_summary.get("camera_matrix")
    distortion_coefficients = camera_summary.get("distortion_coefficients")
    undistorted_camera_matrix = lidar_summary.get("camera_matrix_undistorted")
    transform_camera_lidar = lidar_summary.get("T_camera_lidar")
    transform_lidar_camera = lidar_summary.get("T_lidar_camera")

    missing_fields: list[str] = []
    for field_name, value in (
        ("camera_matrix", camera_matrix),
        ("distortion_coefficients", distortion_coefficients),
        ("camera_matrix_undistorted", undistorted_camera_matrix),
        ("T_camera_lidar", transform_camera_lidar),
        ("T_lidar_camera", transform_lidar_camera),
    ):
        if value is None:
            missing_fields.append(field_name)
    if missing_fields:
        raise ValueError(
            f"Missing field(s) needed for colorizer export: {', '.join(missing_fields)}"
        )

    output_dir = paths["ros"]
    output_dir.mkdir(parents=True, exist_ok=True)

    camera_yaml_path = output_dir / "camera_intrinsics.yaml"
    extrinsics_yaml_path = output_dir / "extrinsics.yaml"
    params_yaml_path = output_dir / "params.yaml"
    readme_path = output_dir / "README.txt"

    write_colorizer_camera_yaml(
        camera_yaml_path,
        image_width=int(image_size["width"]),
        image_height=int(image_size["height"]),
        camera_matrix=camera_matrix,
        distortion_coefficients=distortion_coefficients,
        undistorted_camera_matrix=undistorted_camera_matrix,
    )
    write_colorizer_extrinsics_yaml(
        extrinsics_yaml_path,
        transform_camera_lidar=transform_camera_lidar,
        transform_lidar_camera=transform_lidar_camera,
    )

    source_params = pipeline_root() / "lidar_camera_colorizer" / "config" / "params.yaml"
    copied_params = copy_if_exists(source_params, params_yaml_path)

    lines = [
        "ROS colorizer config export finished.",
        f"Workspace: {workspace_dir}",
        f"Camera intrinsics: {camera_yaml_path}",
        f"Extrinsics: {extrinsics_yaml_path}",
        (
            f"Params template: {params_yaml_path}"
            if copied_params
            else "Params template: source params.yaml not found"
        ),
        "",
        "Sources:",
        f"- {camera_summary_path}",
        f"- {lidar_summary_path}",
        "",
        "Notes:",
        f"- undistorted_camera_matrix comes from the LiDAR-camera calibration result and matches undistort_alpha={args.undistort_alpha}.",
        "- camera_matrix and distortion_coefficients come from the camera calibration summary.",
        "",
    ]
    if args.install_colorizer_config:
        package_config_dir = (pipeline_root() / args.colorizer_config_dir).resolve()
        package_config_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(camera_yaml_path, package_config_dir / "camera_intrinsics.yaml")
        shutil.copy2(extrinsics_yaml_path, package_config_dir / "extrinsics.yaml")
        if copied_params:
            shutil.copy2(params_yaml_path, package_config_dir / "params.yaml")
        lines.append(f"Installed into package config dir: {package_config_dir}")

    write_text_file(readme_path, "\n".join(lines))
    print(f"Exported ROS colorizer config to: {output_dir}")
    if args.install_colorizer_config:
        print(
            "Installed config into package: "
            f"{(pipeline_root() / args.colorizer_config_dir).resolve()}"
        )
    return output_dir


def load_json_if_exists(path: Path) -> dict | list | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def review_counts(state: dict | None) -> tuple[int, int]:
    if not isinstance(state, dict):
        return 0, 0
    decisions = state.get("decisions", {})
    keep = sum(1 for item in decisions.values() if item.get("decision") == "keep")
    reject = sum(1 for item in decisions.values() if item.get("decision") == "reject")
    return keep, reject


def run_status(args: argparse.Namespace) -> None:
    workspace_dir = resolve_workspace_dir(args.dataset_dir.expanduser().resolve(), args.workspace_dir)
    print(f"Workspace: {workspace_dir}")

    manifest = load_json_if_exists(workspace_dir / STEP_DIRS["input"] / "dataset_manifest.json")
    if manifest is None:
        print("Prepare: not run")
        return

    summary = manifest["summary"]
    print(
        f"Prepare: matched_pairs={summary['matched_pairs']}, "
        f"incomplete_pairs={summary['incomplete_pairs']}"
    )

    camera_summary = load_json_if_exists(
        workspace_dir / STEP_DIRS["camera"] / "calibration_summary.json"
    )
    if camera_summary is None:
        print("Camera: not run")
    else:
        print(
            "Camera: "
            f"detected_images={camera_summary.get('detected_images')}/"
            f"{camera_summary.get('total_images')}, "
            f"rms={camera_summary.get('rms_reprojection_error')}"
        )

    undistorted_dir = workspace_dir / STEP_DIRS["undistort"]
    undistorted_count = len(list(undistorted_dir.glob("*"))) if undistorted_dir.is_dir() else 0
    print(f"Undistort: files={undistorted_count}")

    filtered_dir = workspace_dir / STEP_DIRS["pcd"]
    filtered_count = len(list(filtered_dir.glob("*.pcd"))) if filtered_dir.is_dir() else 0
    print(f"PCD filter: files={filtered_count}")

    review_state = load_json_if_exists(
        workspace_dir / STEP_DIRS["review"] / "checkerboard_review_state.json"
    )
    keep, reject = review_counts(review_state if isinstance(review_state, dict) else None)
    print(f"Review: keep={keep}, reject={reject}")

    lidar_summary = load_json_if_exists(
        workspace_dir / STEP_DIRS["lidar"] / "lidar_camera_calibration.json"
    )
    if lidar_summary is None:
        print("LiDAR-camera: not run")
    else:
        print(
            "LiDAR-camera: "
            f"matched_frames={lidar_summary.get('matched_frames')}, "
            f"fit_inliers={lidar_summary.get('fit_inliers')}, "
            f"projection_center_mean_px={lidar_summary.get('projection_center_mean_px')}"
        )

    ros_dir = workspace_dir / STEP_DIRS["ros"]
    camera_yaml = ros_dir / "camera_intrinsics.yaml"
    extrinsics_yaml = ros_dir / "extrinsics.yaml"
    if camera_yaml.is_file() and extrinsics_yaml.is_file():
        print(f"ROS colorizer export: ready ({ros_dir})")
    else:
        print("ROS colorizer export: not run")


def conda_env_exists(env_name: str) -> bool:
    result = subprocess.run(
        ["conda", "env", "list", "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(result.stdout)
    envs = payload.get("envs", [])
    suffix = os.sep + env_name
    return any(path.endswith(suffix) for path in envs)


def run_create_env(args: argparse.Namespace) -> None:
    env_file = pipeline_root() / "environment.yml"
    if not env_file.is_file():
        raise FileNotFoundError(f"Missing environment file: {env_file}")

    exists = conda_env_exists(args.env_name)
    action = "update" if exists else "create"
    command = [
        args.solver,
        "env",
        action,
        "-n",
        args.env_name,
        "-f",
        str(env_file),
    ]
    if action == "update":
        command.append("--prune")
    run_subprocess(command, pipeline_root() / STEP_DIRS["logs"] / f"env_{action}.log")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "create-env":
        run_create_env(args)
        return
    if args.command == "prepare":
        run_prepare(args)
        return
    if args.command == "camera":
        run_camera(args)
        return
    if args.command == "undistort":
        run_undistort(args)
        return
    if args.command == "process-pcd":
        run_process_pcd(args)
        return
    if args.command == "review":
        run_review(args)
        return
    if args.command == "lidar":
        run_lidar(args)
        return
    if args.command == "export-colorizer":
        run_export_colorizer(args)
        return
    if args.command == "all":
        run_prepare(args)
        run_camera(args)
        run_undistort(args)
        run_process_pcd(args)
        run_review(args)
        run_lidar(args)
        return
    if args.command == "status":
        run_status(args)
        return

    raise RuntimeError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
