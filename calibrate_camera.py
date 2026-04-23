#!/usr/bin/env python3
"""Calibrate a camera from chessboard images using OpenCV."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Iterable

import numpy as np

cv2 = None


DEFAULT_BOARD_SIZE = (8, 6)
DEFAULT_SQUARE_SIZE_MM = 160.0
SUPPORTED_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Use OpenCV to calibrate a camera from chessboard images."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Directory containing calibration images. Defaults to ./cam_calib if it exists, otherwise the script directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("calibration_output"),
        help="Directory for calibration results and debug images.",
    )
    parser.add_argument(
        "--cols",
        type=int,
        default=DEFAULT_BOARD_SIZE[0],
        help="Number of inner corners along the chessboard width.",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=DEFAULT_BOARD_SIZE[1],
        help="Number of inner corners along the chessboard height.",
    )
    parser.add_argument(
        "--square-size-mm",
        type=float,
        default=DEFAULT_SQUARE_SIZE_MM,
        help="Chessboard square size in millimeters.",
    )
    parser.add_argument(
        "--use-opencl",
        action="store_true",
        help="Enable OpenCL acceleration. May be faster on some systems, but can be unstable on misconfigured OpenCV/OpenCL setups.",
    )
    parser.add_argument(
        "--model",
        choices=("pinhole", "fisheye"),
        default="pinhole",
        help="Camera model to calibrate. Use fisheye for very wide-angle lenses.",
    )
    return parser.parse_args()


def resolve_input_dir(script_dir: Path, requested: Path | None) -> Path:
    if requested is not None:
        return requested.expanduser().resolve()

    candidate = script_dir / "cam_calib"
    if candidate.is_dir():
        return candidate.resolve()
    return script_dir.resolve()


def list_image_files(input_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_SUFFIXES
        and not path.name.endswith(".download")
        and not path.name.endswith(".digest")
    )


def build_object_points(board_size: tuple[int, int], square_size_mm: float) -> np.ndarray:
    objp = np.zeros((board_size[0] * board_size[1], 3), np.float32)
    grid = np.mgrid[0 : board_size[0], 0 : board_size[1]].T.reshape(-1, 2)
    objp[:, :2] = grid * square_size_mm
    return objp


def suggest_alternative_board_sizes(
    gray: np.ndarray, requested_size: tuple[int, int]
) -> list[tuple[int, int]]:
    candidates: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = {requested_size}

    for dcols in (-1, 0, 1):
        for drows in (-1, 0, 1):
            candidate = (requested_size[0] + dcols, requested_size[1] + drows)
            if candidate[0] < 3 or candidate[1] < 3 or candidate in seen:
                continue
            seen.add(candidate)
            candidates.append(candidate)

    matches: list[tuple[int, int]] = []
    for candidate in candidates:
        found, _ = detect_corners(gray, candidate)
        if found:
            matches.append(candidate)

    return matches


def detect_corners(gray: np.ndarray, board_size: tuple[int, int]) -> tuple[bool, np.ndarray | None]:
    if hasattr(cv2, "findChessboardCornersSB"):
        flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
        found, corners = cv2.findChessboardCornersSB(gray, board_size, flags=flags)
        if found:
            return found, corners.astype(np.float32)

    flags = (
        cv2.CALIB_CB_ADAPTIVE_THRESH
        | cv2.CALIB_CB_NORMALIZE_IMAGE
        | cv2.CALIB_CB_FAST_CHECK
    )
    found, corners = cv2.findChessboardCorners(gray, board_size, flags=flags)
    if not found:
        return False, None

    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        30,
        0.001,
    )
    refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return True, refined


def ensure_same_image_size(size_ref: tuple[int, int] | None, size_now: tuple[int, int], image_path: Path) -> tuple[int, int]:
    if size_ref is None:
        return size_now
    if size_ref != size_now:
        raise ValueError(
            f"Image {image_path} has size {size_now}, which does not match the first image size {size_ref}."
        )
    return size_ref


def compute_reprojection_errors(
    object_points: list[np.ndarray],
    image_points: list[np.ndarray],
    rvecs: Iterable[np.ndarray],
    tvecs: Iterable[np.ndarray],
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    model: str,
) -> tuple[list[float], float]:
    per_image_errors: list[float] = []
    total_squared_error = 0.0
    total_points = 0

    for objp, imgp, rvec, tvec in zip(object_points, image_points, rvecs, tvecs):
        if model == "fisheye":
            objp_reshaped = objp.reshape(1, -1, 3)
            reprojected, _ = cv2.fisheye.projectPoints(
                objp_reshaped, rvec, tvec, camera_matrix, dist_coeffs
            )
            imgp_eval = imgp.reshape(-1, 1, 2)
            reprojected_eval = reprojected.reshape(-1, 1, 2)
        else:
            reprojected, _ = cv2.projectPoints(objp, rvec, tvec, camera_matrix, dist_coeffs)
            imgp_eval = imgp
            reprojected_eval = reprojected
        err = cv2.norm(imgp_eval, reprojected_eval, cv2.NORM_L2)
        point_count = len(reprojected)
        rmse = math.sqrt((err * err) / point_count)
        per_image_errors.append(rmse)
        total_squared_error += err * err
        total_points += point_count

    mean_error = math.sqrt(total_squared_error / total_points) if total_points else 0.0
    return per_image_errors, mean_error


def calibrate_camera_model(
    object_points: list[np.ndarray],
    image_points: list[np.ndarray],
    image_size: tuple[int, int],
    model: str,
) -> tuple[float, np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
    if model == "fisheye":
        obj_points_fisheye = [objp.reshape(1, -1, 3) for objp in object_points]
        img_points_fisheye = [imgp.reshape(1, -1, 2) for imgp in image_points]
        camera_matrix = np.zeros((3, 3), dtype=np.float64)
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)
        flags = (
            cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC
            | cv2.fisheye.CALIB_CHECK_COND
            | cv2.fisheye.CALIB_FIX_SKEW
        )
        criteria = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            100,
            1e-6,
        )
        rms_error, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.fisheye.calibrate(
            obj_points_fisheye,
            img_points_fisheye,
            image_size,
            camera_matrix,
            dist_coeffs,
            None,
            None,
            flags,
            criteria,
        )
        return rms_error, camera_matrix, dist_coeffs, rvecs, tvecs

    return cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        None,
        None,
    )


def save_calibration_yaml(
    output_path: Path,
    image_size: tuple[int, int],
    board_size: tuple[int, int],
    square_size_mm: float,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    rms_error: float,
    mean_error: float,
) -> None:
    fs = cv2.FileStorage(str(output_path), cv2.FILE_STORAGE_WRITE)
    if not fs.isOpened():
        raise OSError(f"Could not open {output_path} for writing.")

    fs.write("image_width", image_size[0])
    fs.write("image_height", image_size[1])
    fs.write("board_cols", board_size[0])
    fs.write("board_rows", board_size[1])
    fs.write("square_size_mm", float(square_size_mm))
    fs.write("rms_reprojection_error", float(rms_error))
    fs.write("mean_reprojection_error", float(mean_error))
    fs.write("camera_matrix", camera_matrix)
    fs.write("distortion_coefficients", dist_coeffs)
    fs.release()


def configure_opencv_runtime() -> None:
    """Disable OpenCL to avoid cache-write failures on systems with broken cache dirs."""
    if hasattr(cv2, "ocl"):
        cv2.ocl.setUseOpenCL(False)


def load_cv2(use_opencl: bool):
    if use_opencl:
        os.environ.pop("OPENCV_OPENCL_RUNTIME", None)
    else:
        os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"

    import cv2 as imported_cv2

    if hasattr(imported_cv2, "ocl"):
        imported_cv2.ocl.setUseOpenCL(use_opencl)

    return imported_cv2


def log(message: str) -> None:
    print(message, flush=True)


def main() -> None:
    global cv2
    args = parse_args()
    cv2 = load_cv2(args.use_opencl)
    if not args.use_opencl:
        configure_opencv_runtime()
    script_dir = Path(__file__).resolve().parent
    input_dir = resolve_input_dir(script_dir, args.input_dir)
    output_dir = args.output_dir.expanduser().resolve()
    annotated_dir = output_dir / "annotated"
    output_dir.mkdir(parents=True, exist_ok=True)
    annotated_dir.mkdir(parents=True, exist_ok=True)

    board_size = (args.cols, args.rows)
    image_files = list_image_files(input_dir)
    if not image_files:
        raise FileNotFoundError(
            f"No calibration images found in {input_dir}. Supported suffixes: {sorted(SUPPORTED_SUFFIXES)}"
        )

    log(f"OpenCV version: {cv2.__version__}")
    log(f"OpenCL enabled: {cv2.ocl.useOpenCL() if hasattr(cv2, 'ocl') else False}")
    log(f"Calibration model: {args.model}")
    log(f"Input directory: {input_dir}")
    log(f"Images found: {len(image_files)}")
    log(f"Board size (inner corners): {board_size[0]} x {board_size[1]}")
    log("Starting chessboard detection...")

    objp = build_object_points(board_size, args.square_size_mm)
    object_points: list[np.ndarray] = []
    image_points: list[np.ndarray] = []
    detection_report: list[dict] = []
    image_size: tuple[int, int] | None = None

    for index, image_path in enumerate(image_files, start=1):
        log(f"[{index}/{len(image_files)}] Processing {image_path.name}")
        image = cv2.imread(str(image_path))
        if image is None:
            log(f"[{index}/{len(image_files)}] Failed to read {image_path.name}")
            detection_report.append(
                {
                    "image": image_path.name,
                    "status": "read_failed",
                }
            )
            continue

        height, width = image.shape[:2]
        image_size = ensure_same_image_size(image_size, (width, height), image_path)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        found, corners = detect_corners(gray, board_size)

        if found and corners is not None:
            object_points.append(objp.copy())
            image_points.append(corners)
            cv2.drawChessboardCorners(image, board_size, corners, found)
            cv2.imwrite(str(annotated_dir / image_path.name), image)
            log(f"[{index}/{len(image_files)}] Detected chessboard in {image_path.name}")

            corners_2d = corners.reshape(-1, 2)
            detection_report.append(
                {
                    "image": image_path.name,
                    "status": "detected",
                    "image_size": {"width": width, "height": height},
                    "corner_count": int(len(corners_2d)),
                    "corners_px": [[float(x), float(y)] for x, y in corners_2d],
                }
            )
        else:
            log(f"[{index}/{len(image_files)}] No chessboard found in {image_path.name}")
            detection_report.append(
                {
                    "image": image_path.name,
                    "status": "not_detected",
                    "image_size": {"width": width, "height": height},
                    "corner_count": 0,
                }
            )

    valid_count = len(image_points)
    log(f"Detection finished. Valid images: {valid_count}/{len(image_files)}")
    if valid_count < 3:
        hint = ""
        if detection_report:
            first_failed = next(
                (
                    entry["image"]
                    for entry in detection_report
                    if entry.get("status") == "not_detected"
                ),
                None,
            )
            if first_failed is not None:
                first_image = cv2.imread(str(input_dir / first_failed), cv2.IMREAD_GRAYSCALE)
                if first_image is not None:
                    suggested = suggest_alternative_board_sizes(first_image, board_size)
                    if suggested:
                        hint = (
                            " Detected a chessboard with alternative inner-corner size(s): "
                            + ", ".join(f"{cols}x{rows}" for cols, rows in suggested)
                            + "."
                        )
        raise RuntimeError(
            f"Only {valid_count} images produced valid chessboard detections. At least 3 are recommended for calibration.{hint}"
        )

    log("Running calibration solve...")
    rms_error, camera_matrix, dist_coeffs, rvecs, tvecs = calibrate_camera_model(
        object_points,
        image_points,
        image_size,
        args.model,
    )

    per_image_errors, mean_error = compute_reprojection_errors(
        object_points,
        image_points,
        rvecs,
        tvecs,
        camera_matrix,
        dist_coeffs,
        args.model,
    )

    used_image_names = [
        entry["image"] for entry in detection_report if entry.get("status") == "detected"
    ]
    per_image_error_map = {
        name: float(err) for name, err in zip(used_image_names, per_image_errors)
    }

    for entry in detection_report:
        if entry.get("status") == "detected":
            entry["reprojection_error_px"] = per_image_error_map[entry["image"]]

    save_calibration_yaml(
        output_dir / "calibration_result.yaml",
        image_size,
        board_size,
        args.square_size_mm,
        camera_matrix,
        dist_coeffs,
        rms_error,
        mean_error,
    )

    result_summary = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "model": args.model,
        "board_size": {"cols": board_size[0], "rows": board_size[1]},
        "square_size_mm": args.square_size_mm,
        "image_size": {"width": image_size[0], "height": image_size[1]},
        "total_images": len(image_files),
        "detected_images": valid_count,
        "failed_images": len(image_files) - valid_count,
        "rms_reprojection_error": float(rms_error),
        "mean_reprojection_error": float(mean_error),
        "camera_matrix": camera_matrix.tolist(),
        "distortion_coefficients": dist_coeffs.reshape(-1).tolist(),
        "per_image_reprojection_error_px": per_image_error_map,
    }

    with (output_dir / "detection_report.json").open("w", encoding="utf-8") as fp:
        json.dump(detection_report, fp, indent=2, ensure_ascii=False)

    with (output_dir / "calibration_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(result_summary, fp, indent=2, ensure_ascii=False)

    with (output_dir / "README.txt").open("w", encoding="utf-8") as fp:
        fp.write("Camera calibration finished.\n")
        fp.write(f"Input directory: {input_dir}\n")
        fp.write(f"Calibration model: {args.model}\n")
        fp.write(f"Total images: {len(image_files)}\n")
        fp.write(f"Detected chessboards: {valid_count}\n")
        fp.write(f"Image size: {image_size[0]} x {image_size[1]}\n")
        fp.write(f"Board size (inner corners): {board_size[0]} x {board_size[1]}\n")
        fp.write(f"Square size: {args.square_size_mm} mm\n")
        fp.write(f"RMS reprojection error: {rms_error:.6f}\n")
        fp.write(f"Mean reprojection error: {mean_error:.6f}\n")
        fp.write("YAML result: calibration_result.yaml\n")
        fp.write("Detection details: detection_report.json\n")
        fp.write("Annotated detections: annotated/\n")

    log("Calibration complete.")
    log(f"Input directory: {input_dir}")
    log(f"Images found: {len(image_files)}")
    log(f"Chessboards detected: {valid_count}")
    log(f"RMS reprojection error: {rms_error:.6f}")
    log(f"Mean reprojection error: {mean_error:.6f}")
    log(f"Results written to: {output_dir}")


if __name__ == "__main__":
    main()
