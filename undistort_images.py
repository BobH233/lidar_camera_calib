#!/usr/bin/env python3
"""Undistort images in a directory using OpenCV calibration results."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2


SUPPORTED_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
DEFAULT_CALIBRATION_FILE = Path("calibration_output_pinhole/calibration_result.yaml")
DEFAULT_INPUT_DIR = Path("image_distorted")
DEFAULT_OUTPUT_DIR = Path("image_undistorted")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Undistort all images in a directory using a pinhole camera calibration YAML."
    )
    parser.add_argument(
        "--calibration-file",
        type=Path,
        default=DEFAULT_CALIBRATION_FILE,
        help="Path to the OpenCV YAML calibration file.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing distorted input images.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where undistorted images will be written.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.0,
        help="Free scaling parameter for getOptimalNewCameraMatrix. 0 crops more black borders, 1 preserves more FOV.",
    )
    parser.add_argument(
        "--keep-size",
        action="store_true",
        help="Keep the original image size and do not crop to the valid ROI.",
    )
    return parser.parse_args()


def list_image_files(input_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_SUFFIXES
        and not path.name.endswith(".download")
        and not path.name.endswith(".digest")
    )


def load_calibration(calibration_file: Path) -> tuple[tuple[int, int], object, object]:
    fs = cv2.FileStorage(str(calibration_file), cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise FileNotFoundError(f"Could not open calibration file: {calibration_file}")

    image_width = int(fs.getNode("image_width").real())
    image_height = int(fs.getNode("image_height").real())
    camera_matrix = fs.getNode("camera_matrix").mat()
    dist_coeffs = fs.getNode("distortion_coefficients").mat()
    fs.release()

    if camera_matrix is None or dist_coeffs is None:
        raise ValueError(f"Calibration file is missing camera data: {calibration_file}")

    return (image_width, image_height), camera_matrix, dist_coeffs


def main() -> None:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    calibration_file = (script_dir / args.calibration_file).resolve()
    input_dir = (script_dir / args.input_dir).resolve()
    output_dir = (script_dir / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    calibrated_size, camera_matrix, dist_coeffs = load_calibration(calibration_file)
    image_files = list_image_files(input_dir)
    if not image_files:
        raise FileNotFoundError(
            f"No supported images found in {input_dir}. Supported suffixes: {sorted(SUPPORTED_SUFFIXES)}"
        )

    for image_path in image_files:
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Skipping unreadable file: {image_path.name}", flush=True)
            continue

        height, width = image.shape[:2]
        if (width, height) != calibrated_size:
            raise ValueError(
                f"Image {image_path.name} has size {(width, height)}, expected calibrated size {calibrated_size}."
            )

        new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
            camera_matrix,
            dist_coeffs,
            (width, height),
            args.alpha,
            (width, height),
        )
        undistorted = cv2.undistort(image, camera_matrix, dist_coeffs, None, new_camera_matrix)

        if args.keep_size:
            output = undistorted
        else:
            x, y, w, h = roi
            output = undistorted[y : y + h, x : x + w] if w > 0 and h > 0 else undistorted

        output_path = output_dir / image_path.name
        if not cv2.imwrite(str(output_path), output):
            raise OSError(f"Failed to write undistorted image: {output_path}")

        print(f"Wrote {output_path}", flush=True)


if __name__ == "__main__":
    main()
