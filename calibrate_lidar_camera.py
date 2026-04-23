#!/usr/bin/env python3
"""Calibrate a LiDAR-to-camera extrinsic from reviewed checkerboard frames."""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.cluster import DBSCAN
from scipy.optimize import least_squares

from detect_checkerboard_pcd import (
    fit_plane_ransac as detect_fit_plane_ransac,
    find_candidate_clusters as detect_find_candidate_clusters,
    load_binary_pcd as detect_load_binary_pcd,
    make_expected_patch as detect_make_expected_patch,
    select_expected_extent_points as detect_select_expected_extent_points,
    select_main_planar_component as detect_select_main_planar_component,
)

cv2 = None


DEFAULT_STATE_FILE = Path("checkerboard_review_state.json")
DEFAULT_IMAGE_DIR = Path("image_undistorted")
DEFAULT_OUTPUT_DIR = Path("lidar_camera_calibration_output")
DEFAULT_CAMERA_CALIBRATION_FILE = Path("calibration_output_pinhole/calibration_result.yaml")
SUPPORTED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass
class PcdData:
    xyz: np.ndarray
    intensity: np.ndarray | None
    removed_invalid_points: int = 0


@dataclass
class CandidateCluster:
    label: int
    points: np.ndarray
    center: np.ndarray
    basis: np.ndarray
    dims: np.ndarray
    width: float
    height: float
    thickness: float
    score: float


@dataclass
class PlaneFit:
    normal: np.ndarray
    offset: float
    inlier_mask: np.ndarray
    distances: np.ndarray


@dataclass
class LidarBoardObservation:
    pcd_name: str
    image_name: str
    center_lidar_m: np.ndarray
    normal_lidar: np.ndarray
    plane_axes_lidar: np.ndarray
    board_dims_m: np.ndarray
    rect_corners_lidar_m: np.ndarray
    inner_corners_lidar_m: np.ndarray
    board_points_lidar_m: np.ndarray
    plane_inlier_count: int
    cluster_point_count: int


@dataclass
class CameraBoardObservation:
    image_name: str
    image_size: tuple[int, int]
    corners_px: np.ndarray
    rvec: np.ndarray
    tvec: np.ndarray
    center_camera_m: np.ndarray
    normal_camera: np.ndarray
    rect_corners_camera_m: np.ndarray
    reprojection_rmse_px: float


@dataclass
class MatchedObservation:
    pcd_name: str
    image_name: str
    lidar: LidarBoardObservation
    camera: CameraBoardObservation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrate a LiDAR-to-camera extrinsic from reviewed checkerboard frames."
    )
    parser.add_argument(
        "--state-file",
        type=Path,
        default=DEFAULT_STATE_FILE,
        help="Checkerboard review JSON with keep/reject decisions.",
    )
    parser.add_argument(
        "--pcd-dir",
        type=Path,
        default=None,
        help="Directory containing reviewed PCD files. Defaults to ./processed_pcd if present, otherwise ./pcds.",
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=DEFAULT_IMAGE_DIR,
        help="Directory containing undistorted images used for LiDAR-camera calibration.",
    )
    parser.add_argument(
        "--camera-calibration-file",
        type=Path,
        default=DEFAULT_CAMERA_CALIBRATION_FILE,
        help="OpenCV YAML camera calibration used before undistortion.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where calibration results and projection validation images are written.",
    )
    parser.add_argument(
        "--square-size-mm",
        type=float,
        default=160.0,
        help="Checkerboard square size in millimeters.",
    )
    parser.add_argument(
        "--board-squares-x",
        type=int,
        default=9,
        help="Number of checkerboard squares across the width.",
    )
    parser.add_argument(
        "--board-squares-y",
        type=int,
        default=7,
        help="Number of checkerboard squares across the height.",
    )
    parser.add_argument(
        "--cols",
        type=int,
        default=8,
        help="Number of inner corners along checkerboard width in the image.",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=6,
        help="Number of inner corners along checkerboard height in the image.",
    )
    parser.add_argument(
        "--cluster-eps",
        type=float,
        default=0.08,
        help="DBSCAN radius in meters for LiDAR candidate clustering.",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=8,
        help="DBSCAN minimum samples for LiDAR candidate clustering.",
    )
    parser.add_argument(
        "--min-cluster-points",
        type=int,
        default=300,
        help="Ignore LiDAR clusters smaller than this many points.",
    )
    parser.add_argument(
        "--plane-threshold",
        type=float,
        default=0.05,
        help="Maximum point-to-plane distance in meters for LiDAR plane inliers.",
    )
    parser.add_argument(
        "--max-thickness",
        type=float,
        default=0.35,
        help="Maximum allowed LiDAR cluster thickness in meters.",
    )
    parser.add_argument(
        "--min-z",
        type=float,
        default=None,
        help="Optional minimum LiDAR z value in meters to keep before clustering.",
    )
    parser.add_argument(
        "--max-z",
        type=float,
        default=None,
        help="Optional maximum LiDAR z value in meters to keep before clustering.",
    )
    parser.add_argument(
        "--intensity-weight",
        type=float,
        default=0.5,
        help="How strongly intensity similarity influences LiDAR clustering.",
    )
    parser.add_argument(
        "--intensity-scale",
        type=float,
        default=None,
        help="Typical intensity difference treated as one normalized intensity unit.",
    )
    parser.add_argument(
        "--planar-cluster-eps",
        type=float,
        default=0.08,
        help="2D DBSCAN radius in meters for main planar component extraction.",
    )
    parser.add_argument(
        "--planar-min-samples",
        type=int,
        default=20,
        help="2D DBSCAN minimum samples for main planar component extraction.",
    )
    parser.add_argument(
        "--extent-margin-ratio",
        type=float,
        default=0.08,
        help="Relative margin allowed beyond expected board dimensions during LiDAR board fitting.",
    )
    parser.add_argument(
        "--ransac-iterations",
        type=int,
        default=1000,
        help="RANSAC iterations for center-based rigid alignment.",
    )
    parser.add_argument(
        "--center-inlier-threshold",
        type=float,
        default=0.12,
        help="Center residual threshold in meters for rigid-alignment inliers.",
    )
    parser.add_argument(
        "--normal-inlier-threshold-deg",
        type=float,
        default=20.0,
        help="Maximum allowed board-normal disagreement in degrees for rigid-alignment inliers.",
    )
    parser.add_argument(
        "--sample-board-points",
        type=int,
        default=1500,
        help="Maximum LiDAR board points to project for validation overlays.",
    )
    parser.add_argument(
        "--undistort-alpha",
        type=float,
        default=0.0,
        help=(
            "Free scaling parameter used for the undistorted images. "
            "This must match the alpha used in undistort_images.py."
        ),
    )
    parser.add_argument(
        "--use-opencl",
        action="store_true",
        help="Enable OpenCL acceleration in OpenCV.",
    )
    parser.add_argument(
        "--refine",
        action="store_true",
        help="Run non-linear refinement from the center-based calibration using all image chessboard corners.",
    )
    parser.add_argument(
        "--refine-output-dir",
        type=Path,
        default=Path("lidar_camera_calibration_refined_output"),
        help="Directory for refined calibration results. Only used with --refine.",
    )
    return parser.parse_args()


def load_cv2(use_opencl: bool):
    import os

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


def resolve_pcd_dir(script_dir: Path, requested: Path | None) -> Path:
    if requested is not None:
        return requested.expanduser().resolve()
    processed = script_dir / "processed_pcd"
    if processed.is_dir():
        return processed.resolve()
    fallback = script_dir / "pcds"
    if fallback.is_dir():
        return fallback.resolve()
    raise FileNotFoundError("Could not find ./processed_pcd or ./pcds")


def load_binary_pcd(path: Path) -> PcdData:
    with path.open("rb") as f:
        header: dict[str, list[str]] = {}
        while True:
            raw_line = f.readline()
            if not raw_line:
                raise ValueError(f"Unexpected EOF while reading PCD header: {path}")
            line = raw_line.decode("ascii", errors="ignore").strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            header[parts[0]] = parts[1:]
            if parts[0] == "DATA":
                break

        if header.get("DATA", [""])[0].lower() != "binary":
            raise ValueError(f"Only binary PCD files are supported: {path}")

        fields = header["FIELDS"]
        count = int(header["POINTS"][0])
        data = np.frombuffer(f.read(), dtype=np.float32).reshape(count, len(fields))

    xyz = data[:, :3]
    intensity = data[:, fields.index("intensity")] if "intensity" in fields else None
    valid_mask = np.isfinite(xyz).all(axis=1)
    xyz = xyz[valid_mask]
    if intensity is not None:
        intensity = intensity[valid_mask]
    return PcdData(
        xyz=xyz,
        intensity=intensity,
        removed_invalid_points=int((~valid_mask).sum()),
    )


def principal_axes(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    center = points.mean(axis=0)
    centered = points - center
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    projected = centered @ vh.T
    dims = projected.max(axis=0) - projected.min(axis=0)
    return center, vh, dims


def estimate_intensity_scale(intensity: np.ndarray) -> float:
    q10, q90 = np.percentile(intensity, [10.0, 90.0])
    scale = float(q90 - q10)
    if scale <= 1e-8:
        scale = float(np.std(intensity))
    if scale <= 1e-8:
        scale = 1.0
    return scale


def build_clustering_features(
    xyz: np.ndarray,
    intensity: np.ndarray | None,
    eps: float,
    intensity_weight: float,
    intensity_scale: float | None,
) -> np.ndarray:
    if intensity is None or intensity_weight <= 0.0:
        return xyz

    scale = intensity_scale if intensity_scale is not None else estimate_intensity_scale(intensity)
    if scale <= 0.0:
        raise ValueError("--intensity-scale must be positive.")
    normalized = ((intensity - np.median(intensity)) / scale).reshape(-1, 1)
    return np.hstack([xyz, normalized * (eps * intensity_weight)])


def find_candidate_clusters(
    xyz: np.ndarray,
    intensity: np.ndarray | None,
    board_width: float,
    board_height: float,
    eps: float,
    min_samples: int,
    min_cluster_points: int,
    max_thickness: float,
    intensity_weight: float,
    intensity_scale: float | None,
) -> list[CandidateCluster]:
    features = build_clustering_features(
        xyz=xyz,
        intensity=intensity,
        eps=eps,
        intensity_weight=intensity_weight,
        intensity_scale=intensity_scale,
    )
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(features)
    expected = np.array(sorted([board_width, board_height], reverse=True))
    candidates: list[CandidateCluster] = []

    for label in sorted(set(labels)):
        if label < 0:
            continue
        points = xyz[labels == label]
        if len(points) < min_cluster_points:
            continue
        center, basis, dims = principal_axes(points)
        dims_sorted = np.sort(dims)[::-1]
        width, height, thickness = dims_sorted
        if thickness > max_thickness:
            continue
        size_error = np.abs(np.array([width, height]) - expected)
        score = float(size_error.sum() + thickness * 2.0)
        candidates.append(
            CandidateCluster(
                label=int(label),
                points=points,
                center=center,
                basis=basis,
                dims=dims,
                width=float(width),
                height=float(height),
                thickness=float(thickness),
                score=score,
            )
        )

    candidates.sort(key=lambda item: item.score)
    return candidates


def fit_plane_ransac(
    points: np.ndarray,
    threshold: float,
    iterations: int = 800,
    seed: int = 7,
) -> PlaneFit:
    if len(points) < 3:
        raise ValueError("Need at least 3 points to fit a plane.")

    rng = np.random.default_rng(seed)
    best_mask: np.ndarray | None = None
    best_count = -1
    for _ in range(iterations):
        sample = points[rng.choice(len(points), size=3, replace=False)]
        v1 = sample[1] - sample[0]
        v2 = sample[2] - sample[0]
        normal = np.cross(v1, v2)
        norm = np.linalg.norm(normal)
        if norm < 1e-8:
            continue
        normal = normal / norm
        offset = -float(np.dot(normal, sample[0]))
        distances = np.abs(points @ normal + offset)
        mask = distances <= threshold
        count = int(mask.sum())
        if count > best_count:
            best_count = count
            best_mask = mask

    if best_mask is None:
        raise RuntimeError("RANSAC failed to fit a plane.")

    inliers = points[best_mask]
    center = inliers.mean(axis=0)
    centered = inliers - center
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    normal = vh[-1]
    normal = normal / np.linalg.norm(normal)
    offset = -float(np.dot(normal, center))
    distances = np.abs(points @ normal + offset)
    return PlaneFit(
        normal=normal,
        offset=offset,
        inlier_mask=distances <= threshold,
        distances=distances,
    )


def plane_basis_from_normal(normal: np.ndarray) -> np.ndarray:
    normal = normal / np.linalg.norm(normal)
    reference = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(reference, normal))) > 0.9:
        reference = np.array([0.0, 1.0, 0.0])
    axis0 = np.cross(normal, reference)
    axis0 = axis0 / np.linalg.norm(axis0)
    axis1 = np.cross(normal, axis0)
    axis1 = axis1 / np.linalg.norm(axis1)
    return np.vstack([axis0, axis1, normal])


def select_main_planar_component(points: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    if len(points) < max(4, min_samples):
        return points
    center, basis, _ = principal_axes(points)
    projected = (points - center) @ basis[:2].T
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(projected)
    valid_labels = [label for label in set(labels) if label >= 0]
    if not valid_labels:
        return points
    best_label = max(valid_labels, key=lambda label: int(np.sum(labels == label)))
    component = points[labels == best_label]
    return component if len(component) >= 4 else points


def densest_interval(values: np.ndarray, window_length: float) -> tuple[np.ndarray, float, float]:
    if len(values) == 0:
        return np.zeros(0, dtype=bool), 0.0, 0.0
    if window_length <= 0.0:
        lo = float(np.min(values))
        hi = float(np.max(values))
        return np.ones(len(values), dtype=bool), lo, hi

    order = np.argsort(values)
    sorted_values = values[order]
    best_left = 0
    best_right = 0
    left = 0
    for right in range(len(sorted_values)):
        while sorted_values[right] - sorted_values[left] > window_length:
            left += 1
        if right - left > best_right - best_left:
            best_left = left
            best_right = right
    lo = float(sorted_values[best_left])
    hi = lo + window_length
    mask = (values >= lo) & (values <= hi)
    return mask, lo, hi


def fit_lidar_board_rectangle(
    points: np.ndarray,
    normal: np.ndarray,
    board_width: float,
    board_height: float,
    margin_ratio: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    center = points.mean(axis=0)
    base_basis = plane_basis_from_normal(normal)
    projected = (points - center) @ base_basis[:2].T
    expected_dims = np.array([board_width, board_height], dtype=float)
    margin_scale = 1.0 + max(0.0, margin_ratio)

    best_count = -1
    best_area = float("inf")
    best_center_2d = np.zeros(2, dtype=float)
    best_axes = base_basis[:2]
    best_dims = expected_dims.copy()
    best_mask = np.ones(len(points), dtype=bool)

    for dims in (expected_dims, expected_dims[::-1]):
        for theta in np.linspace(0.0, np.pi / 2.0, num=181):
            c = float(np.cos(theta))
            s = float(np.sin(theta))
            rotation = np.array([[c, -s], [s, c]])
            rotated = projected @ rotation
            mask = np.ones(len(points), dtype=bool)
            centers = []
            for axis, dim in enumerate(dims):
                interval_mask, lo, hi = densest_interval(rotated[:, axis], dim * margin_scale)
                mask &= interval_mask
                centers.append((lo + hi) * 0.5)
            count = int(mask.sum())
            if count == 0:
                continue
            spans = rotated[mask].max(axis=0) - rotated[mask].min(axis=0)
            area = float(spans[0] * spans[1])
            if count > best_count or (count == best_count and area < best_area):
                best_count = count
                best_area = area
                best_center_2d = np.array(centers, dtype=float)
                best_axes = rotation.T @ base_basis[:2]
                best_dims = dims.copy()
                best_mask = mask

    selected = points[best_mask] if best_count > 0 else points
    board_center = center + best_center_2d @ best_axes
    rect = make_rectangle_corners(board_center, best_axes, best_dims)
    return board_center, rect, selected


def make_rectangle_corners(center: np.ndarray, plane_axes: np.ndarray, dims: np.ndarray) -> np.ndarray:
    half = dims / 2.0
    corners_2d = np.array(
        [
            [-half[0], -half[1]],
            [half[0], -half[1]],
            [half[0], half[1]],
            [-half[0], half[1]],
        ]
    )
    return center + corners_2d @ plane_axes


def load_review_state(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def keep_pcd_names(state: dict) -> list[str]:
    decisions = state.get("decisions", {})
    names = [
        name
        for name, entry in decisions.items()
        if entry.get("decision") == "keep"
    ]
    return sorted(names)


def image_name_for_pcd(pcd_name: str) -> str:
    stem = Path(pcd_name).stem
    if stem.startswith("cloud_"):
        stem = "image_" + stem[len("cloud_") :]
    return f"{stem}.png"


def load_camera_calibration(calibration_file: Path) -> tuple[tuple[int, int], np.ndarray, np.ndarray]:
    fs = cv2.FileStorage(str(calibration_file), cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise FileNotFoundError(f"Could not open calibration file: {calibration_file}")
    image_width = int(fs.getNode("image_width").real())
    image_height = int(fs.getNode("image_height").real())
    camera_matrix = fs.getNode("camera_matrix").mat()
    dist_coeffs = fs.getNode("distortion_coefficients").mat()
    fs.release()
    if camera_matrix is None or dist_coeffs is None:
        raise ValueError(f"Calibration file missing camera data: {calibration_file}")
    return (image_width, image_height), camera_matrix, dist_coeffs


def list_image_files(input_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
    )


def build_object_points(board_size: tuple[int, int], square_size_mm: float) -> np.ndarray:
    objp = np.zeros((board_size[0] * board_size[1], 3), np.float32)
    grid = np.mgrid[0 : board_size[0], 0 : board_size[1]].T.reshape(-1, 2)
    objp[:, :2] = grid * square_size_mm
    return objp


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


def compute_undistorted_camera_matrix(
    calibrated_size: tuple[int, int],
    image_size: tuple[int, int],
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    alpha: float,
) -> np.ndarray:
    if image_size != calibrated_size:
        raise ValueError(
            f"Undistorted image size {image_size} does not match calibrated size {calibrated_size}."
        )
    new_camera_matrix, _ = cv2.getOptimalNewCameraMatrix(
        camera_matrix,
        dist_coeffs,
        image_size,
        alpha,
        image_size,
    )
    return new_camera_matrix


def build_camera_board_observation(
    image_path: Path,
    board_size: tuple[int, int],
    square_size_mm: float,
    undistorted_camera_matrix: np.ndarray,
) -> CameraBoardObservation | None:
    image = cv2.imread(str(image_path))
    if image is None:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    found, corners = detect_corners(gray, board_size)
    if not found or corners is None:
        return None

    objp_mm = build_object_points(board_size, square_size_mm)
    success, rvec, tvec = cv2.solvePnP(
        objp_mm,
        corners,
        undistorted_camera_matrix,
        np.zeros((1, 5), dtype=np.float64),
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return None

    reprojected, _ = cv2.projectPoints(
        objp_mm,
        rvec,
        tvec,
        undistorted_camera_matrix,
        np.zeros((1, 5), dtype=np.float64),
    )
    error = cv2.norm(corners, reprojected, cv2.NORM_L2)
    rmse = math.sqrt((error * error) / len(reprojected))

    rotation, _ = cv2.Rodrigues(rvec)
    center_obj_mm = np.array(
        [
            ((board_size[0] - 1) * square_size_mm) / 2.0,
            ((board_size[1] - 1) * square_size_mm) / 2.0,
            0.0,
        ],
        dtype=np.float64,
    )
    rect_obj_mm = np.array(
        [
            [-square_size_mm, -square_size_mm, 0.0],
            [board_size[0] * square_size_mm, -square_size_mm, 0.0],
            [board_size[0] * square_size_mm, board_size[1] * square_size_mm, 0.0],
            [-square_size_mm, board_size[1] * square_size_mm, 0.0],
        ],
        dtype=np.float64,
    )
    center_camera_m = ((rotation @ center_obj_mm.reshape(3, 1)) + tvec).reshape(3) / 1000.0
    rect_camera_m = ((rotation @ rect_obj_mm.T) + tvec).T / 1000.0
    normal_camera = rotation[:, 2]
    normal_camera = normal_camera / np.linalg.norm(normal_camera)
    return CameraBoardObservation(
        image_name=image_path.name,
        image_size=(image.shape[1], image.shape[0]),
        corners_px=corners.reshape(-1, 2),
        rvec=rvec,
        tvec=tvec,
        center_camera_m=center_camera_m,
        normal_camera=normal_camera,
        rect_corners_camera_m=rect_camera_m,
        reprojection_rmse_px=float(rmse),
    )


def camera_board_axes_in_camera(rvec: np.ndarray) -> np.ndarray:
    rotation, _ = cv2.Rodrigues(rvec)
    axes = rotation[:, :2].T
    return axes / np.linalg.norm(axes, axis=1, keepdims=True)


def choose_lidar_board_axes(
    plane_axes_lidar: np.ndarray,
    rotation_camera_lidar: np.ndarray,
    camera_rvec: np.ndarray,
) -> np.ndarray:
    predicted_axes = (rotation_camera_lidar.T @ camera_board_axes_in_camera(camera_rvec).T).T
    predicted_axes = predicted_axes / np.linalg.norm(predicted_axes, axis=1, keepdims=True)

    candidates: list[np.ndarray] = []
    base = plane_axes_lidar
    candidates.append(np.vstack([base[0], base[1]]))
    candidates.append(np.vstack([base[0], -base[1]]))
    candidates.append(np.vstack([-base[0], base[1]]))
    candidates.append(np.vstack([-base[0], -base[1]]))
    swapped = np.vstack([base[1], base[0]])
    candidates.append(np.vstack([swapped[0], swapped[1]]))
    candidates.append(np.vstack([swapped[0], -swapped[1]]))
    candidates.append(np.vstack([-swapped[0], swapped[1]]))
    candidates.append(np.vstack([-swapped[0], -swapped[1]]))

    best_axes = candidates[0]
    best_score = float("inf")
    for candidate in candidates:
        score = 0.0
        for idx in range(2):
            dot = float(np.clip(np.dot(candidate[idx], predicted_axes[idx]), -1.0, 1.0))
            score += float(np.arccos(dot))
        if score < best_score:
            best_score = score
            best_axes = candidate
    return best_axes


def build_inner_corner_points_lidar(
    center_lidar_m: np.ndarray,
    axes_lidar: np.ndarray,
    cols: int,
    rows: int,
    square_size_mm: float,
) -> np.ndarray:
    square_m = square_size_mm / 1000.0
    xs = (np.arange(cols, dtype=np.float64) - (cols - 1) / 2.0) * square_m
    ys = (np.arange(rows, dtype=np.float64) - (rows - 1) / 2.0) * square_m
    grid = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
    return center_lidar_m + grid @ axes_lidar


def select_candidate_from_state(
    candidates: list[CandidateCluster],
    detection_meta: dict | None,
) -> CandidateCluster:
    if not candidates:
        raise RuntimeError("No checkerboard-like LiDAR cluster found.")
    if detection_meta is None:
        return candidates[0]

    label = detection_meta.get("cluster_label")
    count = detection_meta.get("cluster_points")
    for candidate in candidates:
        if candidate.label == label:
            if count is None or abs(len(candidate.points) - int(count)) <= 20:
                return candidate
    return candidates[0]


def build_lidar_board_observation(
    pcd_path: Path,
    image_name: str,
    detection_meta: dict | None,
    args: argparse.Namespace,
    board_width_m: float,
    board_height_m: float,
) -> LidarBoardObservation:
    pcd = detect_load_binary_pcd(
        pcd_path,
        min_z=args.min_z,
        max_z=args.max_z,
    )
    candidates = detect_find_candidate_clusters(
        pcd.xyz,
        pcd.intensity,
        board_width=board_width_m,
        board_height=board_height_m,
        eps=args.cluster_eps,
        min_samples=args.min_samples,
        min_cluster_points=args.min_cluster_points,
        max_thickness=args.max_thickness,
        intensity_weight=args.intensity_weight,
        intensity_scale=args.intensity_scale,
    )
    candidate = select_candidate_from_state(candidates, detection_meta)
    plane = detect_fit_plane_ransac(candidate.points, threshold=args.plane_threshold)
    inliers = candidate.points[plane.inlier_mask]
    main_component = detect_select_main_planar_component(
        inliers,
        eps=args.planar_cluster_eps,
        min_samples=args.planar_min_samples,
    )
    extent_points, board_center, extent_axes, extent_dims = detect_select_expected_extent_points(
        main_component,
        normal=plane.normal,
        expected_width=board_width_m,
        expected_height=board_height_m,
        margin_ratio=args.extent_margin_ratio,
    )
    rect_corners = detect_make_expected_patch(board_center, extent_axes, extent_dims)
    normal = plane.normal / np.linalg.norm(plane.normal)
    return LidarBoardObservation(
        pcd_name=pcd_path.name,
        image_name=image_name,
        center_lidar_m=board_center,
        normal_lidar=normal,
        plane_axes_lidar=extent_axes,
        board_dims_m=extent_dims,
        rect_corners_lidar_m=rect_corners,
        inner_corners_lidar_m=np.zeros((0, 3), dtype=np.float64),
        board_points_lidar_m=extent_points,
        plane_inlier_count=len(inliers),
        cluster_point_count=len(candidate.points),
    )


def rigid_transform(points_src: np.ndarray, points_dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(points_src) != len(points_dst) or len(points_src) < 3:
        raise ValueError("Need at least 3 corresponding 3D points.")
    src_mean = points_src.mean(axis=0)
    dst_mean = points_dst.mean(axis=0)
    src_centered = points_src - src_mean
    dst_centered = points_dst - dst_mean
    h = src_centered.T @ dst_centered
    u, _, vt = np.linalg.svd(h)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1, :] *= -1
        rotation = vt.T @ u.T
    translation = dst_mean - rotation @ src_mean
    return rotation, translation


def transform_points(rotation: np.ndarray, translation: np.ndarray, points: np.ndarray) -> np.ndarray:
    return (rotation @ points.T).T + translation


def angular_error_deg(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    dot = float(np.clip(abs(np.dot(vec_a, vec_b)), -1.0, 1.0))
    return float(np.degrees(np.arccos(dot)))


def fit_extrinsic_ransac(
    matches: list[MatchedObservation],
    center_threshold_m: float,
    normal_threshold_deg: float,
    iterations: int,
) -> tuple[np.ndarray, np.ndarray, list[int], list[dict]]:
    if len(matches) < 3:
        raise RuntimeError("Need at least 3 matched LiDAR/image frames for calibration.")

    lidar_centers = np.array([item.lidar.center_lidar_m for item in matches], dtype=np.float64)
    camera_centers = np.array([item.camera.center_camera_m for item in matches], dtype=np.float64)
    lidar_normals = np.array([item.lidar.normal_lidar for item in matches], dtype=np.float64)
    camera_normals = np.array([item.camera.normal_camera for item in matches], dtype=np.float64)

    best_inliers: list[int] = []
    best_rotation: np.ndarray | None = None
    best_translation: np.ndarray | None = None
    rng = random.Random(7)

    for _ in range(iterations):
        subset = sorted(rng.sample(range(len(matches)), k=3))
        rotation, translation = rigid_transform(lidar_centers[subset], camera_centers[subset])
        transformed_centers = transform_points(rotation, translation, lidar_centers)
        transformed_normals = (rotation @ lidar_normals.T).T

        inliers: list[int] = []
        for index in range(len(matches)):
            center_error = float(np.linalg.norm(transformed_centers[index] - camera_centers[index]))
            normal_error = angular_error_deg(transformed_normals[index], camera_normals[index])
            if center_error <= center_threshold_m and normal_error <= normal_threshold_deg:
                inliers.append(index)

        if len(inliers) > len(best_inliers):
            best_inliers = inliers
            best_rotation = rotation
            best_translation = translation
        elif len(inliers) == len(best_inliers) and len(inliers) >= 3:
            refined_rotation, refined_translation = rigid_transform(
                lidar_centers[inliers], camera_centers[inliers]
            )
            transformed_centers = transform_points(refined_rotation, refined_translation, lidar_centers[inliers])
            error = float(np.mean(np.linalg.norm(transformed_centers - camera_centers[inliers], axis=1)))
            if best_rotation is None:
                best_rotation = refined_rotation
                best_translation = refined_translation
            else:
                best_transformed = transform_points(best_rotation, best_translation, lidar_centers[best_inliers])
                best_error = float(
                    np.mean(np.linalg.norm(best_transformed - camera_centers[best_inliers], axis=1))
                )
                if error < best_error:
                    best_inliers = inliers
                    best_rotation = refined_rotation
                    best_translation = refined_translation

    if best_rotation is None or best_translation is None or len(best_inliers) < 3:
        raise RuntimeError("Failed to find a stable LiDAR-camera transform.")

    rotation, translation = rigid_transform(
        lidar_centers[best_inliers],
        camera_centers[best_inliers],
    )

    transformed_centers = transform_points(rotation, translation, lidar_centers)
    transformed_normals = (rotation @ lidar_normals.T).T
    residuals: list[dict] = []
    for index, item in enumerate(matches):
        center_error = float(np.linalg.norm(transformed_centers[index] - camera_centers[index]))
        normal_error = angular_error_deg(transformed_normals[index], camera_normals[index])
        residuals.append(
            {
                "pcd": item.pcd_name,
                "image": item.image_name,
                "center_error_m": center_error,
                "normal_error_deg": normal_error,
                "used_for_fit": index in best_inliers,
            }
        )
    return rotation, translation, best_inliers, residuals


def sample_points(points: np.ndarray, max_points: int) -> np.ndarray:
    if len(points) <= max_points:
        return points
    rng = np.random.default_rng(7)
    idx = rng.choice(len(points), size=max_points, replace=False)
    return points[idx]


def project_points(
    points_camera_m: np.ndarray,
    camera_matrix: np.ndarray,
) -> np.ndarray:
    object_points = points_camera_m.reshape(-1, 1, 3).astype(np.float64)
    image_points, _ = cv2.projectPoints(
        object_points,
        np.zeros((3, 1), dtype=np.float64),
        np.zeros((3, 1), dtype=np.float64),
        camera_matrix,
        np.zeros((1, 5), dtype=np.float64),
    )
    return image_points.reshape(-1, 2)


def draw_validation_overlay(
    image_path: Path,
    output_path: Path,
    match: MatchedObservation,
    rotation: np.ndarray,
    translation: np.ndarray,
    undistorted_camera_matrix: np.ndarray,
    sample_board_points_count: int,
) -> dict:
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Failed to read image: {image_path}")

    projected_rect = project_points(
        transform_points(rotation, translation, match.lidar.rect_corners_lidar_m),
        undistorted_camera_matrix,
    )
    projected_center = project_points(
        transform_points(rotation, translation, match.lidar.center_lidar_m.reshape(1, 3)),
        undistorted_camera_matrix,
    )[0]
    projected_lidar_points = project_points(
        transform_points(
            rotation,
            translation,
            sample_points(match.lidar.board_points_lidar_m, sample_board_points_count),
        ),
        undistorted_camera_matrix,
    )

    canvas = image.copy()
    for point in projected_lidar_points:
        cv2.circle(canvas, tuple(np.round(point).astype(int)), 2, (0, 255, 0), -1, lineType=cv2.LINE_AA)
    rect_int = np.round(projected_rect).astype(np.int32)
    cv2.polylines(canvas, [rect_int.reshape(-1, 1, 2)], True, (255, 180, 0), 3, lineType=cv2.LINE_AA)
    cv2.drawMarker(
        canvas,
        tuple(np.round(projected_center).astype(int)),
        (255, 180, 0),
        markerType=cv2.MARKER_CROSS,
        markerSize=28,
        thickness=2,
        line_type=cv2.LINE_AA,
    )
    for point in match.camera.corners_px:
        cv2.circle(canvas, tuple(np.round(point).astype(int)), 3, (0, 0, 255), -1, lineType=cv2.LINE_AA)

    board_center_px = np.mean(match.camera.corners_px, axis=0)
    center_error_px = float(np.linalg.norm(projected_center - board_center_px))
    rect_center_camera = np.mean(match.camera.rect_corners_camera_m, axis=0, keepdims=True)
    projected_camera_rect_center = project_points(rect_center_camera, undistorted_camera_matrix)[0]
    center_error_to_pnp_rect_px = float(np.linalg.norm(projected_center - projected_camera_rect_center))

    cv2.putText(
        canvas,
        f"{match.image_name}  center_err={center_error_to_pnp_rect_px:.1f}px",
        (30, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (40, 220, 40),
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(output_path), canvas)
    return {
        "image": match.image_name,
        "pcd": match.pcd_name,
        "projected_center_error_vs_corner_mean_px": center_error_px,
        "projected_center_error_vs_camera_rect_center_px": center_error_to_pnp_rect_px,
        "camera_corner_reprojection_rmse_px": match.camera.reprojection_rmse_px,
        "validation_image": output_path.name,
    }


def create_refined_matches(
    matches: list[MatchedObservation],
    rotation_camera_lidar: np.ndarray,
    square_size_mm: float,
    cols: int,
    rows: int,
) -> list[MatchedObservation]:
    refined_matches: list[MatchedObservation] = []
    for match in matches:
        aligned_axes = choose_lidar_board_axes(
            plane_axes_lidar=match.lidar.plane_axes_lidar,
            rotation_camera_lidar=rotation_camera_lidar,
            camera_rvec=match.camera.rvec,
        )
        inner_corners = build_inner_corner_points_lidar(
            center_lidar_m=match.lidar.center_lidar_m,
            axes_lidar=aligned_axes,
            cols=cols,
            rows=rows,
            square_size_mm=square_size_mm,
        )
        lidar_obs = LidarBoardObservation(
            pcd_name=match.lidar.pcd_name,
            image_name=match.lidar.image_name,
            center_lidar_m=match.lidar.center_lidar_m,
            normal_lidar=match.lidar.normal_lidar,
            plane_axes_lidar=aligned_axes,
            board_dims_m=match.lidar.board_dims_m,
            rect_corners_lidar_m=match.lidar.rect_corners_lidar_m,
            inner_corners_lidar_m=inner_corners,
            board_points_lidar_m=match.lidar.board_points_lidar_m,
            plane_inlier_count=match.lidar.plane_inlier_count,
            cluster_point_count=match.lidar.cluster_point_count,
        )
        refined_matches.append(
            MatchedObservation(
                pcd_name=match.pcd_name,
                image_name=match.image_name,
                lidar=lidar_obs,
                camera=match.camera,
            )
        )
    return refined_matches


def rodrigues_from_rotation(rotation: np.ndarray) -> np.ndarray:
    rvec, _ = cv2.Rodrigues(rotation)
    return rvec.reshape(3)


def project_lidar_corners_to_image(
    inner_corners_lidar_m: np.ndarray,
    params: np.ndarray,
    camera_matrix: np.ndarray,
) -> np.ndarray:
    rvec = params[:3].reshape(3, 1)
    tvec = params[3:].reshape(3, 1)
    object_points = inner_corners_lidar_m.reshape(-1, 1, 3).astype(np.float64)
    image_points, _ = cv2.projectPoints(
        object_points,
        rvec,
        tvec,
        camera_matrix,
        np.zeros((1, 5), dtype=np.float64),
    )
    return image_points.reshape(-1, 2)


def refine_extrinsic_with_corners(
    matches: list[MatchedObservation],
    initial_rotation: np.ndarray,
    initial_translation: np.ndarray,
    camera_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict]:
    initial_params = np.concatenate(
        [rodrigues_from_rotation(initial_rotation), initial_translation.reshape(3)]
    )

    def residuals(params: np.ndarray) -> np.ndarray:
        all_residuals = []
        for match in matches:
            projected = project_lidar_corners_to_image(
                match.lidar.inner_corners_lidar_m,
                params,
                camera_matrix,
            )
            diff = projected - match.camera.corners_px
            all_residuals.append(diff.reshape(-1))
        return np.concatenate(all_residuals) if all_residuals else np.zeros(0, dtype=np.float64)

    result = least_squares(
        residuals,
        initial_params,
        method="trf",
        loss="huber",
        f_scale=4.0,
        max_nfev=200,
        verbose=0,
    )
    refined_rvec = result.x[:3].reshape(3, 1)
    refined_tvec = result.x[3:].reshape(3)
    refined_rotation, _ = cv2.Rodrigues(refined_rvec)
    stats = {
        "success": bool(result.success),
        "message": result.message,
        "cost": float(result.cost),
        "iterations": int(result.nfev),
        "initial_rmse_px": float(math.sqrt(np.mean(np.square(residuals(initial_params))))) if len(residuals(initial_params)) else None,
        "final_rmse_px": float(math.sqrt(np.mean(np.square(residuals(result.x))))) if len(residuals(result.x)) else None,
    }
    return refined_rotation, refined_tvec, stats


def main() -> None:
    global cv2
    args = parse_args()
    cv2 = load_cv2(args.use_opencl)

    script_dir = Path(__file__).resolve().parent
    state_file = (script_dir / args.state_file).resolve()
    pcd_dir = resolve_pcd_dir(script_dir, args.pcd_dir)
    image_dir = (script_dir / args.image_dir).resolve()
    calibration_file = (script_dir / args.camera_calibration_file).resolve()
    output_dir = (script_dir / args.output_dir).resolve()
    validation_dir = output_dir / "projection_validation"
    output_dir.mkdir(parents=True, exist_ok=True)
    validation_dir.mkdir(parents=True, exist_ok=True)

    state = load_review_state(state_file)
    keep_names = keep_pcd_names(state)
    if not keep_names:
        raise RuntimeError(f"No keep frames found in {state_file}")

    board_width_m = args.board_squares_x * args.square_size_mm / 1000.0
    board_height_m = args.board_squares_y * args.square_size_mm / 1000.0
    board_size = (args.cols, args.rows)

    calibrated_size, camera_matrix, dist_coeffs = load_camera_calibration(calibration_file)
    image_files = {path.name: path for path in list_image_files(image_dir)}
    if not image_files:
        raise FileNotFoundError(f"No images found in {image_dir}")

    first_image = cv2.imread(str(next(iter(image_files.values()))))
    if first_image is None:
        raise RuntimeError("Failed to read the first undistorted image.")
    undistorted_camera_matrix = compute_undistorted_camera_matrix(
        calibrated_size=calibrated_size,
        image_size=(first_image.shape[1], first_image.shape[0]),
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        alpha=args.undistort_alpha,
    )

    log(f"Keep frames in review state: {len(keep_names)}")
    log(f"PCD directory: {pcd_dir}")
    log(f"Undistorted image directory: {image_dir}")
    log(f"Undistort alpha: {args.undistort_alpha}")
    log(f"Board size (squares): {args.board_squares_x} x {args.board_squares_y}")
    log(f"Board size (inner corners): {board_size[0]} x {board_size[1]}")

    matched: list[MatchedObservation] = []
    skipped: list[dict] = []
    decisions = state.get("decisions", {})

    for pcd_name in keep_names:
        image_name = image_name_for_pcd(pcd_name)
        pcd_path = pcd_dir / pcd_name
        image_path = image_files.get(image_name)
        if not pcd_path.is_file():
            skipped.append({"pcd": pcd_name, "image": image_name, "reason": "missing_pcd"})
            continue
        if image_path is None:
            skipped.append({"pcd": pcd_name, "image": image_name, "reason": "missing_image"})
            continue

        camera_obs = build_camera_board_observation(
            image_path=image_path,
            board_size=board_size,
            square_size_mm=args.square_size_mm,
            undistorted_camera_matrix=undistorted_camera_matrix,
        )
        if camera_obs is None:
            skipped.append({"pcd": pcd_name, "image": image_name, "reason": "image_checkerboard_not_detected"})
            continue

        try:
            lidar_obs = build_lidar_board_observation(
                pcd_path=pcd_path,
                image_name=image_name,
                detection_meta=decisions.get(pcd_name, {}).get("detection"),
                args=args,
                board_width_m=board_width_m,
                board_height_m=board_height_m,
            )
        except Exception as exc:  # noqa: BLE001
            skipped.append({"pcd": pcd_name, "image": image_name, "reason": f"lidar_failed: {exc}"})
            continue

        matched.append(
            MatchedObservation(
                pcd_name=pcd_name,
                image_name=image_name,
                lidar=lidar_obs,
                camera=camera_obs,
            )
        )

    if len(matched) < 3:
        raise RuntimeError(
            f"Only {len(matched)} matched frames survived image detection and LiDAR fitting; need at least 3."
        )

    log(f"Matched frames used for calibration: {len(matched)}")
    rotation, translation, inlier_indices, residuals = fit_extrinsic_ransac(
        matches=matched,
        center_threshold_m=args.center_inlier_threshold,
        normal_threshold_deg=args.normal_inlier_threshold_deg,
        iterations=args.ransac_iterations,
    )

    inlier_matches = [matched[index] for index in inlier_indices]
    log(f"Rigid-fit inliers: {len(inlier_matches)}/{len(matched)}")

    validation_entries: list[dict] = []
    for match in matched:
        entry = draw_validation_overlay(
            image_path=image_dir / match.image_name,
        output_path=validation_dir / match.image_name,
        match=match,
        rotation=rotation,
            translation=translation,
            undistorted_camera_matrix=undistorted_camera_matrix,
            sample_board_points_count=args.sample_board_points,
        )
        residual = next(item for item in residuals if item["image"] == match.image_name)
        entry.update(residual)
        validation_entries.append(entry)

    transform_camera_lidar = np.eye(4, dtype=np.float64)
    transform_camera_lidar[:3, :3] = rotation
    transform_camera_lidar[:3, 3] = translation
    transform_lidar_camera = np.eye(4, dtype=np.float64)
    transform_lidar_camera[:3, :3] = rotation.T
    transform_lidar_camera[:3, 3] = -(rotation.T @ translation)

    center_errors = [entry["center_error_m"] for entry in residuals if entry["used_for_fit"]]
    normal_errors = [entry["normal_error_deg"] for entry in residuals if entry["used_for_fit"]]
    projection_center_errors = [
        entry["projected_center_error_vs_camera_rect_center_px"] for entry in validation_entries
    ]
    summary = {
        "state_file": str(state_file),
        "pcd_dir": str(pcd_dir),
        "image_dir": str(image_dir),
        "camera_calibration_file": str(calibration_file),
        "matched_frames": len(matched),
        "fit_inliers": len(inlier_matches),
        "skipped_frames": skipped,
        "undistort_alpha": args.undistort_alpha,
        "board": {
            "square_size_mm": args.square_size_mm,
            "board_squares_x": args.board_squares_x,
            "board_squares_y": args.board_squares_y,
            "inner_corners_cols": args.cols,
            "inner_corners_rows": args.rows,
            "board_width_m": board_width_m,
            "board_height_m": board_height_m,
        },
        "camera_matrix_undistorted": undistorted_camera_matrix.tolist(),
        "distortion_coefficients_used_for_projection": [0.0, 0.0, 0.0, 0.0, 0.0],
        "T_camera_lidar": transform_camera_lidar.tolist(),
        "T_lidar_camera": transform_lidar_camera.tolist(),
        "inlier_center_rmse_m": float(math.sqrt(np.mean(np.square(center_errors)))) if center_errors else None,
        "inlier_center_mean_m": float(np.mean(center_errors)) if center_errors else None,
        "inlier_normal_mean_deg": float(np.mean(normal_errors)) if normal_errors else None,
        "projection_center_mean_px": float(np.mean(projection_center_errors)) if projection_center_errors else None,
        "projection_center_rmse_px": float(math.sqrt(np.mean(np.square(projection_center_errors))))
        if projection_center_errors
        else None,
        "residuals": residuals,
        "projection_validation": validation_entries,
    }

    with (output_dir / "lidar_camera_calibration.json").open("w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)

    with (output_dir / "README.txt").open("w", encoding="utf-8") as fp:
        fp.write("LiDAR-camera calibration finished.\n")
        fp.write(f"Review state: {state_file}\n")
        fp.write(f"PCD directory: {pcd_dir}\n")
        fp.write(f"Undistorted image directory: {image_dir}\n")
        fp.write(f"Matched frames: {len(matched)}\n")
        fp.write(f"Rigid-fit inliers: {len(inlier_matches)}\n")
        if center_errors:
            fp.write(f"Inlier center RMSE (m): {math.sqrt(np.mean(np.square(center_errors))):.6f}\n")
        if normal_errors:
            fp.write(f"Inlier normal mean error (deg): {np.mean(normal_errors):.6f}\n")
        if projection_center_errors:
            fp.write(
                "Projection center mean error vs camera board center (px): "
                f"{np.mean(projection_center_errors):.6f}\n"
            )
        fp.write("Results JSON: lidar_camera_calibration.json\n")
        fp.write("Validation overlays: projection_validation/\n")

    log(f"Results written to: {output_dir}")
    if center_errors:
        log(f"Inlier center RMSE (m): {math.sqrt(np.mean(np.square(center_errors))):.4f}")
    if projection_center_errors:
        log(f"Projection center mean error (px): {np.mean(projection_center_errors):.2f}")

    if not args.refine:
        return

    refined_output_dir = (script_dir / args.refine_output_dir).resolve()
    refined_validation_dir = refined_output_dir / "projection_validation"
    refined_output_dir.mkdir(parents=True, exist_ok=True)
    refined_validation_dir.mkdir(parents=True, exist_ok=True)

    log("Running corner-based non-linear refinement...")
    refined_matches = create_refined_matches(
        matches=matched,
        rotation_camera_lidar=rotation,
        square_size_mm=args.square_size_mm,
        cols=args.cols,
        rows=args.rows,
    )
    refined_rotation, refined_translation, refine_stats = refine_extrinsic_with_corners(
        matches=refined_matches,
        initial_rotation=rotation,
        initial_translation=translation,
        camera_matrix=undistorted_camera_matrix,
    )

    refined_validation_entries: list[dict] = []
    refined_residuals: list[dict] = []
    lidar_centers = np.array([item.lidar.center_lidar_m for item in refined_matches], dtype=np.float64)
    camera_centers = np.array([item.camera.center_camera_m for item in refined_matches], dtype=np.float64)
    lidar_normals = np.array([item.lidar.normal_lidar for item in refined_matches], dtype=np.float64)
    camera_normals = np.array([item.camera.normal_camera for item in refined_matches], dtype=np.float64)
    transformed_centers = transform_points(refined_rotation, refined_translation, lidar_centers)
    transformed_normals = (refined_rotation @ lidar_normals.T).T
    for index, match in enumerate(refined_matches):
        refined_residuals.append(
            {
                "pcd": match.pcd_name,
                "image": match.image_name,
                "center_error_m": float(np.linalg.norm(transformed_centers[index] - camera_centers[index])),
                "normal_error_deg": angular_error_deg(transformed_normals[index], camera_normals[index]),
                "used_for_fit": True,
            }
        )
        entry = draw_validation_overlay(
            image_path=image_dir / match.image_name,
            output_path=refined_validation_dir / match.image_name,
            match=match,
            rotation=refined_rotation,
            translation=refined_translation,
            undistorted_camera_matrix=undistorted_camera_matrix,
            sample_board_points_count=args.sample_board_points,
        )
        projected_inner = project_lidar_corners_to_image(
            match.lidar.inner_corners_lidar_m,
            np.concatenate([rodrigues_from_rotation(refined_rotation), refined_translation]),
            undistorted_camera_matrix,
        )
        entry["corner_reprojection_rmse_px_after_refine"] = float(
            math.sqrt(np.mean(np.square((projected_inner - match.camera.corners_px).reshape(-1))))
        )
        entry.update(refined_residuals[-1])
        refined_validation_entries.append(entry)

    refined_T_camera_lidar = np.eye(4, dtype=np.float64)
    refined_T_camera_lidar[:3, :3] = refined_rotation
    refined_T_camera_lidar[:3, 3] = refined_translation
    refined_T_lidar_camera = np.eye(4, dtype=np.float64)
    refined_T_lidar_camera[:3, :3] = refined_rotation.T
    refined_T_lidar_camera[:3, 3] = -(refined_rotation.T @ refined_translation)

    refined_center_errors = [entry["center_error_m"] for entry in refined_residuals]
    refined_normal_errors = [entry["normal_error_deg"] for entry in refined_residuals]
    refined_projection_center_errors = [
        entry["projected_center_error_vs_camera_rect_center_px"] for entry in refined_validation_entries
    ]
    refined_corner_errors = [
        entry["corner_reprojection_rmse_px_after_refine"] for entry in refined_validation_entries
    ]
    refined_summary = {
        "base_result_dir": str(output_dir),
        "matched_frames": len(refined_matches),
        "board": summary["board"],
        "camera_matrix_undistorted": undistorted_camera_matrix.tolist(),
        "T_camera_lidar": refined_T_camera_lidar.tolist(),
        "T_lidar_camera": refined_T_lidar_camera.tolist(),
        "refinement": refine_stats,
        "center_rmse_m": float(math.sqrt(np.mean(np.square(refined_center_errors)))),
        "center_mean_m": float(np.mean(refined_center_errors)),
        "normal_mean_deg": float(np.mean(refined_normal_errors)),
        "projection_center_mean_px": float(np.mean(refined_projection_center_errors)),
        "projection_center_rmse_px": float(math.sqrt(np.mean(np.square(refined_projection_center_errors)))),
        "corner_reprojection_mean_px": float(np.mean(refined_corner_errors)),
        "corner_reprojection_rmse_px": float(math.sqrt(np.mean(np.square(refined_corner_errors)))),
        "residuals": refined_residuals,
        "projection_validation": refined_validation_entries,
    }

    with (refined_output_dir / "lidar_camera_calibration_refined.json").open("w", encoding="utf-8") as fp:
        json.dump(refined_summary, fp, indent=2, ensure_ascii=False)

    with (refined_output_dir / "README.txt").open("w", encoding="utf-8") as fp:
        fp.write("LiDAR-camera corner-based refinement finished.\n")
        fp.write(f"Base result directory: {output_dir}\n")
        fp.write(f"Matched frames: {len(refined_matches)}\n")
        fp.write(f"Initial corner RMSE (px): {refine_stats['initial_rmse_px']:.6f}\n")
        fp.write(f"Final corner RMSE (px): {refine_stats['final_rmse_px']:.6f}\n")
        fp.write(f"Center RMSE (m): {math.sqrt(np.mean(np.square(refined_center_errors))):.6f}\n")
        fp.write(f"Projection center mean error (px): {np.mean(refined_projection_center_errors):.6f}\n")
        fp.write("Results JSON: lidar_camera_calibration_refined.json\n")
        fp.write("Validation overlays: projection_validation/\n")

    log(f"Refined results written to: {refined_output_dir}")
    log(f"Refinement corner RMSE: {refine_stats['final_rmse_px']:.2f} px")


if __name__ == "__main__":
    main()
